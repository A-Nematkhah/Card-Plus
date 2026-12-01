"""Connect the existing accepted pool and recorded SAC workers to Jev ranking."""

from hashlib import sha256
from math import isfinite
import subprocess
from types import SimpleNamespace

from card_plus.dataset.provenance import file_sha256
from card_plus.dataset.scenario_isolation import canonical_digest
from card_plus.io_utils import atomic_write_bytes
from research.gate1_v3.experimental_gate import ExperimentalResult, Gate
from research.gate1_v3.offline_benchmark.benchmark import Cache, implementation_fingerprint
from research.gate1_v3.offline_benchmark.registry import read, write

from .evidence import attach_candidate_reward, compile_evidence
from .metrics import trends
from .provider import INPUT_LIMIT, MODEL, NANODOLLARS_PER_TOKEN, Judge, make_provider
from .ranking import baselines, rank_pairs, round_robin
from .storage import StorageGuard


MODES = tuple(f"B{i}" for i in range(8))


def check_settings(cfg, args, allow_smoke=False):
    h = cfg["hybrid"]
    if type(h.get("gate2_enabled", True)) is not bool:
        raise ValueError("gate2_enabled must be a boolean")
    ints = ("screening_seed", "screening_episodes", "timeout_seconds", "retries", "max_api_requests",
            "max_api_input_tokens", "max_api_nanodollars", "max_request_bytes", "max_storage_bytes")
    checkpoints = h["checkpoints"]
    if (h.get("version") != 1 or not cfg["record_transitions"] or h["mode"] not in MODES
            or h["fallback"] not in ("B0", "B3") or h["provider"] not in ("mock", "typesafe", "cloudflare")
            or (h["provider"] != "cloudflare" and h["model"] != MODEL)
            or type(h["shadow"]) is not bool or type(h["smoke"]) is not bool
            or any(type(h[k]) is not int or h[k] < 0 for k in ints)
            or not 1 <= h["screening_episodes"] <= 100 or not 0 < h["timeout_seconds"] <= 120
            or h["retries"] > 3 or not 0 < h["max_request_bytes"] <= 30_000 or h["max_storage_bytes"] < 1
            or not checkpoints or any(type(k) is not int or k < 1 for k in checkpoints)
            or sorted(set(checkpoints)) != checkpoints or checkpoints[-1] >= min(args.short_steps, args.eval_every)
            or not isfinite(h["micro_collision_cap"]) or not 0 <= h["micro_collision_cap"] <= 1
            or not 1 <= args.candidates <= 8):
        raise ValueError("Invalid hybrid protocol, budgets or schedule")
    if h["smoke"]:
        if not allow_smoke or h["provider"] != "mock" or checkpoints[-1] > 200 or h["screening_episodes"] > 2:
            raise ValueError("Smoke-only profile is limited to local mock integration tests")
    elif checkpoints not in ([1000], [1000, 5000], [1000, 5000, 10000]):
        raise ValueError("Use the 1k, 5k or 10k milestone schedule")
    profile = h.get("profile")
    comparative = h.get("gate3_comparison")
    if "gate3_comparison" in h and (
        not isinstance(comparative, dict) or set(comparative) != {"learner_seed", "checkpoints"}
        or type(comparative["learner_seed"]) is not int or comparative["learner_seed"] not in cfg["seeds"]
        or comparative["checkpoints"] != [50_000, 150_000, 300_000, 500_000, 650_000]
        or (profile or {}).get("name") != "mini" or args.candidates != 3 or h["provider"] != "cloudflare"
        or h["model"] != "clef" or h["mode"] != "B7" or h.get("gate2_enabled", True)
        or h["micro_collision_cap"] != 0.1 or not cfg["counterfactual"] or not cfg["learnability"]
    ):
        raise ValueError("Comparative Mini requires one prespecified probe seed and the frozen 650k schedule")
    if profile:
        definition = {
            "mini": (1, args.candidates, 1) if 3 <= args.candidates <= 5 else None,
            "standard": (5, 5, 2), "full": (5, 8, 2),
        }.get(profile["name"])
        if (definition != (args.rounds, args.candidates, profile["finalists"])
                or (profile["rounds"], profile["candidates"]) != (args.rounds, args.candidates)
                or args.candidate_retries != 4
                or (args.short_steps, args.final_steps, args.eval_every, args.eval_episodes)
                != (150_000, 650_000 if comparative else 1_000_000, 50_000, 100)
                or checkpoints != [1000, 5000, 10000] or h["screening_episodes"] != 30
                or type(profile["minimum_free_bytes"]) is not int
                or not 0 < profile["minimum_free_bytes"] <= h["max_storage_bytes"]
                or profile["min_eligible"] != (3 if profile["name"] == "mini" else 1)):
            raise ValueError("Named hybrid profile differs from its planned budget or protocol")
    side_modes = h.get("comparison_modes", [])
    if not isinstance(side_modes, list) or len(side_modes) != len(set(side_modes)) or any(
        k not in ("B4", "B5", "B6", "B7") or k == h["mode"] for k in side_modes
    ) or (side_modes and h["mode"] not in ("B4", "B5", "B6", "B7")):
        raise ValueError("Invalid secondary Jev comparison modes")
    if not h.get("gate2_enabled", True):
        if h["shadow"] or h["mode"] not in ("B4", "B5", "B6", "B7") or (
            h.get("finalist_fallback", "configured") not in ("configured", "abstain")
            or args.final_steps <= checkpoints[-1]
            or (not h["smoke"] and checkpoints != [1000, 5000, 10000])
        ):
            raise ValueError("Direct Gate 3 requires active Jev selection and the complete probe ladder")
        finalists = h.get("profile", {}).get("finalists", 2)
        requests = args.rounds * args.candidates * (args.candidates-1) * (1+len(side_modes))
        if args.rounds > finalists:
            requests += args.rounds * (args.rounds-1)
        if h["provider"] == "typesafe" and (
            h["max_api_requests"] < requests or h["max_api_input_tokens"] < requests*INPUT_LIMIT
            or h["max_api_nanodollars"] < requests*INPUT_LIMIT*NANODOLLARS_PER_TOKEN
        ):
            raise ValueError("Direct Gate 3 API budget cannot cover the scheduled first attempts")
    if h["provider"] == "cloudflare":
        from .clef import MODELS

        if (h["model"] not in MODELS or h.get("gate2_enabled", True) or h["max_api_nanodollars"] != 0
                or h["retries"] != 0 or h["mode"] not in ("B4", "B5", "B6", "B7")):
            raise ValueError("Cloudflare requires the free direct profile with zero paid budget and zero retries")
    return (2 * args.rounds * (args.candidates-1) * checkpoints[-1],
            2 * args.rounds * args.candidates * len(checkpoints) * h["screening_episodes"] * 200)


def storage_capacity(root, cfg):
    return StorageGuard(root, cfg["hybrid"]["max_storage_bytes"]).check(bytes_to_stage=1)


def candidate_path(root, step, slot, attempt):
    return root / f"code_{step}" / "probes" / f"c{slot}_{attempt}"


class HybridGate(Gate):
    def __init__(self, settings, primary, output, context):
        super().__init__(settings, primary, output)
        self.root = output.parents[1]
        self.step = int(output.name)
        self.context = SimpleNamespace(**context, out=self.root, experimental=settings)
        self.hybrid = settings["hybrid"]
        self.cache = Cache(self.root / "jev_hybrid" / "offline_cache")
        self.executor = implementation_fingerprint()
        self.configuration = canonical_digest({"gate": self.configuration, "executor": self.executor})

    def inspect(self, code, slot, attempt):
        path = self.output / f"slot_{slot}_attempt_{attempt}.json"
        key = {"configuration": self.configuration, "executor": self.executor, "reward": sha256(code.encode()).hexdigest()}

        def inspect_once():
            record = super(HybridGate, self).inspect(code, slot, attempt).experimental
            return {k: v for k, v in record.items() if k not in ("slot", "attempt")}

        hits = self.cache.hits
        observed = self.cache.get(key, inspect_once)
        result_record = {**observed, "slot": slot, "attempt": attempt,
                         "cache_hit": hits != self.cache.hits}
        write(path, result_record)
        keep = result_record["status"].startswith("eligible")
        score = (result_record["trajectory"][self.primary.name]["profiles"]["legacy_effective"]["composite"]
                 if self.primary.name in result_record["trajectory"] else 0.0)
        result = ExperimentalResult(keep, not keep, "v3", score, result_record["defects"], None, {})
        result.experimental = result_record
        return result

    def prepare_selection(self, records, history, requested, attempts):
        from card_plus.loop_control import write_run_pickle

        write_run_pickle(self.output / "hybrid_pool.pkl", {"records": records, "history": history,
                         "requested": requested, "attempts": attempts, "configuration": self.configuration})

    def choose(self, records):
        from code_generation.self_reflection.crowdnav_card_sac_h10 import remaining, train_recorded_pair

        h = self.hybrid
        if len(records) < h.get("profile", {}).get("min_eligible", 1):
            write(self.output / "underfilled_pool.json", {"eligible": len(records), "required": h["profile"]["min_eligible"]})
            raise RuntimeError("Named hybrid profile has too few eligible candidates; no probe launched")
        packages, by_id, init = {}, {}, {}
        for record in sorted(records, key=lambda r: (r.slot, r.attempt)):
            measured = record.gate.experimental
            if measured["configuration_sha256"] != self.configuration or not measured["status"].startswith("eligible"):
                raise ValueError("Recovered pool lacks current deterministic eligibility")
            folder = candidate_path(self.root, self.step, record.slot, record.attempt)
            folder.mkdir(parents=True, exist_ok=True)
            source = folder / "reward.py"
            encoded = record.specific_code.encode()
            if source.exists() and source.read_bytes() != encoded:
                raise ValueError("Existing hybrid candidate source has changed")
            if not source.exists():
                atomic_write_bytes(source, encoded)
            try:
                train_recorded_pair(folder, source, h["checkpoints"][-1], self.context, screening=True)
            except subprocess.CalledProcessError as err:
                write(folder / "probe_failure.json", {"exit_code": err.returncode, "reason": "recorded_worker_failed"})
                raise RuntimeError("Hybrid probe failed. Inspect the recorded worker log before resuming.") from err
            trials = []
            for block, seed in enumerate(self.settings["seeds"]):
                trial = folder / f"seed_{seed}"
                checkpoints = read(trial / "report.json")["history"]
                checkpoints = [p for p in checkpoints if p["steps"] in h["checkpoints"]]
                if [p["steps"] for p in checkpoints] != h["checkpoints"] or any(
                    p["panel"] != "development_screening" for p in checkpoints
                ):
                    raise ValueError("Incomplete micro-learning checkpoint ladder")
                initialized = read(trial / "initialization.json")
                if initialized["seed"] != seed or init.setdefault(seed, initialized["sha256"]) != initialized["sha256"]:
                    raise ValueError("Candidate initialization differs within a learner seed block")
                if any(p["optimization"]["numerical_status"] == "nonfinite" for p in checkpoints):
                    raise ValueError("Nonfinite optimization evidence from recorded SAC probe")
                attach_candidate_reward(checkpoints, trial / "transitions", record.specific_code)
                trials.append({"seed_block": block, "learner_seed": seed, "initialization_sha256": init[seed],
                               "checkpoints": checkpoints, "trends": trends(checkpoints)})
            candidate = f"s{record.slot:02d}a{record.attempt:02d}"
            package = compile_evidence(candidate, record.specific_code, measured, trials,
                                       {"slot": record.slot, "attempt": record.attempt, "round": self.step,
                                        "configuration_sha256": self.configuration,
                                        "offline_report_sha256": file_sha256(self.output / f"slot_{record.slot}_attempt_{record.attempt}.json")})
            write(folder / "evidence.v1.json", package)
            packages[candidate], by_id[candidate] = package, record
        storage_at_ranking_start = storage_capacity(self.root, self.settings)
        baseline = baselines(packages, self.primary.name, self.settings["selection_seed"], self.step, h["micro_collision_cap"])
        mode = h["mode"]
        pairwise = None
        if mode in ("B4", "B5", "B6", "B7"):
            provider = make_provider(h, authorize_jev=self.context.authorize_jev_api,
                                     authorize_cloudflare=getattr(self.context, "authorize_cloudflare_evidence", False))
            judge = Judge(self.root / "jev_hybrid", provider, h)
            matrix = round_robin(packages, judge, mode, remaining=lambda: remaining(self.context))
            pairwise = rank_pairs(packages, matrix)
            write(self.output / "pairwise.v1.json", {"schema_version": 1, "mode": mode, "pairs": matrix,
                                                    "sha256": canonical_digest(matrix)})
            for side_mode in h.get("comparison_modes", []):
                side_matrix = round_robin(packages, judge, side_mode, remaining=lambda: remaining(self.context))
                write(self.output / f"pairwise.{side_mode}.v1.json", {
                    "schema_version": 1, "mode": side_mode, "pairs": side_matrix, "sha256": canonical_digest(side_matrix),
                    "shadow_ranking": rank_pairs(packages, side_matrix),
                })
        ranking = pairwise if pairwise is not None else baseline[mode]
        nominated = ranking["selected"]
        fallback = baseline[h["fallback"]]["selected"] or baseline["B0"]["selected"]
        active = (baseline["B1" if self.settings["selection"] == "legacy" else "B0"]["selected"]
                  if h["shadow"] else nominated or fallback)
        self.result = {"schema_version": 1, "mode": mode, "shadow": h["shadow"], "nominated": nominated,
                       "active": active, "fell_back": nominated is None and not h["shadow"],
                       "baselines": baseline, "judge_ranking": pairwise,
                       "evidence_hashes": {key: val["sha256"] for key, val in packages.items()},
                       "storage_remaining_bytes": storage_at_ranking_start}
        write(self.output / "ranking.v1.json", self.result)
        return by_id[active]

    def finish(self, winner, eligible, requested, attempts):
        super().finish(winner, eligible, requested, attempts)
        path = self.output / "decision.json"
        result = read(path)
        if winner:
            result["hybrid"] = {"ranking_sha256": file_sha256(self.output / "ranking.v1.json"),
                                "status": (self.result["judge_ranking"] or {}).get("status"),
                                "mode": self.result["mode"], "fallback": self.result["fell_back"],
                                "screening": self.result["baselines"]["B3"]["summaries"][self.result["active"]]}
        write(path, result)
