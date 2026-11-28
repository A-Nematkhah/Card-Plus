"""Opt-in eligibility gate. Research scores remain separate from eligibility."""

from hashlib import sha256
from math import isfinite
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from card_plus.dataset.anti_hack_probes import run_anti_hack_probes
from card_plus.dataset.gate import DatasetGateResult, DatasetGateThresholds
from card_plus.dataset.provenance import file_sha256
from card_plus.dataset.rescore import RescoreReport, load_reward_fn_from_code
from card_plus.dataset.scenario_isolation import canonical_digest
from card_plus.dataset.scoring import prepare_scenario_reference
from card_plus.io_utils import json_safe
from research.gate1_v3.coverage_step7 import panel
from research.gate1_v3.coverage_step7.score import score_pairs, summary
from research.gate1_v3.learnability_step8 import evidence, signals, targets
from research.gate1_v3.offline_benchmark.benchmark import load_views
from research.gate1_v3.offline_benchmark.cps_data import audit_dataset
from research.gate1_v3.offline_benchmark.cps_scoring import score_reward, transition_rewards
from research.gate1_v3.offline_benchmark.registry import read, write
from research.gate1_v3.phase0_audit import score_view

DATASETS = ("crowdnav_h10_v1", "crowdnav_ds_h10_balanced")


class ExperimentalResult(DatasetGateResult):
    def feedback_text(self):
        report = self.experimental
        lines = [f"Experimental Gate 1 decision: {report['status']}."]
        lines.extend(f"Confirmed: {text}" for text in report["defects"])
        lines.extend(f"Warning: {text}" for text in report["warnings"])
        for witness in report["witnesses"][:2]:
            lines.append(f"Recorded matched native outcomes {witness['completion']} returned {witness['returns']} "
                         f"over {witness['duration']} steps. Correct the preference for collision on this contrast.")
        if report.get("counterfactual"):
            for name, row in report["counterfactual"].items():
                scores = row.get("horizons", {})
                lines.append(f"Diagnostic {name} 20-step window: {scores.get('20', {})}.")
        lines.append("Fixed development evidence. Human motion is not robot-responsive in stock H10; "
                     "cutoff branches do not establish later safety or task completion.")
        return "\n".join(lines)


def matched_violations(pairs, raw):
    """Require factual matched exposure and opposite observed native terminal outcomes."""
    from research.gate1_v3.offline_benchmark.cps_scoring import total

    findings = []
    for pair in pairs:
        if set(pair["completion"]) != {"arrival", "collision"} or len(set(pair["durations"])) != 1:
            continue
        n = pair["durations"][0]
        returns = [total(raw["branches"][pair[k]]["values"][:n], 0.99) for k in ("left", "right")]
        if any(value is None for value in returns):
            raise ValueError("Non-finite witnessed branch return")
        collision = pair["completion"].index("collision")
        if returns[collision] > returns[1-collision] + 1e-8:
            findings.append({"anchor": pair["anchor"], "window": pair["window"], "branches": [pair["left"], pair["right"]],
                             "returns": returns, "completion": pair["completion"], "duration": n})
    return findings


def select(records, rule, seed, step):
    if rule == "legacy":
        return max(records, key=lambda r: (r.composite, -r.slot, -r.attempt))
    ordered = sorted(records, key=lambda r: (sha256(r.specific_code.encode()).hexdigest(), r.slot, r.attempt))
    return Random(f"{seed}:{step}").choice(ordered)


class Gate:
    def __init__(self, settings, primary, output):
        self.settings, self.primary, self.output = settings, Path(primary).resolve(), Path(output)
        self.spec, spec_hash = evidence.frozen_spec()
        blocked = read(evidence.PILOT / "scenario_manifest.json")["locked_final"]["effective_intervals"]
        self.trajectories = {}
        for name in DATASETS:
            root = evidence.REPO / "results/datasets" / name
            arrays, groups, digest = evidence.trajectory_panel(name, blocked)
            episodes, paths, _, _, _, _ = load_views(root.resolve(), {}, True)
            self.trajectories[root.resolve()] = (arrays, groups, digest, episodes, paths, prepare_scenario_reference(episodes))
        if self.primary not in self.trajectories:
            raise ValueError("V3 primary dataset must be an audited original or balanced H10 dataset")
        self.step5_config, digest5, rows5, arrays5, self.step5_labels = audit_dataset()
        self.step5_rows = rows5
        step7 = evidence.RESEARCH / "coverage_step7"
        manifest7, config7, anchors7, arrays7 = panel.audit_panel(step7 / "dataset.v1")
        labels7 = panel.pair_labels(manifest7, config7, anchors7, arrays7)
        require = labels7 == read(step7 / "analysis.v1/labels.realized.v1.json")["pairs"]
        if not require:
            raise ValueError("Step 7 frozen labels differ")
        self.branches = {
            "step5": (arrays5, {r["branch_id"]: r["scenario_group"] for r in rows5}, digest5,
                      [{**p, "window": p["horizon"], "label": {a: p[a] for a in ("safety", "progress")}}
                       for p in self.step5_labels]),
            "step7": (arrays7, {r["branch_id"]: r["scenario_group"] for r in manifest7["branches"]},
                      file_sha256(step7 / "dataset.v1/manifest.json"), labels7),
        }
        self.step7_config = read(evidence.RESEARCH / "coverage_step7/labels.v1.json")
        # Reload the original Step 7 labels, including the baseline axis.
        self.step7_pairs = labels7
        self.configuration = canonical_digest({"settings": settings, "spec": spec_hash, "source": file_sha256(__file__),
                                               "datasets": [d[2] for d in self.trajectories.values()],
                                               "branches": [d[2] for d in self.branches.values()]})

    def choose(self, records):
        return select(records, self.settings["selection"], self.settings["selection_seed"], int(self.output.name))

    def log_attempt(self, slot, attempt, **data):
        for key in ("response", "messages"):
            if key in data:
                value = data[key]
                data[key] = [{"type": getattr(m, "type", "message"), "text": str(getattr(m, "content", m))}
                             for m in (value if isinstance(value, list) else [value])]
        write(self.output / f"attempt_{slot}_{attempt}.json", json_safe(data))

    def finish(self, winner, eligible, requested, attempts):
        def entry(r):
            return {"slot": r.slot, "attempt": r.attempt, "reward_sha256": r.gate.experimental["reward_sha256"],
                    "status": r.gate.experimental["status"]}

        payload = {"gate": "v3", "configuration_sha256": self.configuration, "requested": requested,
                   "eligible": len(eligible), "shortlist_complete": len(eligible) == requested,
                   "llm_attempts": attempts, "selection": self.settings["selection"],
                   "winner": entry(winner) if winner else None}
        for profile in ("legacy_effective", "v2"):
            rows = sorted(eligible, key=lambda r: (-r.gate.experimental["trajectory"][self.primary.name]["profiles"][profile]["composite"],
                                                   r.slot, r.attempt))
            payload[f"{profile}_shadow_ranking"] = [entry(r) for r in rows]
        write(self.output / "decision.json", payload)

    def inspect(self, code, slot, attempt):
        start = perf_counter()
        record = {"slot": slot, "attempt": attempt, "reward_sha256": sha256(code.encode()).hexdigest(),
                  "configuration_sha256": self.configuration, "defects": [], "warnings": [], "trajectory": {},
                  "counterfactual": {}, "research_signals": {}, "witnesses": [], "status": "invalid"}
        composite = 0.0
        try:
            fn = load_reward_fn_from_code(code)
            probe = run_anti_hack_probes(fn)
            record["probes"] = {"reasons": probe.reasons, "metrics": probe.metrics}
            record["warnings"].extend(f"Synthetic anti-hacking probe: {message}" for message in probe.reasons)
            for root, (arrays, groups, _, episodes, paths, reference) in self.trajectories.items():
                raw = self.rewards(code, arrays)
                returns = [float(np.sum(raw["branches"][p.relative_to(root).as_posix()]["values"])) for p in paths]
                if not all(isfinite(r) for r in returns):
                    raise ValueError("Non-finite accumulated trajectory reward")
                row = score_view(list(range(len(episodes))), episodes, returns, probe, reference, DatasetGateThresholds())
                record["trajectory"][root.name] = row
                if root == self.primary:
                    composite = row["profiles"]["legacy_effective"]["composite"]
                if self.settings["learnability"]:
                    record["research_signals"][root.name] = signals.reward_statistics(raw, arrays, groups, self.spec)["pooled"]
            for name, (arrays, groups, _, labels) in self.branches.items():
                raw = self.rewards(code, arrays)
                if name == "step7":
                    record["witnesses"] = matched_violations(self.step7_pairs, raw)
                if self.settings["learnability"]:
                    matched = signals.matched_examples(labels, arrays, self.spec)
                    record["research_signals"][name] = {
                        "signal": signals.reward_statistics(raw, arrays, groups, self.spec)["pooled"],
                        "action": signals.discrimination(raw, matched, self.spec),
                    }
                if self.settings["counterfactual"]:
                    record["counterfactual"][name] = self.counterfactual(name, raw)
            if self.settings["sac_targets"]:
                try:
                    outputs = targets.supported_targets(self.spec, [{"reward_id": record["reward_sha256"], "source": code}])
                except (OSError, ValueError, ArithmeticError) as error:
                    record["sac_targets"] = {"status": "unavailable", "reason": str(error)}
                    record["warnings"].append("Optional archived SAC target analysis unavailable.")
                else:
                    record["sac_targets"] = {k: {"status": v["status"], "candidate": v.get("per_reward_and_controls", {}).get(record["reward_sha256"])}
                                             for k, v in outputs.items()}
            if record["witnesses"]:
                record["defects"].append("Recorded same-anchor, equal-duration native collision received higher return than arrival.")
                record["status"] = "verified_behavioral_violation"
            else:
                if self.settings["learnability"] and record["research_signals"][self.primary.name]["nearly_constant"]:
                    record["warnings"].append("Nearly constant rewards on the primary trajectory panel.")
                record["status"] = "eligible_with_warnings" if record["warnings"] else "eligible_without_warnings"
        except (ValueError, ArithmeticError, SyntaxError, RecursionError) as error:
            record["defects"].append(str(error))
        record["seconds"] = perf_counter() - start
        write(self.output / f"slot_{slot}_attempt_{attempt}.json", json_safe(record))
        keep = record["status"].startswith("eligible")
        result = ExperimentalResult(keep, not keep, "v3", composite, record["defects"], RescoreReport(
            n_episodes=sum(len(r[0]) for r in self.trajectories.values()), mean_return=0, outcome_counts={}, progress_auc=None,
        ), {})
        result.experimental = record
        return result

    @staticmethod
    def rewards(code, arrays):
        for key, a in arrays.items():
            if (a["pre_obs"].shape != (len(a["action"]), 116)
                    or a["next_obs"].shape != (len(a["action"]), 116)
                    or a["action"].shape != (len(a["action"]), 2)
                    or not all(np.isfinite(a[k]).all() for k in ("pre_obs", "next_obs", "action"))
                    or np.any(np.abs(a["action"]) > 1)):
                raise RuntimeError(f"Recorded observation/action contract mismatch in {key}")
        raw = transition_rewards(code, arrays)
        for key, row in raw["branches"].items():
            if row["errors"]:
                failure = row["errors"][0]
                raise ValueError(f"{key}, row {failure['index']}: {failure['error']}")
            if np.any(np.abs(row["values"]) > np.finfo(np.float32).max):
                raise ValueError(f"{key}: reward exceeds the finite float32 SAC transition range")
        if raw["compile_error"]:
            raise ValueError(raw["compile_error"])
        return raw

    def counterfactual(self, name, raw):
        if name == "step5":
            _, _, horizon = score_reward(raw, self.step5_rows, self.step5_labels, self.step5_config)
            return {"full": horizon, "horizons": {h: {"original_cps": r["agreement"]["value"],
                                                       "uncertain": r["uncertain"]["pairs"]} for h, r in horizon.items()}}
        full = {}
        for axis in ("safety", "progress", "goal", "original_cps"):
            scored = score_pairs(raw, self.step7_pairs, self.step7_config, axis)
            for h in self.step7_config["windows"]:
                full.setdefault(str(h), {})[axis] = summary([x for x in scored if x[0]["window"] == h], axis)
        return {"full": full, "horizons": {h: {a: {"agreement": s["agreement"]["value"],
                                                   "support": s["agreement"]["pairs"]} for a, s in rows.items()}
                                             for h, rows in full.items()}}
