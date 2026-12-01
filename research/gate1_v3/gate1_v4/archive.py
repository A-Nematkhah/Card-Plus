"""Read-only checks of the explicitly admitted development archives."""

from collections import Counter
from copy import deepcopy
from itertools import combinations
from pathlib import Path, PureWindowsPath
from zipfile import ZipFile

from card_plus.dataset.provenance import file_sha256
from card_plus.dataset.scenario_isolation import canonical_digest
from card_plus.dataset.training_transitions import iter_shards
from research.gate1_v3.jev_hybrid.evidence import attach_candidate_reward, finite
from research.gate1_v3.jev_hybrid.gate1_stop import verify as verify_handoff
from research.gate1_v3.offline_benchmark.registry import read


RESEARCH = Path("research/gate1_v3")
RUN = Path("logs/crowdnav_sac/clef-mini-650k-comparative")
REVIEW = Path("reports/cardpp_clef_650k_comprehensive")
STEPS = (50000, 150000, 300000, 500000, 650000)


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def verified_files(bindings, root):
    result = {}
    for name, expected in bindings.items():
        path = root / name
        check(path.resolve().is_relative_to(root.resolve()), f"Path escapes archive: {name}")
        actual = file_sha256(path)
        check(actual == expected, f"Hash mismatch: {path}")
        result[name] = actual
    return result


def frozen_protocols():
    phase = RESEARCH / "phase_0_6"
    protocol = file_sha256(phase / "pilot_preregistration.json")
    release = read(phase / "preflight_report.json")["execution_release"]
    check(protocol == (phase / "pilot_preregistration.sha256").read_text().split()[0]
          == release["protocol_sha256"] and release["ready"], "Phase 0.6 preregistration drift")
    phase_manifest = verified_files({"scenario_manifest.json": release["manifest_sha256"]}, phase)
    phase_sources = verified_files(release["runtime_sha256"], Path("."))
    freeze_path = RESEARCH / "prospective_step9_1/evidence.v1/freeze.v1.json"
    freeze = read(freeze_path)
    check(freeze["decision"] == "blocked_stage_A_candidate_intake" and not freeze["execution_authorized"],
          "Unexpected Stage A release")
    artifacts, source_checks = {}, {}
    for name, expected in freeze["bindings_sha256"].items():
        if Path(name).suffix == ".py":
            actual = file_sha256(Path(name))
            source_checks[name] = {"expected": expected, "actual": actual, "matches": actual == expected}
        else:
            artifacts.update(verified_files({name: expected}, Path(".")))
    return {
        "phase_0_6": {"preregistration_sha256": protocol, "scenario_manifest_sha256": phase_manifest,
                      "execution_source_sha256": phase_sources, "scenario_records_accessed": 0},
        "stage_A": {"decision": freeze["decision"], "freeze_sha256": file_sha256(freeze_path),
                    "artifact_bindings": artifacts, "working_source_comparison": source_checks,
                    "execution_authorized": False, "matching_status": freeze["candidate_matching_status"]},
    }


def checkpoint(root, point, expected_identity, inventory, full):
    model = root.joinpath(*PureWindowsPath(point["checkpoint"]).parts)
    check(model.name == "model.zip" and model.resolve().is_relative_to((root / "checkpoints").resolve()),
          "Unexpected checkpoint path")
    path = model.parent / "checkpoint.json"
    manifest = read(path)
    manifest_sha = file_sha256(path)
    files = manifest["files"]
    check(manifest_sha == inventory[path.as_posix()] and manifest["version"] == 1
          and manifest["identity"] == expected_identity and manifest["training_steps"] == point["steps"]
          and manifest["schedule_horizon"] == 650000 and manifest["updates"] == point["gradient_updates"]
          and set(files) == {"model.zip", "state.pkl", "replay.pkl.gz"}
          and files["model.zip"] == point["checkpoint_sha256"], f"Checkpoint identity mismatch: {path}")
    for name, expected in files.items():
        artifact = model.parent / name
        check(artifact.is_file() and expected == inventory[artifact.as_posix()], f"Missing checkpoint file: {artifact}")
    if full:
        verified_files(files, model.parent)
        with ZipFile(model) as archive:
            members = set(archive.namelist())
            required = {"data", "policy.pth", "actor.optimizer.pth", "critic.optimizer.pth", "ent_coef_optimizer.pth"}
            check(required <= members, f"Missing SAC optimizer entries: {model}")
    return {"path": path.as_posix(), "manifest_sha256": manifest_sha, "files": files, "binary_hashes_checked": full}


def archive_audit(packages, cfg, plan, results, panels):
    handoff = read(RUN / "gate1_handoff.v1.json")
    verify_handoff(RUN, cfg, plan["inventory"], handoff)
    review_manifest = read(REVIEW / "report_manifest.json")
    review_checks = verified_files(review_manifest["output_sha256"], REVIEW)
    review_inventory = read(REVIEW / "ARTIFACT_INVENTORY.json")
    inventory = {row["path"]: row["sha256"] for row in review_inventory["files"]}
    check(len(inventory) == len(review_inventory["files"]), "Duplicate archive inventory path")
    core = (*handoff["payload"]["files"], "gate1_handoff.v1.json", "comparative_results.v1.json")
    verified_files({p: inventory[(RUN / p).as_posix()] for p in core}, RUN)
    checks, archives, training_seeds = [], {}, set()
    shared_configuration, seed_manifests, initializations, seeds_by_block = set(), {}, {}, {}
    for cid, package in sorted(packages.items()):
        payload = package["payload"]
        trial = results["trials"][cid]
        trial_root = RUN / trial["checkpoint_root"]
        candidate_root = trial_root.parent
        check(trial_root.name == f"seed_{plan['learner_seed']}", "Wrong continuation learner seed")
        check(payload["reward_source_sha256"] == next(x["gate1_v3_decision"]["winner"]["reward_sha256"]
                                                     for x in plan["inventory"] if x["evidence_sha256"] == package["sha256"]),
              "Reward source is outside the frozen plan")
        for block in payload["micro_rl"]:
            seed = block["learner_seed"]
            seed_root = candidate_root / f"seed_{seed}"
            report = read(seed_root / "report.json")
            points = report["history"]
            archived = block["checkpoints"]
            probe = deepcopy(points[:3])
            attach_candidate_reward(probe, seed_root / "transitions", payload["reward_code"])
            check(finite(probe, "probe", {}) == archived and [p["steps"] for p in archived] == cfg["hybrid"]["checkpoints"],
                  "Probe evidence disagrees with the learner report")
            schedule = STEPS if seed == plan["learner_seed"] else ()
            check(tuple(p["steps"] for p in points[3:]) == schedule, "Unexpected continuation checkpoints")
            if schedule:
                check(points[3:] == trial["validation_history"] and points[-1]["checkpoint_sha256"]
                      == trial["gate3"]["checkpoint_sha256"], "Endpoint continuation report or model changed")
            init = read(seed_root / "initialization.json")
            check(init["seed"] == seed and init["sha256"] == block["initialization_sha256"]
                  == initializations.setdefault(seed, init["sha256"]), "Unpaired learner initialization")
            seeds_by_block.setdefault(cid, []).append(seed)
            path = seed_root / "transitions/manifest.json"
            manifest = read(path)
            identity = manifest["provenance"]
            shared_configuration.add(canonical_digest({k: v for k, v in identity.items()
                                                       if k not in {"reward_sha256", "scenario_manifest_sha256"}}))
            manifest_sha = identity["scenario_manifest_sha256"]
            check(seed_manifests.setdefault(seed, manifest_sha) == manifest_sha, "Unpaired training scenario manifest")
            raw_sha = file_sha256(path)
            check(raw_sha == inventory[path.as_posix()] and identity["reward_sha256"]
                  == report["reward_sha256"] == payload["reward_source_sha256"], "Recorder identity drift")
            link = read(seed_root / "checkpoint_link.json")
            last_model = PureWindowsPath(points[-1]["checkpoint"])
            check(link["version"] == 1 and link["path"] == last_model.parent.as_posix()
                  and link["cursor"]["step"] == manifest["rows"]
                  == report["training_steps"] == points[-1]["steps"] and link["cursor"]["head"] == raw_sha
                  and link["checkpoint_sha256"] == inventory[(seed_root / link["path"] / "checkpoint.json").as_posix()],
                  f"Recorder head mismatch: {seed_root}")
            token = link["cursor"]["package_token"]
            check(token["run_id"] == manifest["run_id"] and token["manifest_sha256"] == raw_sha
                  and token["rows"] == manifest["rows"], "Recorder token mismatch")
            for point in points:
                # The existing handoff validator already hashes each 10k bundle.
                row = checkpoint(seed_root, point, identity, inventory, point["steps"] == 650000)
                row.update(candidate=cid, learner_seed=seed, step=point["steps"])
                if point["steps"] == 10000:
                    row["binary_hashes_checked"] = True
                checks.append(row)
            counts = Counter()
            for arr in iter_shards(path.parent):
                counts["shards"] += 1
                counts["transitions"] += len(arr["effective_seed"])
                training_seeds.update(map(int, arr["effective_seed"]))
            check(counts["transitions"] == manifest["rows"], "Incomplete canonical archive")
            archives[seed_root.as_posix()] = {**counts, "run_id": manifest["run_id"], "manifest_sha256": raw_sha,
                                             "checkpoint_identity": identity}
    check(len(shared_configuration) == 1 and len(set(seed_manifests.values())) == 2
          and len(archives) == 6 and len(checks) == 33
          and all(v == cfg["seeds"] for v in seeds_by_block.values())
          and sum(x["transitions"] for x in archives.values()) == 1980000, "Archive cohort drift")
    for a, b in combinations(panels.values(), 2):
        for index in (0, 1):
            check({r[index] for r in a}.isdisjoint(r[index] for r in b), "Evaluation panel overlap")
    check(training_seeds.isdisjoint(s for panel in panels.values() for s, _ in panel), "Training/evaluation seed overlap")
    abandoned = RUN / "recovery/B-seed-22000000-interrupted-after-10k"
    recovery = read(abandoned / "recovery.v1.json")
    original = abandoned / "transitions/manifest.json"
    check(file_sha256(original) == recovery["original_manifest_sha256"], "Interrupted manifest drift")
    abandoned_manifest = read(original)
    canonical = RUN / recovery["source_trial"] / "transitions"
    canonical_hashes = {row["file"]: row["sha256"] for row in read(canonical / "manifest.json")["shards"]}
    extra = [r for r in abandoned_manifest["shards"] if r["file"] in recovery["extra_shards"]]
    check(len(extra) == 7 and sum(r["rows"] for r in extra) == recovery["confirmed_extra_rows"] == 14336,
          "Interrupted rows disagree")
    check(all(file_sha256(original.parent / r["file"]) == r["sha256"] == canonical_hashes[r["file"]] for r in extra),
          "Interrupted B reproduction mismatch")
    return {
        "schema_version": 1, "review_manifest_sha256": file_sha256(REVIEW / "report_manifest.json"),
        "report_files_verified": len(review_checks), "inventory_paths_in_prior_report": len(inventory),
        "run_files_matched_to_report_inventory": list(core), "handoff_sha256": handoff["sha256"],
        "checkpoints": checks, "canonical_archives": archives, "unique_training_effective_seeds": len(training_seeds),
        "training_scenario_manifest_sha256_by_learner_seed": {str(k): v for k, v in seed_manifests.items()},
        "panels": {k: {"cases": len(v), "ordered_identity_sha256": canonical_digest(v)} for k, v in panels.items()},
        "endpoint_full_initial_simulator_state_hash": None,
        "endpoint_identity_scope": "ordered effective seed and initial observation SHA-256 only",
        "interrupted_B": {"report": recovery, "seven_exact_shards": extra, "included_in_canonical_totals": False},
        "frozen_protocols": frozen_protocols(),
    }
