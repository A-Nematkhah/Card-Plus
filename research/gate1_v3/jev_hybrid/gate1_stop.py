"""Freeze the completed Gate 1 run before handing its finalist to Gate 3."""

from hashlib import sha256
import json
from pathlib import Path
from time import time

from card_plus.dataset.provenance import file_sha256
from card_plus.dataset.scenario_isolation import canonical_digest
from card_plus.io_utils import atomic_write_bytes
from card_plus.logging_utils import COST_EVENTS_FILE
from research.gate1_v3.offline_benchmark.registry import read, write

from .pipeline import candidate_path


HANDOFF = "gate1_handoff.v1.json"
REPORT = "gate1_inspection.v1.md"


def bindings(root, cfg, nominees):
    """Bind the immutable probe files; the recorder head may advance in Gate 3."""
    selected = []
    comparative = cfg["hybrid"].get("gate3_comparison")
    for entry in nominees:
        step = entry["round"]
        winner = entry["gate1_v3_decision"]["winner"]
        folder = candidate_path(root, step, winner["slot"], winner["attempt"])
        package = read(folder / "evidence.v1.json")
        sources = [folder / "reward.py"]
        if comparative:
            if canonical_digest(package["payload"]) != package["sha256"] or package["sha256"] != entry["evidence_sha256"]:
                raise ValueError("Comparative probe evidence changed")
        else:
            sources.append(root / f"code_{step}" / f"specific_{step}.py")
        if any(sha256(p.read_text(encoding="utf-8").encode()).hexdigest() != winner["reward_sha256"]
               for p in sources):
            raise ValueError("Frozen finalist reward source changed")
        checkpoints = {}
        for trial in package["payload"]["micro_rl"]:
            seed = trial["learner_seed"]
            point = trial["checkpoints"][-1]
            trial_root = folder / f"seed_{seed}"
            checkpoint = (trial_root / point["checkpoint"]).resolve()
            if (seed in checkpoints or not checkpoint.is_relative_to((trial_root / "checkpoints").resolve())
                    or checkpoint.name != "model.zip" or point["steps"] != cfg["hybrid"]["checkpoints"][-1]):
                raise ValueError("Invalid finalist seed or checkpoint")
            manifest_path = checkpoint.parent / "checkpoint.json"
            manifest = read(manifest_path)
            hashes = manifest["files"]
            if (manifest["training_steps"] != point["steps"]
                    or hashes.get("model.zip") != point["checkpoint_sha256"]
                    or set(hashes) != {"model.zip", "replay.pkl.gz", "state.pkl"}
                    or any(file_sha256(checkpoint.parent / name) != digest for name, digest in hashes.items())):
                raise ValueError("Frozen probe checkpoint integrity failure")
            checkpoints[seed] = {"seed": seed, "steps": point["steps"], "files": hashes,
                                 "checkpoint_manifest_sha256": file_sha256(manifest_path)}
        if set(checkpoints) != set(cfg["seeds"]):
            raise ValueError("Frozen finalist must have both paired learner seeds")
        selected.append({"round": step, "winner": winner, "candidate": package["payload"]["candidate_id"],
                         "evidence_sha256": package["sha256"], "checkpoints": list(checkpoints.values())})
    paths = ("configuration.json", "experimental_settings.json", "gate1_rounds.json")
    if comparative:
        from .comparative import PLAN

        paths += (PLAN, "gate1_v3/0/decision.json", "gate1_v3/0/ranking.v1.json", "gate1_v3/0/pairwise.v1.json")
    else:
        paths += ("direct_finalists.v1.json",)
    return {"files": {path: file_sha256(root / path) for path in paths}, "finalists": selected}


def complete(root, cfg, rounds, nominees):
    payload = bindings(root, cfg, nominees)
    budget = read(root / "experimental_budget.json")
    completed = time()
    wall = cfg["max_wall_seconds"] - (budget["deadline"] - completed)
    report = render_report(root, rounds, payload, budget, wall)
    atomic_write_bytes(root / REPORT, report.encode("utf-8"))
    payload["files"][REPORT] = file_sha256(root / REPORT)
    payload["completed_at_epoch_seconds"] = completed
    write(root / HANDOFF, {"schema_version": 1, "payload": payload, "sha256": canonical_digest(payload)})


def verify(root, cfg, nominees, saved):
    payload = saved["payload"]
    if saved["schema_version"] != 1 or canonical_digest(payload) != saved["sha256"]:
        raise ValueError("Gate 1 handoff checksum failure")
    observed = bindings(root, cfg, nominees)
    observed["files"][REPORT] = file_sha256(root / REPORT)
    if any(payload[k] != observed[k] for k in observed):
        raise ValueError("Gate 1 handoff artifacts changed")


def resume_deadline(root, saved):
    path = root / "experimental_budget.json"
    budget = read(path)
    marker = budget.get("gate1_resume_sha256")
    if marker is None:
        budget["deadline"] += max(0, time() - saved["payload"]["completed_at_epoch_seconds"])
        budget["gate1_resume_sha256"] = saved["sha256"]
        write(path, budget)
    elif marker != saved["sha256"]:
        raise ValueError("Gate 3 budget belongs to a different Gate 1 handoff")
    return budget["deadline"]


def render_report(root, rounds, payload, budget, wall):
    config = read(root / "configuration.json")
    provider = config["gate1_v3"]["hybrid"]["provider"]
    archive = root / "jev_hybrid"
    train_steps = evaluation_steps = 0
    lines = ["# CARD++ Gate 1 inspection", "",
             f"Development scenarios. Judge provider **{provider}**. Gate 3 is pending.", "",
             "Early success, collision and judge probabilities do not establish final SAC performance.", "",
             "## Gate 3 candidate inventory" if config["gate1_v3"]["hybrid"].get("gate3_comparison")
             else "## Selected finalists", ""]

    def dump(label, value):
        lines.extend(["<details>", f"<summary>{label}</summary>", "", "```json",
                      json.dumps(value, indent=2, ensure_ascii=False), "```", "", "</details>", ""])

    dump("Finalist, evidence and checkpoint fingerprints", payload["finalists"])
    if config["gate1_v3"]["hybrid"].get("gate3_comparison"):
        from .comparative import PLAN

        plan = read(root / PLAN)
        lines.extend([f"Prespecified Gate 3 learner seed **{plan['learner_seed']}** for all three candidates.", ""])
        dump("Frozen predictions", plan["predictions"])
    primary = Path(config["dataset"]).name
    for entry in rounds:
        step = entry["round"]
        folder = root / "gate1_v3" / str(step)
        decision = entry["gate1_v3_decision"]
        ranking = read(folder / "ranking.v1.json")
        judge = ranking["judge_ranking"]
        micro = ranking["baselines"]["B3"]
        fallback = "Micro-RL" if micro.get("selected") else "seeded random"
        selection = (f"The judge abstained or was unresolved. Applied {fallback} fallback."
                     if ranking["fell_back"] else "Used the judge nomination.")
        legacy_selected = ranking["baselines"].get("B1", {}).get("selected")
        lines.extend([f"## Round {step + 1}", "", f"Selected **{ranking['active']}**. "
                      f"Judge status **{judge['status'] if judge else 'unavailable'}**. "
                      f"{selection}", "",
                      f"Legacy nominee **{legacy_selected or 'none'}**. "
                      f"Micro-RL nominee **{micro.get('selected') or 'none'}**. "
                      f"Micro-RL status **{micro.get('status', 'unavailable')}**.", "",
                      "Legacy ranks by trajectory composite. Micro-RL ranks feasible candidates by observed "
                      "screening success, then collision rate. Soft Borda uses position-adjusted judge probabilities "
                      "and uncertainty. Unresolved judgments can trigger the configured fallback.", ""])
        dump("Soft Borda scores, uncertainty and candidate order", judge)
        dump("Micro-RL-only ranking and feasibility", micro)
        dump("Legacy Gate 1 ranking", decision["legacy_effective_shadow_ranking"])
        pairwise = folder / "pairwise.v1.json"
        if pairwise.exists():
            dump("Pairwise probability matrix, order disagreement and abstentions", read(pairwise)["pairs"])
        for attempt in sorted(folder.glob("attempt_*_*.json")):
            slot, number = attempt.stem.split("_")[1:]
            generated = read(attempt)
            metrics = folder / f"slot_{slot}_attempt_{number}.json"
            lines.extend([f"### Slot {slot}, attempt {number}", ""])
            source = generated.get("source")
            if source is not None:
                lines.extend(["````python", source.rstrip(), "````", ""])
            else:
                lines.extend(["No parsed reward source was recorded for this attempt.", ""])
            if not metrics.exists():
                continue
            offline = read(metrics)
            trajectory = offline["trajectory"].get(primary)
            lines.extend([f"Validity **{offline['status']}**. Legacy composite "
                          f"**{trajectory['profiles']['legacy_effective']['composite'] if trajectory else 'undefined'}**.", ""])
            dump("Validity, anti-hacking, offline, counterfactual and learnability metrics", offline)
            evidence = candidate_path(root, step, int(slot), int(number)) / "evidence.v1.json"
            if not evidence.exists():
                continue
            trials = read(evidence)["payload"]["micro_rl"]
            lines.extend(["| Seed | Steps | Success | Collision | Timeout | Updates |",
                          "|---:|---:|---:|---:|---:|---:|"])
            for trial in trials:
                train_steps += trial["checkpoints"][-1]["steps"]
                for point in trial["checkpoints"]:
                    outcome = point["outcomes"]
                    rates = [outcome.get(k, {}).get("rate") for k in ("success", "collided", "timeout")]
                    summary = " | ".join("undefined" if v is None else f"{v:.1%}" for v in rates)
                    evaluation_steps += point.get("simulator_transitions", 0)
                    lines.append(f"| {trial['learner_seed']} | {point['steps']} | {summary} | {point['gradient_updates']} |")
            lines.append("")
            dump("Per-seed learning curves and metrics", trials)
    cache_paths = list((archive / "requests").glob("*.json")) + list((archive / "failures").glob("*.json"))
    attempts = [attempt for path in cache_paths for attempt in read(path)["attempts"]]
    cost_events = root / COST_EVENTS_FILE
    coder = []
    if cost_events.is_file():
        coder = [record for line in cost_events.read_text(encoding="utf-8").splitlines()
                 if (record := json.loads(line))["event"] == "xai_transport"]
    disk_bytes = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    lines.extend(["## Resource and API usage", "",
                  f"- Completed probe training transitions {train_steps:,}. Recorded screening transitions "
                  f"{evaluation_steps:,}.",
                  f"- Reserved training and replay transitions {budget['reserved_training_and_replay']:,}. "
                  f"Reserved evaluation transitions {budget['reserved_evaluation']:,}.",
                  f"- Elapsed budget time {wall:.2f} seconds. Output size {disk_bytes:,} bytes before this report.",
                  f"- Recorded generation attempts {sum(r['gate1_v3_decision']['llm_attempts'] for r in rounds)}. "
                  f"Recorded xAI transport attempts {len(coder)}. Missing provider usage or cost is undefined.",
                  f"- Archived judge transport attempts {len(attempts)}. Provider **{provider}**.", ""])
    dump("Judge attempt latency, usage and Neuron accounting",
         [{k: a.get(k) for k in ("status", "latency_seconds", "usage", "neuron_accounting", "cost_nanodollars")}
          for a in attempts])
    dump("xAI transport attempts, token usage and reported billing ticks", coder)
    return "\n".join(lines)
