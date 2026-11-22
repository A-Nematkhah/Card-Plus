"""Summarize measured costs and reuse evidence from a CrowdNav run directory."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

from card_plus.logging_utils import COST_EVENTS_FILE


def _read_object(text, source, warnings):
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except (ValueError, TypeError):
        pass
    warnings.append(f"Ignored invalid JSON object in {source}")
    return {}


def _count_by_round(run_dir, events, warnings):
    counts = Counter(event["step"] for event in events
                     if event.get("event") == "llm_call" and type(event.get("step")) is int)
    rounds = {step: {"step": step, "calls": count, "source": COST_EVENTS_FILE}
              for step, count in counts.items()}
    for path in sorted(run_dir.glob("llm_candidates_*.json")):
        match = re.fullmatch(r"llm_candidates_(\d+)\.json", path.name)
        if match is None:
            continue
        step = int(match[1])
        data = _read_object(path.read_text(encoding="utf-8"), path.name, warnings)
        calls = data.get("llm_calls")
        if step not in rounds and type(calls) is int and calls >= 0:
            rounds[step] = {"step": step, "calls": calls, "source": path.name}
    return [rounds[step] for step in sorted(rounds)]


def build_cost_report(run_dir: Path) -> dict:
    run_dir = run_dir.resolve()
    if not run_dir.is_dir():
        raise ValueError(f"Run directory does not exist: {run_dir}")
    warnings = []
    events_path = run_dir / COST_EVENTS_FILE
    events = []
    if events_path.is_file():
        for number, line in enumerate(events_path.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                events.append(_read_object(line, f"{COST_EVENTS_FILE}:{number}", warnings))

    rounds = _count_by_round(run_dir, events, warnings)
    timed = [event for event in events if event.get("event") == "gate_evaluated"
             and type(event.get("seconds")) in (int, float)
             and math.isfinite(event["seconds"]) and event["seconds"] >= 0]

    checkpoints = []
    patterns = (
        ("screen", "code_*/seed_*/tensorboard_log/latest_model.pt.meta.json"),
        ("finalist", "finalists/iter_*/seed_*/tensorboard_log/latest_model.pt.meta.json"),
        ("standalone", "latest_model.pt.meta.json"),
    )
    for phase, pattern in patterns:
        for path in sorted(run_dir.glob(pattern)):
            source = path.relative_to(run_dir).as_posix()
            data = _read_object(path.read_text(encoding="utf-8"), source, warnings)
            steps = data.get("steps")
            if type(steps) is int and steps >= 0:
                checkpoints.append({
                    "phase": phase, "steps": steps, "complete": data.get("complete"), "source": source,
                })
    completed_sessions = [event for event in events
                          if event.get("event") == "ppo_session_completed"
                          and type(event.get("steps")) is int and event["steps"] >= 0]
    reuse = [{**event, "source": COST_EVENTS_FILE} for event in events
             if isinstance(event.get("event"), str) and event["event"].endswith("_reused")]
    step_reuses = {item.get("step") for item in reuse if item["event"] == "step_checkpoint_reused"}
    for path in sorted(run_dir.glob("*.log")):
        step_match = re.fullmatch(r"rl_query_code_(\d+)\.log", path.name)
        for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if "dataset gate: reusing query-time report" in line:
                event = "gate_reused"
            elif "[resume] loaded " in line:
                event = "ppo_warm_start"
            elif step_match and "load checkpoint successfully" in line and int(step_match[1]) not in step_reuses:
                event = "step_checkpoint_reused"
            else:
                continue
            reuse.append({"event": event, "source": f"{path.name}:{number}"})

    return {
        "run_dir": str(run_dir),
        "llm": {
            "recorded_calls": sum(row["calls"] for row in rounds) if rounds else None,
            "rounds": rounds,
            "scope": "Generator invocations when logged; older candidate summaries count proposal attempts. HTTP retries are excluded.",
        },
        "offline_gate": {
            "report_files": len(list(run_dir.glob("dataset_gate_*.json"))),
            "timed_evaluations": len(timed),
            "recorded_seconds": sum(event["seconds"] for event in timed) if timed else None,
            "scope": "Elapsed wall time for recorded evaluations; prior untimed work and report reuse are excluded.",
        },
        "training": {
            "recorded_completed_session_steps": (
                sum(event["steps"] for event in completed_sessions) if completed_sessions else None
            ),
            "checkpoint_steps": sum(row["steps"] for row in checkpoints) if checkpoints else None,
            "checkpoint_steps_by_phase": {
                phase: sum(row["steps"] for row in checkpoints if row["phase"] == phase)
                for phase, _ in patterns if any(row["phase"] == phase for row in checkpoints)
            },
            "checkpoints": checkpoints,
            "scope": "Checkpoint steps are a snapshot, including partial checkpoints. They may omit earlier work after resume. Completed-session steps are separate and exclude interrupted sessions.",
        },
        "reuse": {"counts": dict(Counter(item["event"] for item in reuse)), "events": reuse},
        "warnings": warnings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--out", type=Path, help="Write JSON to this path instead of stdout")
    args = parser.parse_args()
    text = json.dumps(build_cost_report(args.run_dir), indent=2) + "\n"
    if args.out is None:
        print(text, end="")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"Wrote CrowdNav cost report to {args.out}")


if __name__ == "__main__":
    main()
