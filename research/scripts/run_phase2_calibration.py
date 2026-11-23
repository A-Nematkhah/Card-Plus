#!/usr/bin/env python
"""Phase-2 Reward Zoo calibration (composite ↔ online success).

Examples::

  # Offline-only zoo scores + difficulty report (no Go without online labels)
  python research/scripts/run_phase2_calibration.py \\
    --dataset results/datasets/crowdnav_ds_h15 \\
    --split val \\
    --harvest-runs results/runs/crowdnav/SAC_H15_2026-11-21-10-50-39 \\
    --base-reward path/to/specific.py \\
    --out results/phase2_calibration.json

  # With a zoo JSON that already has online_success labels
  python research/scripts/run_phase2_calibration.py \\
    --dataset results/datasets/crowdnav_ds_h15 \\
    --zoo results/reward_zoo.json \\
    --out results/phase2_calibration.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import List, Optional, Tuple

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from research.card_plus.dataset.calibration import (
    ZooEntryScore,
    calibrate_reward_zoo,
    difficulty_report_for_reward,
    score_reward_on_episodes,
)
from card_plus.dataset.rescore import load_dataset_episodes
from card_plus.dataset.scoring import DEFAULT_GATE_WEIGHT_PROFILE, GATE_WEIGHT_PROFILES
from research.card_plus.dataset.reward_zoo import (
    ZooReward,
    build_zoo,
    save_zoo_json,
)
from card_plus.dataset.learned_judge import load_judge
from card_plus.io_utils import atomic_write_text, json_safe
from card_plus.logging_utils import append_cost_event


def _load_base(path: Optional[str]) -> List[Tuple[str, str]]:
    if not path:
        return []
    p = Path(path)
    code = p.read_text(encoding="utf-8")
    return [(p.stem, code)]


def main() -> int:
    p = argparse.ArgumentParser(description="CARD+ Phase-2 reward zoo calibration")
    p.add_argument("--dataset", type=str, required=True)
    p.add_argument("--split", type=str, default="val", choices=("all", "train", "val"))
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--zoo", type=str, default="", help="Existing zoo JSON (optional)")
    p.add_argument("--base-reward", type=str, default="", help="specific.py to mutate")
    p.add_argument(
        "--harvest-runs",
        nargs="*",
        default=[],
        help="Run dirs with code_*/candidates",
    )
    p.add_argument("--out", type=str, default="results/phase2_calibration.json")
    p.add_argument("--save-zoo", type=str, default="", help="Write assembled zoo JSON")
    p.add_argument("--spearman-threshold", type=float, default=0.5)
    p.add_argument("--min-n", type=int, default=30)
    p.add_argument("--max-rewards", type=int, default=40)
    p.add_argument("--no-mutations", action="store_true")
    p.add_argument("--weight-profile", choices=tuple(GATE_WEIGHT_PROFILES),
                   default=DEFAULT_GATE_WEIGHT_PROFILE)
    p.add_argument("--online-proxy", help="Use only this zoo metadata field for calibration")
    p.add_argument("--online-human-num", type=int, help="Require this human count in the offline episodes")
    p.add_argument(
        "--learned-judge",
        type=str,
        default="",
        help="Optional G2 judge JSON (results/learned_judge_g2.json)",
    )
    args = p.parse_args()
    if args.min_n < 30:
        p.error("--min-n must be at least 30")
    judge = load_judge(args.learned_judge) if args.learned_judge else None

    rewards: List[ZooReward] = build_zoo(
        base_codes=_load_base(args.base_reward or None),
        run_dirs=args.harvest_runs or None,
        existing_zoo=args.zoo or None,
        include_mutations=not args.no_mutations,
    )
    if not rewards:
        print("No rewards in zoo. Pass --zoo, --base-reward, and/or --harvest-runs.")
        return 2
    rewards = rewards[: int(args.max_rewards)]
    if args.save_zoo:
        save_zoo_json(rewards, args.save_zoo)
        print(f"Wrote zoo ({len(rewards)}) to {args.save_zoo}")

    episodes = load_dataset_episodes(
        args.dataset,
        split=args.split,
        split_seed=int(args.split_seed),
    )
    offline_human_counts = sorted({ep.scenario.human_num for ep in episodes})
    if args.online_human_num is not None and offline_human_counts != [args.online_human_num]:
        p.error(f"offline human counts {offline_human_counts} do not match online H{args.online_human_num}")
    print(f"Scoring {len(rewards)} rewards on {len(episodes)} episodes (split={args.split})")

    entries: List[ZooEntryScore] = []
    skipped_rewards = []
    label_sources = set()
    difficulty = None
    for i, r in enumerate(rewards):
        try:
            composite, metrics, _report = score_reward_on_episodes(
                r.code, episodes, learned_judge=judge, weight_profile=args.weight_profile
            )
        except Exception as exc:
            skipped_rewards.append({"reward_id": r.reward_id, "reason": str(exc)})
            print(f"  skip {r.reward_id}: {exc}")
            continue
        meta = dict(r.meta or {})
        if args.online_proxy is not None:
            proxy = meta.get(args.online_proxy)
            label_name = args.online_proxy
        else:
            proxy = meta.get("online_proxy")
            label_name = str(meta.get("primary_name") or "online_success")
            for key in ("mean_progress", "version_score", "mean_return", "peak_success"):
                if proxy is None and meta.get(key) is not None:
                    proxy, label_name = meta[key], key
                    break
            if proxy is None:
                proxy = r.online_success
        proxy = float(proxy) if proxy is not None else None
        if proxy is not None and not math.isfinite(proxy):
            proxy = None
        online_success = r.online_success if args.online_proxy is None or proxy is not None else None
        if (proxy is not None or online_success is not None) and meta.get("label_source"):
            label_sources.add(meta["label_source"].replace("\\", "/"))
        entries.append(
            ZooEntryScore(
                reward_id=r.reward_id,
                composite=composite,
                metrics=metrics,
                online_success=online_success,
                online_proxy=proxy,
                label_name=label_name,
                source=r.source,
            )
        )
        print(
            f"  [{i+1}/{len(rewards)}] {r.reward_id}: composite={composite:.4f} "
            f"online={r.online_success} proxy={proxy} ({label_name})"
        )
        if difficulty is None:
            try:
                difficulty = difficulty_report_for_reward(r.code, episodes)
            except Exception:
                difficulty = {}

    report = calibrate_reward_zoo(
        entries,
        spearman_threshold=float(args.spearman_threshold),
        min_n=int(args.min_n),
        weight_profile=args.weight_profile,
    )
    report.difficulty_metrics = difficulty or {}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = report.to_dict()
    payload.update(
        dataset=args.dataset,
        split=args.split,
        n_episodes=len(episodes),
        dataset_human_counts=offline_human_counts,
        online_human_num=args.online_human_num,
        online_proxy_names=sorted({e.label_name for e in entries if e.calibration_target() is not None}),
        label_sources=sorted(label_sources),
        weight_profile=args.weight_profile,
        zoo=args.zoo,
        skipped_rewards=skipped_rewards,
    )
    if args.learned_judge:
        payload["learned_judge"] = args.learned_judge
    atomic_write_text(out, json.dumps(json_safe(payload), indent=2, allow_nan=False) + "\n")
    append_cost_event(
        str(out.parent),
        stage="phase2_calibration",
        llm_calls=0,
        extra={
            "n_rewards": len(entries),
            "spearman": report.spearman,
            "kendall": report.kendall,
            "go": report.go,
        },
    )
    print(
        f"Spearman={report.spearman:.3f} Kendall={report.kendall:.3f} "
        f"N={report.n} Go={report.go}"
    )
    for note in report.notes:
        print(f"  note: {note}")
    print(f"Wrote {out}")
    return 0 if (report.go or report.n < int(args.min_n)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
