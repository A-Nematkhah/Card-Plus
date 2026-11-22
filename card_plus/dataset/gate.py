"""Offline dataset gate: keep only rewards that separate outcomes well.

Composite (calibrated redesign v2)::
  composite = 0.05*offline_rank + 0.15*separation + 0.65*anti_hack
              + 0.15*intra_scenario

Optional G2: ``--dataset_learned_judge PATH`` replaces composite with a signed
learned judge mapped to ~(0,1) via ``gate_score`` (pair/anti_hack floors remain).

Keep also requires pair floors, static anti-farm rules, and hard anti_hack probes.

Mode ``warn``: never skip RL; append report to feedback.
Mode ``gate``: skip RL when keep is False.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from time import perf_counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from card_plus.dataset.anti_hack_probes import run_anti_hack_probes
from card_plus.dataset.attribution import (
    failed_pair_attributions,
    format_attribution_block,
)
from card_plus.dataset.counterfactual import (
    run_counterfactual,
    write_counterfactual_report,
)
from card_plus.dataset.rescore import (
    PairAccuracy,
    RescoreReport,
    RewardEvaluationError,
    dataset_episode_paths,
    load_dataset_episodes,
    load_reward_fn_from_code,
    rescore_episodes_detailed,
)
from card_plus.dataset.reward_static import check_reward_code_static
from card_plus.logging_utils import record_cost_event
from card_plus.dataset.learned_judge import LearnedJudge, load_judge
from card_plus.dataset.scoring import (
    build_calibrated_metrics,
    offline_rank_score,
    prepare_scenario_reference,
)

logger = logging.getLogger(__name__)
PathLike = Union[str, Path]

# Module-level cache: one-step processes are short-lived; helps within a step.
_EPISODE_CACHE: Dict[str, tuple] = {}
_JUDGE_CACHE: Dict[str, LearnedJudge] = {}


def _load_judge_cached(path: str) -> Optional[LearnedJudge]:
    p = str(path or "").strip()
    if not p:
        return None
    if p not in _JUDGE_CACHE:
        _JUDGE_CACHE[p] = load_judge(p)
    return _JUDGE_CACHE[p]


@dataclass
class DatasetGateThresholds:
    min_success_collided: float = 0.85
    min_success_timeout: float = 0.80
    min_timeout_collided: float = 0.60
    min_progress_auc: float = 0.75
    # Calibrated for discriminative composite (low rank weight + intra/sep/hack).
    # Empirically: farm≈0.53, weak-but-passing LLM≈0.74, strong≈0.79–0.80.
    min_composite: float = 0.75
    min_anti_hack: float = 0.65
    min_separation: float = 0.70
    w_success_collided: float = 0.35
    w_success_timeout: float = 0.25
    w_timeout_collided: float = 0.25
    w_progress_auc: float = 0.15


@dataclass
class DatasetGateConfig:
    use_dataset_rescore: bool = False
    dataset_path: str = ""
    dataset_mode: str = "gate"  # warn | gate
    thresholds: DatasetGateThresholds = field(default_factory=DatasetGateThresholds)
    tpe_v1_threshold: float = 0.8  # reported only; not part of keep rule
    # Phase-1 flags (default off → golden bit-identical).
    dataset_gate_attribution: bool = False
    dataset_suicide_probe: bool = False
    dataset_counterfactual: bool = False
    # Phase-2: train/val scenario split (default all = legacy behavior).
    dataset_split: str = "all"  # all | train | val
    dataset_split_seed: int = 0
    dataset_val_fraction: float = 0.25
    # Phase-3: structure vs coefficient separation (default off).
    dataset_optimize_coeffs: bool = False
    dataset_coeff_method: str = "auto"  # auto | de | cma | random
    dataset_coeff_max_evals: int = 40
    dataset_structure_prompt: bool = False
    dataset_max_diff_gate: bool = False
    max_diff_lines: int = 60
    # G2 learned judge (default off). Path to results/learned_judge_g2.json.
    dataset_learned_judge: str = ""

    @property
    def enabled(self) -> bool:
        return bool(self.use_dataset_rescore and self.dataset_path)


def add_dataset_gate_arguments(parser: Any) -> None:
    defaults = DatasetGateThresholds()
    g = parser.add_argument_group("dataset gate (CrowdNav offline)")
    g.add_argument(
        "--use_dataset_rescore",
        action="store_true",
        default=False,
        help="Rescore reward on a fixed CrowdNav dataset before/around RL",
    )
    g.add_argument(
        "--dataset_path",
        type=str,
        default="",
        help="Dataset directory with index.json (e.g. results/datasets/crowdnav_ds_v1)",
    )
    g.add_argument(
        "--dataset_mode",
        type=str,
        default="gate",
        choices=("warn", "gate"),
        help="warn=feedback only; gate=skip RL when metrics fail",
    )
    g.add_argument("--dataset_min_success_collided", type=float, default=defaults.min_success_collided)
    g.add_argument("--dataset_min_success_timeout", type=float, default=defaults.min_success_timeout)
    g.add_argument("--dataset_min_timeout_collided", type=float, default=defaults.min_timeout_collided)
    g.add_argument("--dataset_min_progress_auc", type=float, default=defaults.min_progress_auc)
    g.add_argument(
        "--dataset_min_composite",
        type=float,
        default=defaults.min_composite,
        help="Min calibrated composite (rank+sep+anti_hack+intra)",
    )
    g.add_argument("--dataset_min_anti_hack", type=float, default=defaults.min_anti_hack)
    g.add_argument("--dataset_min_separation", type=float, default=defaults.min_separation)
    g.add_argument(
        "--llm_candidates",
        type=int,
        default=5,
        help="When dataset gate is on: generate this many passing rewards, then train the best",
    )
    g.add_argument(
        "--llm_candidate_retries",
        type=int,
        default=5,
        help="Max rewrite attempts per candidate slot after a gate reject",
    )
    g.add_argument(
        "--dataset_gate_attribution",
        action="store_true",
        default=False,
        help="Append per-sub-reward attribution on failed outcome pairs to gate feedback",
    )
    g.add_argument(
        "--dataset_suicide_probe",
        action="store_true",
        default=False,
        help="Require early-collision probe mean < long-wander mean",
    )
    g.add_argument(
        "--dataset_counterfactual",
        action="store_true",
        default=False,
        help="Write component drop/x2 counterfactual report next to gate JSON",
    )
    g.add_argument(
        "--dataset_split",
        type=str,
        default="all",
        choices=("all", "train", "val"),
        help="Phase-2: score gate on train/val scenario split (default all)",
    )
    g.add_argument(
        "--dataset_split_seed",
        type=int,
        default=0,
        help="Seed for creating scenario_split.json when missing",
    )
    g.add_argument(
        "--dataset_val_fraction",
        type=float,
        default=0.25,
        help="Val fraction when creating scenario_split.json",
    )
    g.add_argument(
        "--dataset_optimize_coeffs",
        action="store_true",
        default=False,
        help="Phase-3: after a candidate passes, tune numeric coeffs on train composite",
    )
    g.add_argument(
        "--dataset_coeff_method",
        type=str,
        default="auto",
        choices=("auto", "de", "cma", "random"),
        help="Optimizer for --dataset_optimize_coeffs",
    )
    g.add_argument(
        "--dataset_coeff_max_evals",
        type=int,
        default=40,
        help="Max objective evals for coefficient optimization",
    )
    g.add_argument(
        "--dataset_structure_prompt",
        action="store_true",
        default=False,
        help="Ask Coder for structure/placeholders; coeffs tuned offline",
    )
    # --dataset_max_diff_gate / --max_diff_lines live in card_plus.config
    # (add_card_plus_arguments); do not re-register here.
    g.add_argument(
        "--dataset_learned_judge",
        type=str,
        default="",
        help="G2: path to learned_judge JSON (signed offline→online proxy). Default off.",
    )


def dataset_gate_from_args(args: Any) -> DatasetGateConfig:
    # Fallbacks must match DatasetGateThresholds / argparse defaults (not softer).
    defaults = DatasetGateThresholds()
    th = DatasetGateThresholds(
        min_success_collided=float(
            getattr(args, "dataset_min_success_collided", defaults.min_success_collided)
        ),
        min_success_timeout=float(
            getattr(args, "dataset_min_success_timeout", defaults.min_success_timeout)
        ),
        min_timeout_collided=float(
            getattr(args, "dataset_min_timeout_collided", defaults.min_timeout_collided)
        ),
        min_progress_auc=float(
            getattr(args, "dataset_min_progress_auc", defaults.min_progress_auc)
        ),
        min_composite=float(getattr(args, "dataset_min_composite", defaults.min_composite)),
        min_anti_hack=float(getattr(args, "dataset_min_anti_hack", defaults.min_anti_hack)),
        min_separation=float(getattr(args, "dataset_min_separation", defaults.min_separation)),
    )
    return DatasetGateConfig(
        use_dataset_rescore=bool(getattr(args, "use_dataset_rescore", False)),
        dataset_path=str(getattr(args, "dataset_path", "") or ""),
        dataset_mode=str(getattr(args, "dataset_mode", "gate")),
        thresholds=th,
        dataset_gate_attribution=bool(getattr(args, "dataset_gate_attribution", False)),
        dataset_suicide_probe=bool(getattr(args, "dataset_suicide_probe", False)),
        dataset_counterfactual=bool(getattr(args, "dataset_counterfactual", False)),
        dataset_split=str(getattr(args, "dataset_split", "all") or "all"),
        dataset_split_seed=int(getattr(args, "dataset_split_seed", 0) or 0),
        dataset_val_fraction=float(getattr(args, "dataset_val_fraction", 0.25) or 0.25),
        dataset_optimize_coeffs=bool(getattr(args, "dataset_optimize_coeffs", False)),
        dataset_coeff_method=str(getattr(args, "dataset_coeff_method", "auto") or "auto"),
        dataset_coeff_max_evals=int(getattr(args, "dataset_coeff_max_evals", 40) or 40),
        dataset_structure_prompt=bool(getattr(args, "dataset_structure_prompt", False)),
        dataset_max_diff_gate=bool(getattr(args, "dataset_max_diff_gate", False)),
        max_diff_lines=int(
            getattr(args, "dataset_max_diff_lines", None)
            or getattr(args, "max_diff_lines", 60)
            or 60
        ),
        dataset_learned_judge=str(getattr(args, "dataset_learned_judge", "") or ""),
    )


def _pair_map(report: RescoreReport) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for pa in report.pair_accuracies:
        out[pa.pair] = float(pa.accuracy) if pa.n_pairs > 0 else float("nan")
    return out


def composite_score(report: RescoreReport, th: DatasetGateThresholds) -> float:
    """Backward-compatible name: returns offline_rank only (not full calibrated)."""
    return offline_rank_score(
        report,
        w_success_collided=th.w_success_collided,
        w_success_timeout=th.w_success_timeout,
        w_timeout_collided=th.w_timeout_collided,
        w_progress_auc=th.w_progress_auc,
    )


@dataclass
class DatasetGateResult:
    keep: bool
    skip_rl: bool
    mode: str
    composite: float
    reasons: List[str]
    report: RescoreReport
    metrics: Dict[str, float]
    attribution_text: str = ""
    fingerprint: Optional[Dict[str, str]] = None

    @property
    def scored(self) -> bool:
        return self.report.n_episodes > 0 and math.isfinite(self.composite)

    def feedback_text(self) -> str:
        status = "PASS" if self.keep else "FAIL"
        lines = [
            f"Offline dataset gate ({self.mode}): {status}",
            f"  composite={self.composite:.4f} "
            f"(rank={self.metrics.get('offline_rank', float('nan')):.4f} "
            f"sep={self.metrics.get('separation', float('nan')):.4f} "
            f"anti_hack={self.metrics.get('anti_hack', float('nan')):.4f} "
            f"intra={self.metrics.get('intra_scenario', float('nan')):.4f})",
            f"  success/collided={self.metrics.get('success/collided', float('nan')):.4f}",
            f"  success/timeout={self.metrics.get('success/timeout', float('nan')):.4f}",
            f"  timeout/collided={self.metrics.get('timeout/collided', float('nan')):.4f}",
            f"  progress_auc={self.metrics.get('progress_auc', float('nan')):.4f}",
            f"  tpe_v1_rate={self.metrics.get('tpe_v1_rate', float('nan'))}",
        ]
        # Floor gaps help diagnose miscalibrated thresholds.
        for key, gap_key in (
            ("success/collided", "gap_success_collided"),
            ("success/timeout", "gap_success_timeout"),
            ("timeout/collided", "gap_timeout_collided"),
            ("progress_auc", "gap_progress_auc"),
        ):
            if gap_key in self.metrics:
                lines.append(
                    f"  {key} gap_to_floor={self.metrics.get(gap_key, float('nan')):.4f}"
                )
        if "flee_mean" in self.metrics:
            lines.append(
                f"  probes: progress={self.metrics.get('progress_mean', float('nan')):.4f} "
                f"flee={self.metrics.get('flee_mean', float('nan')):.4f} "
                f"orbit={self.metrics.get('orbit_mean', float('nan')):.4f}"
            )
        if "suicide_mean" in self.metrics:
            lines.append(
                f"  suicide_probe: suicide={self.metrics.get('suicide_mean', float('nan')):.4f} "
                f"wander={self.metrics.get('wander_mean', float('nan')):.4f}"
            )
        if self.reasons:
            lines.append("  failures: " + "; ".join(self.reasons))
        if self.attribution_text:
            lines.append(self.attribution_text.rstrip())
        if self.skip_rl:
            lines.append(
                "  RL skipped: reward did not meet calibrated keep criteria. "
                "Need strong outcome separation AND anti-hack margins "
                "(prefer goal progress over flee/orbit probes)."
            )
        return "\n".join(lines) + "\n"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "keep": self.keep,
            "skip_rl": self.skip_rl,
            "mode": self.mode,
            "composite": self.composite,
            "reasons": list(self.reasons),
            "metrics": dict(self.metrics),
            "report": self.report.to_dict(),
            "fingerprint": self.fingerprint,
            "attribution_text": self.attribution_text,
        }


def evaluate_pair_floors(
    report: RescoreReport,
    th: Optional[DatasetGateThresholds] = None,
) -> tuple:
    """Check legacy pair/AUC floors. Return (ok, reasons, offline_rank, pair_metrics)."""
    th = th or DatasetGateThresholds()
    pairs = _pair_map(report)
    a = pairs.get("success/collided", float("nan"))
    b = pairs.get("success/timeout", float("nan"))
    c = pairs.get("timeout/collided", float("nan"))
    d = float(report.progress_auc)
    rank = composite_score(report, th)
    reasons: List[str] = []

    def _check(name: str, value: float, minimum: float) -> None:
        # Missing outcome pairs (NaN) must fail the floor — do not silently skip.
        if value != value:
            reasons.append(f"{name}=nan (missing outcome pair / undefined)")
            return
        if value < minimum:
            reasons.append(f"{name}={value:.4f} < {minimum:.2f}")

    _check("success/collided", a, th.min_success_collided)
    _check("success/timeout", b, th.min_success_timeout)
    _check("timeout/collided", c, th.min_timeout_collided)
    # progress_auc field = outcome return AUC (success vs fail); name kept for compat.
    _check("progress_auc", d, th.min_progress_auc)

    metrics = {
        "success/collided": a,
        "success/timeout": b,
        "timeout/collided": c,
        "progress_auc": d,
        "offline_rank": rank,
        "tpe_v1_rate": float("nan") if report.tpe_v1_rate is None else float(report.tpe_v1_rate),
    }
    return (len(reasons) == 0), reasons, rank, metrics


def _json_safe(obj: Any) -> Any:
    """Replace NaN/Inf so dataset_gate_*.json stays valid JSON."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    return obj


def _dataset_digest(dataset_path: PathLike) -> str:
    root = Path(dataset_path).resolve()
    paths = dataset_episode_paths(root)
    index = root / "index.json"
    if index.is_file():
        paths.insert(0, index)
    contents = [(str(path), hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths]
    return hashlib.sha256(json.dumps([str(root), contents]).encode("utf-8")).hexdigest()


def _gate_fingerprint(cfg: DatasetGateConfig, code: str) -> Dict[str, str]:
    settings = {
        # Keep the settings digest stable for historical configurations.
        "thresholds": {**asdict(cfg.thresholds), "min_offline_rank": 0.75},
        "tpe_v1_threshold": cfg.tpe_v1_threshold,
    }
    optional = {
        key: value for key, value in asdict(cfg).items()
        if key not in {"thresholds", "tpe_v1_threshold", "dataset_path", "dataset_mode", "use_dataset_rescore"}
        and value != getattr(DatasetGateConfig(), key)
    }
    if cfg.dataset_learned_judge:
        optional["judge_digest"] = hashlib.sha256(Path(cfg.dataset_learned_judge).read_bytes()).hexdigest()
    if optional:
        settings.update(optional)
    return {
        "scoring_version": "3",
        "reward": hashlib.sha256(code.replace("\r\n", "\n").encode("utf-8")).hexdigest(),
        "dataset": _dataset_digest(cfg.dataset_path),
        "settings": hashlib.sha256(json.dumps(settings, sort_keys=True).encode("utf-8")).hexdigest(),
    }


def _load_episodes_cached(dataset_path: PathLike, digest: str, **split_options) -> tuple:
    root = str(Path(dataset_path).resolve())
    key = (root, tuple(sorted(split_options.items())))
    cached = _EPISODE_CACHE.get(key)
    if cached is None or cached[0] != digest:
        logger.info("Loading dataset episodes from %s", root)
        episodes = load_dataset_episodes(root, **split_options)
        cached = (digest, episodes, prepare_scenario_reference(episodes))
        _EPISODE_CACHE[key] = cached
    return cached[1], cached[2]


def write_dataset_gate_report(
    result: DatasetGateResult,
    run_dir: PathLike,
    step: Optional[int] = None,
    report_suffix: Optional[str] = None,
) -> None:
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"_{step}" if step is not None else ""
    if report_suffix:
        tag = f"{tag}_{report_suffix}"
    out = out_dir / f"dataset_gate{tag}.json"
    out.write_text(json.dumps(_json_safe(result.to_dict()), indent=2), encoding="utf-8")
    logger.info("Wrote dataset gate report to %s", out)


def run_dataset_gate(
    cfg: DatasetGateConfig,
    *,
    reward_code: Optional[str] = None,
    reward_path: Optional[PathLike] = None,
    run_dir: Optional[PathLike] = None,
    step: Optional[int] = None,
    report_suffix: Optional[str] = None,
) -> Optional[DatasetGateResult]:
    """Rescore reward on dataset and decide keep/skip. None if disabled."""
    if not cfg.enabled:
        return None
    started = perf_counter()
    path = Path(cfg.dataset_path)
    if not path.is_dir():
        raise FileNotFoundError(f"dataset_path not found: {path}")

    if reward_path is not None:
        code_text = Path(reward_path).read_text(encoding="utf-8")
    elif reward_code is not None:
        code_text = str(reward_code)
    else:
        raise ValueError("run_dataset_gate needs reward_code or reward_path")

    th = cfg.thresholds
    mode = str(cfg.dataset_mode).lower()
    fingerprint = _gate_fingerprint(cfg, code_text)
    static_ok, static_reasons = check_reward_code_static(code_text)
    if static_ok:
        try:
            reward_fn = load_reward_fn_from_code(code_text)
        except ValueError as exc:
            static_ok, static_reasons = False, [str(exc)]
    reasons = [f"static: {reason}" for reason in static_reasons] if not static_ok else []
    if not reasons:
        split_options = {}
        if cfg.dataset_split not in ("all", "", None):
            split_options = {
                "split": cfg.dataset_split, "split_seed": cfg.dataset_split_seed,
                "val_fraction": cfg.dataset_val_fraction,
            }
        episodes, scenario_reference = _load_episodes_cached(path, fingerprint["dataset"], **split_options)
        try:
            report, labeled, returns = rescore_episodes_detailed(
                episodes,
                reward_fn,
                threshold=cfg.tpe_v1_threshold,
                reward_code=code_text,
            )
            probe = (
                run_anti_hack_probes(reward_fn, use_suicide_probe=True)
                if cfg.dataset_suicide_probe else run_anti_hack_probes(reward_fn)
            )
        except RewardEvaluationError as exc:
            reasons = [f"runtime: {exc}"]
    if reasons:
        empty = RescoreReport(
            n_episodes=0,
            mean_return=0.0,
            outcome_counts={},
            progress_auc=0.0,
            tpe_v1_rate=None,
            pair_accuracies=[
                PairAccuracy("success/collided", 0, float("nan")),
                PairAccuracy("success/timeout", 0, float("nan")),
                PairAccuracy("timeout/collided", 0, float("nan")),
            ],
        )
        result = DatasetGateResult(
            keep=False,
            skip_rl=bool(mode == "gate"),
            mode=mode,
            composite=0.0,
            reasons=reasons,
            report=empty,
            metrics={"composite": 0.0, "offline_rank": 0.0, "separation": 0.0, "anti_hack": 0.0},
            fingerprint=fingerprint,
        )
        if run_dir is not None:
            record_cost_event(run_dir, "gate_evaluated", step=step, candidate=report_suffix,
                              seconds=perf_counter() - started)
            write_dataset_gate_report(result, run_dir, step, report_suffix)
        print(
            f"[dataset_gate] keep=False skip_rl={result.skip_rl} composite=0.0000 "
            f"reasons={reasons}"
        )
        return result

    _pairs_ok, reasons, rank, _pair_metrics = evaluate_pair_floors(report, th)

    if not probe.ok:
        reasons = list(reasons) + [f"anti_hack: {r}" for r in probe.reasons]

    judge = _load_judge_cached(str(cfg.dataset_learned_judge or ""))
    composite, metrics = build_calibrated_metrics(
        report, labeled, returns, probe.metrics, offline_rank=rank,
        scenario_reference=scenario_reference,
        learned_judge=judge,
    )
    if judge is not None:
        metrics["g2_judge"] = 1.0
    metrics["floor_gap_success_collided"] = _pair_metrics["success/collided"] - th.min_success_collided
    metrics["floor_gap_success_timeout"] = _pair_metrics["success/timeout"] - th.min_success_timeout
    metrics["floor_gap_timeout_collided"] = _pair_metrics["timeout/collided"] - th.min_timeout_collided
    metrics["gap_progress_auc"] = _pair_metrics["progress_auc"] - th.min_progress_auc

    # G2 gate_score is a z-sigmoid (~0.5 at train mean); absolute 0.75 floor
    # would reject most rewards. Rank via composite; keep floors on pairs/hack.
    if judge is None and composite < th.min_composite:
        reasons.append(f"composite={composite:.4f} < {th.min_composite:.2f}")
    elif judge is not None:
        metrics["composite_floor_skipped"] = 1.0
    ah = metrics.get("anti_hack", float("nan"))
    if ah == ah and ah < th.min_anti_hack:
        reasons.append(f"anti_hack={ah:.4f} < {th.min_anti_hack:.2f}")
    sep = metrics.get("separation", float("nan"))
    if sep == sep and sep < th.min_separation:
        reasons.append(f"separation={sep:.4f} < {th.min_separation:.2f}")

    attribution_text = ""
    if cfg.dataset_gate_attribution and reasons:
        floors = {
            "success/collided": th.min_success_collided,
            "success/timeout": th.min_success_timeout,
            "timeout/collided": th.min_timeout_collided,
        }
        attrs = failed_pair_attributions(
            labeled,
            reward_fn,
            pair_metrics=_pair_metrics,
            floors=floors,
        )
        attribution_text = format_attribution_block(attrs)
        metrics["attribution_n_pairs"] = float(len(attrs))

    keep = len(reasons) == 0
    skip_rl = bool(mode == "gate" and not keep)
    result = DatasetGateResult(
        keep=keep,
        skip_rl=skip_rl,
        mode=mode,
        composite=composite,
        reasons=reasons,
        report=report,
        metrics=metrics,
        fingerprint=fingerprint,
        attribution_text=attribution_text,
    )

    if run_dir is not None:
        record_cost_event(run_dir, "gate_evaluated", step=step, candidate=report_suffix,
                          seconds=perf_counter() - started)
        write_dataset_gate_report(result, run_dir, step, report_suffix)
        if cfg.dataset_counterfactual:
            tag = f"_{step}" if step is not None else ""
            if report_suffix:
                tag = f"{tag}_{report_suffix}"
            cf = run_counterfactual(labeled, reward_fn)
            cf_path = Path(run_dir) / f"dataset_gate{tag}_counterfactual.json"
            write_counterfactual_report(cf, cf_path)

    print(
        f"[dataset_gate] keep={keep} skip_rl={skip_rl} composite={composite:.4f} "
        f"(rank={metrics.get('offline_rank', float('nan')):.4f} "
        f"sep={metrics.get('separation', float('nan')):.4f} "
        f"anti_hack={metrics.get('anti_hack', float('nan')):.4f} "
        f"intra={metrics.get('intra_scenario', float('nan')):.4f}) "
        f"reasons={reasons or '-'}"
    )
    return result


def should_skip_rl_for_dataset_gate(result: Optional[DatasetGateResult]) -> bool:
    return bool(result is not None and result.skip_rl)


def load_or_run_dataset_gate(
    cfg: DatasetGateConfig, *, reward_code: str, run_dir: PathLike, reward_step: int,
) -> Optional[DatasetGateResult]:
    """Use a matching report or refresh it for the same reward round."""
    if not cfg.enabled:
        return None
    report_path = Path(run_dir) / f"dataset_gate_{reward_step}.json"
    result = load_dataset_gate_result_json(report_path, cfg=cfg, reward_code=reward_code)
    if result is not None:
        logger.info("Reusing dataset gate report %s", report_path)
        record_cost_event(run_dir, "gate_reused", step=reward_step)
        return result
    return run_dataset_gate(cfg, reward_code=reward_code, run_dir=run_dir, step=reward_step)


def load_dataset_gate_result_json(
    path: PathLike,
    *,
    mode: Optional[str] = None,
    cfg: Optional[DatasetGateConfig] = None,
    reward_code: Optional[str] = None,
) -> Optional[DatasetGateResult]:
    """Read a report, verifying its inputs when it is used for a new decision."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        result = _parse_dataset_gate_report(data, mode or (cfg.dataset_mode if cfg is not None else None))
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        logger.warning("Could not load dataset gate json %s: %s", p, exc)
        return None
    if cfg is not None:
        if reward_code is None or not result.fingerprint or result.fingerprint != _gate_fingerprint(cfg, reward_code):
            return None
    return result


def _parse_dataset_gate_report(data: Any, mode: Optional[str]) -> DatasetGateResult:
    if not isinstance(data, dict) or type(data.get("keep")) is not bool:
        raise ValueError("expected a gate report with a boolean keep field")
    report_data = data.get("report") or {}
    metrics_raw = data.get("metrics") or {}
    if not isinstance(report_data, dict) or not isinstance(metrics_raw, dict):
        raise ValueError("expected report and metrics objects")
    pairs_raw = report_data.get("pair_accuracies") or []
    pair_accuracies = [
        PairAccuracy(
            pair=str(pa.get("pair", "")),
            n_pairs=int(pa.get("n_pairs", 0) or 0),
            accuracy=float(pa["accuracy"])
            if pa.get("accuracy") is not None
            else float("nan"),
        )
        for pa in pairs_raw
        if isinstance(pa, dict)
    ]
    report = RescoreReport(
        n_episodes=int(report_data.get("n_episodes", 0) or 0),
        mean_return=float(report_data.get("mean_return", 0.0) or 0.0),
        outcome_counts=dict(report_data.get("outcome_counts") or {}),
        progress_auc=float(report_data["progress_auc"])
        if report_data.get("progress_auc") is not None
        else float("nan"),
        tpe_v1_rate=(
            None
            if report_data.get("tpe_v1_rate") is None
            else float(report_data["tpe_v1_rate"])
        ),
        pair_accuracies=pair_accuracies,
        extras=dict(report_data.get("extras") or {}),
    )
    mode_s = str(mode or data.get("mode") or "gate")
    keep = data["keep"]
    skip_rl = mode_s.lower() == "gate" and not keep
    metrics = {str(k): float(v) if v is not None else float("nan") for k, v in metrics_raw.items()}
    composite = float(data.get("composite", 0.0) or 0.0)
    if not math.isfinite(composite):
        raise ValueError("expected a finite composite score")
    return DatasetGateResult(
        keep=keep,
        skip_rl=skip_rl,
        mode=mode_s,
        composite=composite,
        reasons=[str(r) for r in (data.get("reasons") or [])],
        report=report,
        metrics=metrics,
        fingerprint=data.get("fingerprint"),
        attribution_text=str(data.get("attribution_text") or ""),
    )
