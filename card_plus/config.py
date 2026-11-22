"""CARD+ configuration (all flags default False for baseline reproducibility)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, Mapping, Optional


@dataclass
class CardPlusConfig:
    use_archive_rollback: bool = False
    use_subreward_stats: bool = False
    use_tpe_v2: bool = False
    # archive / rollback
    score_last_k_evals: int = 3
    rollback_margin: float = 0.05
    # Phase-4: rollback only if drop > margin + rollback_std_k * score_std.
    rollback_std_k: float = 0.0
    rollback_score_std: Optional[float] = None
    use_asha_screen: bool = False
    asha_n_seeds: int = 2
    score_final_version: bool = True
    max_diff_lines: int = 60
    # Phase-5
    use_hypothesis_loop: bool = False
    use_failure_cluster_feedback: bool = False
    dataset_max_diff_gate: bool = False
    # Last train step of this run (no further Coder query follows). None = unknown.
    card_plus_max_step: Optional[int] = None
    # sub-reward stats
    dominant_share: float = 0.6
    sparse_nonzero_frac: float = 0.05
    inert_std_eps: float = 1e-6
    neg_corr_threshold: float = -0.2
    max_feedback_lines: int = 25
    # tpe v2
    tpe_v2_mode: str = "warn"  # "warn" | "gate"
    tpe_v2_min_trajs: int = 10
    tpe_v2_tau_dense: float = 0.3
    # Require full-reward progress correlation AND a sparse-vs-dense gap before
    # labeling "hacked". Avoids false positives when both rho_full and rho_dense
    # are weak/negative (common with distance penalties that still train well).
    tpe_v2_sparse_gap: float = 0.2
    # If on-policy last-k success is at least this, omit dense-shaping nag text.
    suppress_hacked_feedback_score: float = 0.9
    progress_validation_auc_min: float = 0.9

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def any_enabled(self) -> bool:
        return bool(
            self.use_archive_rollback
            or self.use_subreward_stats
            or self.use_tpe_v2
            or self.use_asha_screen
            or self.use_hypothesis_loop
            or self.use_failure_cluster_feedback
            or self.dataset_max_diff_gate
        )


def card_plus_from_args(args: Any) -> CardPlusConfig:
    """Build CardPlusConfig from an argparse Namespace (missing attrs → defaults)."""
    kwargs: Dict[str, Any] = {}
    for f in fields(CardPlusConfig):
        if hasattr(args, f.name):
            kwargs[f.name] = getattr(args, f.name)
    return CardPlusConfig(**kwargs)


def add_dataclass_arguments(group: Any, config: Any, options: Mapping[str, Any], *, prefix: str = "") -> None:
    """Register selected configuration fields, inheriting their types and defaults."""
    defaults = {f.name: f.default for f in fields(config)}
    for name, metadata in options.items():
        default = defaults[name]
        kwargs = dict(metadata)
        if type(default) is bool:
            kwargs.setdefault("action", "store_false" if default else "store_true")
        elif default is not None:
            kwargs.setdefault("type", type(default))
        group.add_argument(f"--{prefix}{name}", default=default, **kwargs)


def add_card_plus_arguments(parser: Any) -> None:
    """Register CARD+ CLI flags on an argparse parser (defaults keep baseline)."""
    group = parser.add_argument_group("CARD+")
    add_dataclass_arguments(group, CardPlusConfig, {
        'use_archive_rollback': {},
        'use_subreward_stats': {},
        'use_tpe_v2': {},
        'score_last_k_evals': {},
        'rollback_margin': {},
        'rollback_std_k': {'help': 'Phase-4: extra rollback margin = k * score_std (0=disabled)'},
        'use_asha_screen': {'help': 'Phase-4: multi-seed ASHA screen for top candidates'},
        'asha_n_seeds': {},
        'use_hypothesis_loop': {'help': 'Phase-5: hypothesis / confirm-reject feedback loop'},
        'use_failure_cluster_feedback': {'help': 'Phase-5: cluster failure_tags into Coder feedback'},
        'dataset_max_diff_gate': {'help': 'Phase-5: reject candidates whose diff vs best exceeds max_diff_lines'},
    })
    group.add_argument(
        "--no_score_final_version", action="store_false", dest="score_final_version",
        default=CardPlusConfig.score_final_version,
        help="Disable final short training for unscored last version.",
    )
    add_dataclass_arguments(group, CardPlusConfig, {
        'max_diff_lines': {},
        'card_plus_max_step': {'type': int, 'help': 'Last train step of the CARD loop (no further Coder query follows). Used for score_final_version and to suppress rollback on the last iteration.'},
        'dominant_share': {},
        'sparse_nonzero_frac': {},
        'inert_std_eps': {},
        'neg_corr_threshold': {},
        'max_feedback_lines': {},
        'tpe_v2_mode': {'choices': ['warn', 'gate']},
        'tpe_v2_min_trajs': {},
        'tpe_v2_tau_dense': {},
        'tpe_v2_sparse_gap': {'help': 'Min (rho_full - rho_dense) required with rho_full>=tau to flag hacked.'},
        'suppress_hacked_feedback_score': {'help': 'Omit dense-shaping feedback when version_score >= this (on-policy).'},
        'progress_validation_auc_min': {},
    })


def merge_card_plus_dict(cfg: CardPlusConfig, overrides: Optional[Mapping[str, Any]]) -> CardPlusConfig:
    if not overrides:
        return cfg
    data = cfg.to_dict()
    data.update({k: v for k, v in overrides.items() if k in data})
    return CardPlusConfig(**data)
