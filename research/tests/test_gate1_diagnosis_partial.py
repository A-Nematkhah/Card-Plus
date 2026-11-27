import json

import numpy as np
import pytest
from scipy.stats import rankdata

pytest.importorskip("card_plus.io_utils")
from research.scripts.gate1_diagnosis_partial import partial_inference, partial_spearman  # noqa: E402
from scripts.gate1_label_validity import digest, freeze_or_verify, select_corners  # noqa: E402


def test_penalty_proxy_loses_its_association_when_adjusted():
    rng = np.random.default_rng(4)
    penalty = rng.normal(size=400)
    x = penalty + rng.normal(scale=0.35, size=len(penalty))
    y = -penalty + rng.normal(scale=0.35, size=len(penalty))
    assert abs(partial_spearman(x, y, penalty)) < 0.15


def test_independent_signal_survives_penalty_adjustment():
    rng = np.random.default_rng(7)
    penalty, signal, noise = rng.normal(size=(3, 350))
    assert partial_spearman(penalty + signal, -penalty + signal + noise * 0.2, penalty) > 0.8


def test_partial_matches_projection_of_average_ranks():
    x = np.array([1, 3, 2, 9, 5, 8, 6, 7])
    y = np.array([0, 1, 4, 2, 9, 3, 8, 5])
    z = np.column_stack([[3, 3, 4, 1, 2, 5, 8, 6], [0, 2, 1, 0, 4, 3, 9, 8]])
    design = np.column_stack([np.ones(len(x)), rankdata(z, axis=0)])
    projector = np.eye(len(x)) - design @ np.linalg.solve(design.T @ design, design.T)
    expected = np.corrcoef(projector @ rankdata(x), projector @ rankdata(y))[0, 1]
    assert partial_spearman(x, y, z) == pytest.approx(expected)
    stats = partial_inference(x, y, z, list("aaaabbbb"), n_boot=50, n_perm=99, seed=4)
    assert stats["rho"] == pytest.approx(expected)
    assert 0 < stats["grouped_p"] <= 1
    assert stats["cluster_ci95"] is not None


def test_corners_keep_distinct_candidates_and_explain_empty_corners():
    rows = [{"name": str(i), "code_hash": str(i), "progress_50k": 25-i,
             "offline_metrics": {"composite": i, "mean_collided": -i}}
            for i in range(26)]
    selected = select_corners(rows)
    assert selected == select_corners(list(reversed(rows)))
    assert len({r["code_hash"] for r in selected}) == 10
    assert sum(r["reason"].startswith("Fallback") for r in selected) == 4
    assert sorted(r["selection"] for r in selected).count("high_composite_high_progress") == 2


def test_preregistration_refuses_tampering(tmp_path):
    path = tmp_path / "prereg.json"
    document = {"seeds": [3, 4]}
    document["prereg_hash"] = digest(document)
    freeze_or_verify(path, document, dry_run=True)
    freeze_or_verify(path, document, dry_run=False)
    path.write_text(json.dumps({**document, "seeds": [1, 2]}), encoding="utf-8")
    with pytest.raises(ValueError, match="hash does not match"):
        freeze_or_verify(path, document, dry_run=False)
