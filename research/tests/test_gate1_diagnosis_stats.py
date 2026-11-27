import numpy as np
import pytest
from scipy.stats import kendalltau, spearmanr

pytest.importorskip("card_plus.io_utils")
from research.scripts.gate1_diagnosis_common import (  # noqa: E402
    benjamini_hochberg, cluster_bootstrap_correlation, correlate, episode_labels,
    grouped_permutation_pvalue, proportional_metrics, within_group_correlation,
)
from scripts import gate1_label_validity  # noqa: E402


def test_correlation_drops_missing_pairs_and_does_not_treat_constants_as_zero():
    row = correlate([1, 2, np.nan, 4, 5], [5, 4, 3, 2, 1], n_boot=100)
    assert row["n"] == 4
    assert row["spearman"]["value"] == pytest.approx(-1)
    assert row["kendall"]["value"] == pytest.approx(-1)
    assert correlate([1, 1, 1], [1, 2, 3], n_boot=10)["spearman"]["value"] is None


def test_paired_bootstrap_is_reproducible_including_ties():
    args = ([0, 0, 1, 2, 4, 6], [0, 1, 2, 2, 6, 4])
    first = correlate(*args, n_boot=250, seed=3)
    assert first == correlate(*args, n_boot=250, seed=3)
    left, right = map(np.asarray, args)
    samples = np.random.default_rng(3).integers(0, len(left), (250, len(left)))
    for name, func in (("spearman", spearmanr), ("kendall", kendalltau)):
        values = [func(left[i], right[i]).statistic for i in samples
                  if np.ptp(left[i]) and np.ptp(right[i])]
        assert first[name]["ci95"] == pytest.approx(np.quantile(values, [0.025, 0.975]))


def test_bh_preserves_input_order_and_omits_undefined_tests():
    assert benjamini_hochberg([0.04, None, 0.001, 0.03, 0.002]) == [
        pytest.approx(0.04), None, pytest.approx(0.004), pytest.approx(0.04), pytest.approx(0.004),
    ]


def test_label_validity_defaults_to_dry_run(monkeypatch, capsys, tmp_path):
    plan = {"train_seeds": [1, 2], "training_steps": 50_000, "evaluation": {"phase": "val"}, "rewards": [
        {"name": str(i), "source": "candidate", "code_hash": str(i),
         "offline_metrics": {"composite": (25-i) / 100, "mean_collided": -i}} for i in range(26)
    ] + [{"name": "progress_baseline", "source": "control", "code_hash": "anchor",
          "offline_metrics": {"composite": 0.8, "mean_collided": -0.1}}]}
    trials = {(r["code_hash"], s): {"mean_progress": i / 100}
              for i, r in enumerate(plan["rewards"]) for s in (1, 2)}
    summary = {"seconds": 15.5 * 3600, "completed_trials": 60, "matched_scenario_hashes": ["scenario"]}
    monkeypatch.setattr(gate1_label_validity, "load_study", lambda *_: (plan, summary, trials, {}))

    def unexpected_training(*args):
        pytest.fail("Dry run reached the training entry point.")

    monkeypatch.setattr(gate1_label_validity, "train_trial", unexpected_training)
    assert gate1_label_validity.main(["--output", str(tmp_path), "--selection", "progress_extremes"]) == 0
    printed = capsys.readouterr().out
    lines = [line.lstrip() for line in printed.splitlines()]
    assert sum(line.startswith("highest |") for line in lines) == sum(line.startswith("lowest |") for line in lines) == 5
    expected = summary["seconds"] / 3600 / summary["completed_trials"] * 22 * 200_000 / plan["training_steps"]
    assert "22 trials" in printed and f"{expected:.1f} hours" in printed and "DRY RUN" in printed
    assert "requested seeds [3, 4]" in printed and "Range caveat" in printed
    assert {p.name for p in tmp_path.iterdir()} == {"label_validity_progress_extremes_selection.json",
                                                   "label_validity_progress_extremes_prereg.json"}
    with pytest.raises(ValueError, match="overlap"):
        gate1_label_validity.main(["--seeds", "1", "4", "--output", str(tmp_path)])
    gate1_label_validity.main(["--seeds", "1", "4", "--allow_seed_reuse", "--output", str(tmp_path)])
    assert "WARNING" in capsys.readouterr().out


def test_cluster_bootstrap_singletons_perfect_and_reproducible():
    result = cluster_bootstrap_correlation(range(6), range(6), list("abcdef"), 300, 42)
    assert result == cluster_bootstrap_correlation(range(6), range(6), list("abcdef"), 300, 42)
    assert result["n_groups"] == 6
    assert result["spearman"]["ci95"] == pytest.approx([1, 1])
    assert result["kendall"]["ci95"] == pytest.approx([1, 1])
    degenerate = cluster_bootstrap_correlation([1, 1, 2, 2], [1, 1, 2, 2], list("aabb"), 100, 42)
    assert 0 < degenerate["skipped"] < 100
    assert within_group_correlation([1, 2, 3, 4], [3, 2, 1, 4], list("aaab"))["size_weighted_rho"] == -1
    with pytest.raises(ValueError, match="group ID"):
        cluster_bootstrap_correlation([1, 2, 3], [1, 2, 3], ["a", None, "b"], 10, 0)


def test_grouped_permutation_never_mixes_groups(monkeypatch):
    seen = []

    class Spy:
        def permuted(self, values, axis):
            assert axis == 1
            seen.append(values[0].tolist())
            assert all(row.tolist() == seen[-1] for row in values)
            return values[:, ::-1]

    monkeypatch.setattr(np.random, "default_rng", lambda _: Spy())
    p = grouped_permutation_pvalue(range(6), range(6), list("aaabbb"), 99, 11)
    assert 0 < p <= 1
    assert seen == [[-2.5, -1.5, -0.5], [0.5, 1.5, 2.5]]


def test_proportional_metric_detection_leaves_unrelated_scores_alone():
    assert proportional_metrics({
        "flee_mean": [-1, 0, 2, 3],
        "flee_sum": [-10, 0, 20, 30],
        "unrelated": [4, 5, 6, 7],
        "offset": [0, 1, 3, 4],
    }) == {"flee_mean": ["flee_sum"], "unrelated": [], "offset": []}


def test_safety_labels_count_observations_and_keep_undefined_values():
    rows = [{"progress": 0.4, "collision": 0, "success": 0},
            {"progress": 0.8, "collision": 1, "success": 0},
            {"progress": 0.6, "collision": 0, "success": 1}]
    labels = episode_labels(rows)
    assert labels["safe_progress"] == {"value": pytest.approx(1 / 3), "n_episodes": 3}
    assert labels["progress_noncollided"] == {"value": 0.5, "n_episodes": 2}
    assert episode_labels([rows[1]])["progress_noncollided"] == {"value": None, "n_episodes": 0}
    incomplete = episode_labels([{"progress": 0.4, "success": 0}, {"collision": 0}])
    assert incomplete["safe_progress"] == {"value": None, "n_episodes": 0}
