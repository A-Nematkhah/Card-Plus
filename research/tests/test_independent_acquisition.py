from copy import deepcopy

import pytest

from research.gate1_v3.independent_step9_2 import intake


def inventory(brief, origin, programs):
    return {
        "schema_version": 1, "family_id": brief, "brief_id": brief, "lineage": "synthetic test lineage",
        "provenance_declaration": {"author_or_process_id": origin, "provenance": "fixture", "declaration_signer": origin,
                                   "access_to_previous_experimental_information": "none", "shared_or_derived_sources": [],
                                   "sealed_before_matching": True},
        "candidates": [
            {"candidate_id": str(i), "parent_candidate_id": "0" if i else None, "variant_description": "fixture",
             "source": source, "created_at": "2026-01-01T00:00:00Z", "author_or_process_id": origin,
             "generation_instructions": "synthetic fixture", "access_to_previous_experimental_information": "none"}
            for i, source in enumerate(programs)
        ],
    }


def test_seal_preserves_unparseable_candidate_and_detects_tampering():
    policy, _, _ = intake.fixed_inputs()
    env = intake.seal(inventory("A", "x", ["invalid ???", "def compute_dense_reward(action, obs):\n    return 0.123456\n"]), policy)
    assert env["inventory"]["candidates"][0]["canonical_ast_sha256"] is None
    assert intake.validate_seal(env, policy)["candidates"][0]["source"] == "invalid ???"
    altered = deepcopy(env)
    altered["inventory"]["candidates"][0]["source"] = "more invalid?"
    with pytest.raises(ValueError, match="fingerprint"):
        intake.validate_seal(altered, policy)
    with pytest.raises(ValueError, match="outside frozen limit"):
        intake.seal(inventory("A", "x", [""] * 5), policy)


def test_alias_fails_family_and_matching_never_loads_offline_panels(monkeypatch):
    policy, rules, digest = intake.fixed_inputs()
    old = "def compute_dense_reward(action, obs):\n    return 0.123455\n"
    monkeypatch.setattr(intake, "historical_hashes", lambda: ({intake.reward_code_hash(old)}, set()))
    monkeypatch.setattr(intake, "offline_panels", lambda: pytest.fail("Blocked family loaded offline panels"))
    common = "def compute_dense_reward(action, obs):\n    return "
    seals = [intake.seal(inventory("A", "x", [old, common + "0.6"]), policy),
             intake.seal(inventory("B", "y", [common + "0.7", common + "0.8"]), policy)]
    review = {"schema_version": 1, "reviews": [
        {"inventory_sha256": v["inventory_sha256"], "lineage_id": str(i), "reviewer": "z",
         "evidence_reference": "fixture", "approved_untouched_lineage": True} for i, v in enumerate(seals)
    ]}
    report = intake.match(seals, review, policy, rules, digest)
    assert report["decision"] == "no_go" and not report["execution_authorized"]
    assert all("exact historical" in row["reasons"][0] for row in report["families"][0]["candidates"])


def test_pair_checks_fixed_scale_alignment_and_support_tolerances():
    _, rules, _ = intake.fixed_inputs()
    profile = {"abs_p95": 1.0, "signed_median": 0.1, "terminal_abs_median": 0,
               "success_collision_auc": 0.9, "success_timeout_auc": 0.9,
               "effective_support": 0.25, "leave_one_out": {"s1": 0.25, "s2": 0.20}}
    base = {"trajectories": {"x": profile}, "alignment": {
        k: {"agreement": 0.6, "directional_pairs": 60, "scenarios": 7} for k in ("safety", "progress")}}
    high = deepcopy(base)
    high["trajectories"]["x"].update(effective_support=0.45, leave_one_out={"s1": 0.45, "s2": 0.30})
    high["trajectories"]["x"]["leave_one_out"]["s2"] = 0.31
    assert intake.compare(base, high, rules)[0]
    high["trajectories"]["x"]["abs_p95"] = 1.15
    ok, details = intake.compare(base, high, rules)
    assert not ok and not details["x"]["scale_p95"]


def test_sealed_file_cannot_be_overwritten(tmp_path):
    path = tmp_path / "sealed.json"
    intake.publish_new(path, {"test": 1})
    with pytest.raises(FileExistsError):
        intake.publish_new(path, {"test": 2})
    assert intake.read(path) == {"test": 1}
