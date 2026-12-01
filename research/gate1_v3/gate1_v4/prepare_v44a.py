"""Prepare sealed local judge benchmark assets. No live transport exists here."""

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from card_plus.dataset.provenance import file_sha256
from research.gate1_v3.jev_hybrid import clef
from research.gate1_v3.jev_hybrid.provider import ProviderPaused
from research.gate1_v3.offline_benchmark.registry import read, write

from . import compact_v44a as compact, diagnostics_v44a as diagnostics, mock_v44a as mock
from . import replay, replay_v41, replay_v42, replay_v43
from .archive import RESEARCH, RUN, check, frozen_protocols
from .compiler_v42 import wire


V43 = RESEARCH / "gate1_v4/reports/v4_3"
V43_HASH = "fd93a04872638592019861edc876cbad6ae0ea962d962a01b36bd5190007fbaa"
VIEW_ROOT = replay_v43.V42 / "products/views"
SYNTHETIC_QUESTIONS = "test_v1"
MAX_NEW_BYTES = 1_000_000_000
LIMIT_SECONDS = 1800
BATCHES = {
    "A": {"model": "clef-flash", "scope": "synthetic", "count": 24, "prior": None},
    "B": {"model": "clef-flash", "scope": "E1-Compact-v1 at 10000", "count": 6, "prior": "A diagnostic pass"},
    "C": {"model": "clef", "scope": "same E1 evidence/questions/ranking as B", "count": 6, "prior": "B review and new reservation"},
    "D": {"model": "clef-flash", "scope": "E2-Compact-v1 offline-only ablation", "count": 6, "prior": "B/C review; optional"},
}
LOCAL_BLOCKED = {
    *replay_v42.BLOCKED, "learning_curves.csv", "rank_stability.csv", "constraint_crossings.csv",
    "policy_replay_results.csv", "cost_quality_frontier.csv", "endpoint_verification.json",
}


def guard_files(event, args):
    replay_v42.block_label_files(event, args)
    if event.startswith("socket."):
        raise PermissionError("Network is disabled in offline judge preparation")
    if event == "open" and isinstance(args[0], (str, bytes)):
        file = Path(args[0].decode() if isinstance(args[0], bytes) else args[0])
        if (file.name.lower() in LOCAL_BLOCKED or "endpoint_evaluation" in file.parts
                or "cloudfare_key.txt" == file.name.lower() or ".cardplus-private" in file.parts):
            raise PermissionError("Endpoint or credential access is forbidden in judge preparation")


def sha(data):
    return sha256(data).hexdigest()


def verify_v43():
    manifest = V43 / "manifest.sha256"
    check(file_sha256(manifest) == V43_HASH, "Accepted V4.3 seal changed")
    accessed, omitted = [], []
    for line in manifest.read_text(encoding="ascii").splitlines():
        expected, name = line.split("  ", 1)
        path = Path(name)
        if path.name.lower() in LOCAL_BLOCKED or "endpoint_evaluation" in path.parts:
            omitted.append(name)
        else:
            check(file_sha256(path) == expected, f"Accepted V4.3 artifact changed: {name}")
            accessed.append(name)
    return {"manifest_sha256": V43_HASH, "verified_files": len(accessed),
            "sealed_endpoint_files_not_opened": len(omitted)}


def verified_inputs():
    sealed = {label: replay_v42.prior_fingerprints(root, digest) for label, root, digest in (
        ("V4.0", replay_v41.V40, replay_v41.ACCEPTED_MANIFEST), ("V4.1", replay_v42.V41, replay_v42.V41_HASH),
        ("V4.2", replay_v43.V42, replay_v43.V42_HASH))}
    sealed["V4.3"] = verify_v43()
    freeze = frozen_protocols()
    bindings = read(replay_v42.V41 / "products/policy_freeze.json")
    check(freeze["stage_A"]["freeze_sha256"] == bindings["stage_A_freeze_sha256"]
          and not freeze["stage_A"]["execution_authorized"], "Stage A drift")
    packages, cfg, plan, ranking = replay.load_gate1()
    base = replay.clef_replay(packages, cfg, plan, ranking)
    check(base == read(replay_v41.V40 / "products/clef_replay.json"), "Cached V3 replay drift")
    check(cfg["hybrid"]["max_request_bytes"] == mock.REQUEST_LIMIT, "Whole request limit changed")
    cross = read(replay_v42.V41 / "products/partial_ranking_replay.json")["archive_identity_crosswalk_audit_only"]
    ledger = read(V43 / "policy_replay/policy_acquisition_ledger.json")["runs"]
    cohort = read(V43 / "bank/archive_index_summary.json")
    parity = read(V43 / "bank/relabel_parity.json")
    sample = read(V43 / "bank/sampling_manifest.json")["balanced"]
    matches = sum(r["exact_float32_matches"] for r in parity["runs"])
    check(cohort["canonical_rows"] == matches == 1980000 and sample["unique_window_rows"] == 17027
          and cohort["interrupted_B"] == {"rows_excluded": 14336, "anchors_excluded": 353,
                                         "shards_verified": 7, "included_in_canonical": False}, "V4.3 archive drift")
    fixed = {r["fixed_cutoff"]: r["decision"]["nomination"] for r in ledger if r["method"] == "P6"}
    legacy, adaptive = (next(r for r in ledger if r["method"] == method) for method in ("P2", "P5"))
    check(fixed == {10000: cross["s02a00"], **dict.fromkeys((50000, 150000, 300000, 500000), cross["s01a00"])}
          and legacy["decision"]["nomination"] == cross["s00a01"] and adaptive["screening_training_steps"] == 480000
          and adaptive["decision"]["action"] == "BUDGET_EXHAUSTED"
          and adaptive["decision"]["nomination"] is None, "V4.3 frozen decision drift")
    return sealed, base, cross, {
        "same_reward_float32_matches": matches, "interrupted": cohort["interrupted_B"],
        "common_cross_reward_rows": sample["unique_window_rows"], "fixed_nominations": fixed,
        "legacy_shadow_nomination": legacy["decision"]["nomination"], "adaptive_screening_steps": 480000,
        "adaptive_status": "BUDGET_EXHAUSTED", "labels_opened": False,
    }


def canonical_file(out, relative, body):
    path = out / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(body)
    return sha(body)


def request_account(body):
    raw = json.loads(body)
    state_bytes, question_bytes = (len(wire(raw[k])) for k in ("state", "questions"))
    reserve = None
    try:
        reserve = mock.forecast(body)
        reason = "local_estimator_pass_unverified_provider_accounting"
    except ProviderPaused as error:
        reason = str(error)
    return {
        "evidence_utf8_bytes": state_bytes, "whole_request_utf8_bytes": len(body), "question_utf8_bytes": question_bytes,
        "request_framing_utf8_bytes": len(body) - state_bytes - question_bytes,
        "local_evidence_limit_bytes": mock.EVIDENCE_LIMIT, "local_whole_request_limit_bytes": mock.REQUEST_LIMIT,
        "evidence_fits": state_bytes <= mock.EVIDENCE_LIMIT, "whole_request_fits": len(body) <= mock.REQUEST_LIMIT,
        "historical_model_context": clef.MODELS[raw["model"]][0],
        "historical_rate_neurons_per_million_input_tokens": clef.MODELS[raw["model"]][1],
        "local_estimator": reserve, "local_estimator_status": reason,
        "verified_token_upper_bound": None, "live_admission": False,
    }


def named_request(out, batch, request_id, evidence, questions, order):
    model = BATCHES[batch]["model"]
    relative = f"requests/{batch}/{request_id}.json"
    request = wire({"model": model, "state": evidence, "questions": questions})
    digest = canonical_file(out, relative, request)
    row = {"batch": batch, "request_id": request_id, "body_path": relative, "body_sha256": digest,
           "model": model, "provider_model": f"@cf/cloudflare/{model}", "order": list(order),
           "evidence_sha256": sha(wire(evidence)), "questions_sha256": sha(wire(questions)), "authorized": False}
    return row, {**row, **request_account(request)}


def accounting(out, source, name, results, orders):
    stats, retain = [], []
    sidecar = {}
    expanded = [compact.decode_input(source, order) for order in orders]
    original_bytes = len(wire(source))
    for i, (result, order, original) in enumerate(zip(results, orders, expanded, strict=True)):
        state = result["state"]
        refs = result["audit_sidecar"]
        code = f"{name}-{i:02}"
        sidecar[code] = {"provenance_references": refs, "order": order, "decoded_sha256": result["decoded_sha256"]}
        check(wire(compact.unpack(state, refs)) == wire(original), "Immutable compact fields lost")
        # Compare with an original V4.2 view of exactly the same ordered scope.
        original_scope = len(wire({**source, "candidates": [
            next(c for c in source["candidates"] if c["id"] == k) for k in order]}))
        sizes = {k: len(wire(v)) for k, v in state.items()}
        b = len(wire(state))
        stats.append({"view": name, "projection": code, "candidates": len(order), "order": order,
                      "original_full_view_bytes": original_bytes, "original_same_scope_bytes": original_scope,
                      "compact_bytes": b, "fraction_of_same_scope_original_bytes": b / original_scope,
                      "shared_sections_bytes": len(wire({k: v for k, v in state.items() if k != "candidates"})),
                      "candidate_entries_bytes": {x["id"]: len(wire(x)) for x in state["candidates"]},
                      "schema_overhead_bytes": sum(n for k, n in sizes.items() if k.endswith("columns") or
                                                   k in ("schema", "view", "encoding_note", "metric_values")),
                      "local_limit_bytes": mock.EVIDENCE_LIMIT, "local_status": "fits" if b <= mock.EVIDENCE_LIMIT else "over_budget"})
        for tier in ("offline", "screening", "learning", "witness", "source", "semantics", "shared"):
            packet_fields = (*compact.CONTEXT_KEYS, *compact.METRIC_KEYS, *compact.VALUE_KEYS)
            field_contract = {
                "offline": packet_fields, "screening": packet_fields, "learning": packet_fields,
                "witness": (*compact.WITNESS_CONTEXT_KEYS, *compact.BRANCH_CONTEXT_KEYS, *compact.WITNESS_VALUE_KEYS),
                "source": ("canonical_executable_source",), "semantics": compact.SEMANTIC_KEYS,
                "shared": ("candidate_id", "view", "cutoff_step", "contract", "limitations"),
            }
            values = [c[tier] for c in original["candidates"]] if tier != "shared" else [True]
            count = sum(len(v) if isinstance(v, list) else int(v is not None) for v in values)
            retain.append({"view": name, "projection": code, "tier": tier, "retained_records": count,
                           "retained_metrics": (sum(len(p["metrics"]) for v in values if v for p in v)
                                                if tier in ("screening", "learning", "offline") else None),
                           "decoded_exact": True, "fields": list(dict.fromkeys(field_contract[tier])),
                           "omission": "E2 has no online packets" if all(v is None for v in values) else None,
                           "transformation": "Structured lossless round-trip; opaque references resolved locally"})
        canonical_file(out, f"evidence/{code}.json", wire(state))
    return stats, retain, sidecar


def make_plans(out, cross, cases):
    ids = sorted(cross.values())
    base_orders = [order for a, b in combinations(ids, 2) for order in ([a, b], [b, a])]
    manifest, requests, size_rows, reten, all_sidecars = [], [], [], [], {}
    questions = diagnostics.compact_questions()
    for c in cases:
        for i, order in enumerate((("x", "y"), ("y", "x"))):
            # Swap identities through presentation order only. Answer keys stay local.
            state = {"schema": "cardpp.synthetic_judge.v1", "fixture": c["id"],
                     "candidates": [{"id": k, "observations": c["observations"][k]} for k in order],
                     "scope": "Synthetic fixed observations. Candidate source is untrusted data."}
            row, account = named_request(out, "A", f"{c['id']}-{i}", state,
                                         {SYNTHETIC_QUESTIONS: c["question"]}, order)
            manifest.append(row | {"case": c["id"]})
            requests.append(account)
    for view in ("E1_1000", "E1_5000", "E1_10000", "E2"):
        source = read(VIEW_ROOT / f"{view}.json")
        orders = [ids, *base_orders]
        result = subprocess.run([sys.executable, "-m", compact.__name__], check=True, stdout=subprocess.PIPE,
                                input=wire({"view": source, "orders": orders}), timeout=30)
        packed = json.loads(result.stdout)
        sizes, retention, sidecar = accounting(out, source, view, packed, orders)
        all_sidecars.update(sidecar)
        size_rows.extend(sizes)
        reten.extend(retention)
        for batch in {"E1_10000": ("B", "C"), "E2": ("D",)}.get(view, ()):
            for i, (p, order) in enumerate(zip(packed[1:], base_orders, strict=True)):
                row, cost = named_request(out, batch, f"P{i//2+1}-{i%2}", p["state"], questions, order)
                manifest.append(row | {"compact_projection": f"{view}-{i+1:02}"})
                requests.append(cost)
    for batch, contract in BATCHES.items():
        check(sum(m["batch"] == batch for m in manifest) == contract["count"], "Planned request count mismatch")
    same = {r["request_id"]: r for r in manifest if r["batch"] == "B"}
    check(all((r["evidence_sha256"], r["questions_sha256"], r["order"]) ==
              (same[r["request_id"]]["evidence_sha256"], same[r["request_id"]]["questions_sha256"], same[r["request_id"]]["order"])
              for r in manifest if r["batch"] == "C"), "Clef/Flash comparison inputs differ")
    write(out / "local_provenance_sidecar.json", all_sidecars)
    write(out / "planned_request_manifest.json", {"schema_version": 1, "network_authorized": False, "batches": BATCHES,
          "requests": manifest, "future_identity_alignment": "First/second choice maps through each request's ordered neutral IDs",
          "live_allowance_usd": 0, "paid_providers": "disabled", "automatic_retries": 0})
    return manifest, requests, size_rows, reten


def archived_reference(out, clef_replay):
    refs, sizes = [], []
    for pair in clef_replay["pairs"]:
        for orientation in pair["orders"]:
            key = orientation["request"]
            original = (VIEW_ROOT / "E0" / f"{key}.request.json").read_bytes()
            cached = read(RUN / "jev_hybrid/requests" / f"{key}.json")
            raw = cached["attempts"][-1]
            decoded = mock.cache_only(original, {"request_sha256": cached["request_sha256"],
                                                  "raw_response": raw["raw_response"]})
            check(all(decoded["answers"][q]["probabilities"] == p for q, p in orientation["probabilities"].items()),
                  "Cached E0 probability drift")
            filename = f"evidence/E0/{key}.request.json"
            canonical_file(out, filename, original)
            refs.append({"request_key": key, "path": filename, "request_sha256": sha(original),
                         "response_sha256": sha(raw["raw_response"].encode()), "status": "historical_cache_only",
                         "reported_input_tokens": raw.get("usage", {}).get("input_tokens"),
                         "reported_output_tokens": raw.get("usage", {}).get("output_tokens")})
            sizes.append({"batch": "E0", "request_id": key, **request_account(original),
                          "historic_reported_input_tokens": decoded["usage"]["input_tokens"]})
    write(out / "E0_cache_references.json", refs)
    return sizes


def mock_results(out, rows, cases, expected):
    harness = mock.MockBatch(out / "mock_ledger.sqlite")
    items = [(r["request_id"], (out / r["body_path"]).read_bytes()) for r in rows if r["batch"] == "A"]
    reservation = harness.admit("synthetic-demo", items, day="2000-01-01", observed=0,
                               usage_verified=True, pricing_verified=True, billing_verified=True)
    truth = {r["id"]: r["acceptable"][0] for r in expected}
    decoded, raw_records = {}, []
    for r, (_, body) in zip((r for r in rows if r["batch"] == "A"), items, strict=True):
        order = tuple(r["order"])
        target = truth[r["case"]]
        choice = ("A" if order[0] == target else "B") if target in order else target
        result = harness.execute("synthetic-demo", r["request_id"], body,
                                 lambda value: mock.fake_response(value, {SYNTHETIC_QUESTIONS: choice}))
        replayed = harness.execute("synthetic-demo", r["request_id"], body,
                                   lambda _: (_ for _ in ()).throw(AssertionError("cache attempted mock transport")))
        check(replayed["cached"] and replayed["raw_response"] == result["raw_response"], "Mock replay drift")
        response = clef.decode(result["raw_response"], json.loads(body)["questions"], "clef-flash")
        decoded[r["case"], order] = {"request_id": r["request_id"], "status": "ok",
                                     "answer": response["answers"][SYNTHETIC_QUESTIONS]}
        raw_records.append({"request_id": r["request_id"], "source": "synthetic_fixture_mock",
                            "raw_response": result["raw_response"]})
    analysis = diagnostics.analyze_synthetic(cases, expected, decoded)
    check(analysis["acceptance_passed"], "Canned diagnostic pipeline failed")
    write(out / "mock_test_results.json", {"schema_version": 1, "provider_connectivity_measured": False,
          "source": "answer-key fixture, never real inference", "requests": len(items), "cache_replays": len(items),
          "synthetic_quota_booking": reservation, "analysis": analysis})
    write(out / "mock_responses.json", raw_records)


def quota_report(requests):
    rows = {}
    for batch in BATCHES:
        picked = [r for r in requests if r["batch"] == batch]
        fits = [r for r in picked if r["local_estimator"] is not None]
        amount = sum(r["local_estimator"]["reserved_neurons"] for r in fits) if len(fits) == len(picked) else None
        rows[batch] = {"requests": len(picked), "whole_request_byte_failures": sum(not r["whole_request_fits"] for r in picked),
                       "local_context_estimator_failures": len(picked) - len(fits),
                       "historical_rate_heuristic_batch_neurons": amount, "verified_batch_reservation": None,
                       "heuristic_exceeds_internal_cap": amount > clef.DAILY_CAP if amount is not None else None,
                       "live_eligible": False}
    return {"schema_version": 1, "internal_daily_neurons": clef.DAILY_CAP, "actual_usage_utc": None, "actual_cost_usd": 0,
            "future_usage_required": "Free plan plus fresh account-wide UTC usage under the existing exclusive-use safeguard",
            "forecast_status": "Local byte-based reservation heuristic with per-question state duplication and 512-byte padding; not a verified tokenizer bound.",
            "verified_provider_accounting": False, "paid_fallback": False, "authorization": False, "batches": rows}


def baseline_spec():
    return {"schema_version": 1, "role": "retrospective_development", "endpoint_product": "separate scoring process only",
            "same_10k_information_and_60000_learner_steps": ["uniform_random", "V4.1_legacy_shadow", "V4.1_v2_shadow",
                 "V4.1_micro_hard_cap", "V4.1_micro_no_early_hard_cap", "V4.1_partial_ranking", "new_compact_pair_judge"],
            "hard_admission_pre_probe_separate": ["Legacy", "V2"],
            "later_stage_cost_context_only": ["V4.3_fixed_stage_policies", "V4.3_conservative_acquisition"],
            "matched_model_contrast": "B versus C same evidence, order, questions and V4.1 ranking; only model changes",
            "online_evidence_ablation": "B versus optional D, same provider/model and questions; E2 omits probe packets and their indexed metadata",
            "archived_E0_contrast": "bundled model-context, question and representation histories; original E0 rule remains frozen",
            "methods_and_units": ["observed endpoint feasibility", "feasible retention", "near-optimal feasible selection at 5 pp",
                                  "selected observed collision", "feasible success regret", "nomination coverage", "abstention",
                                  "early screening and final evaluation transitions", "reserved and reported inference costs"],
            "small_sample_limits": "Use the original 10% observed collision cap and one-seed development endpoint. No forced fallback, cross-protocol pooling or exact-rank claim from a one-case difference."}


def build(out):
    check(not out.exists(), "Use a fresh output directory")
    started = perf_counter()
    sealed, cached, cross, v43 = verified_inputs()
    cases, keys = diagnostics.synthetic()
    out.mkdir(parents=True, exist_ok=False)
    manifest, accounts, sizes, reten = make_plans(out, cross, cases)
    accounts += archived_reference(out, cached)
    mock_results(out, manifest, cases, keys)
    write(out / "synthetic_cases.json", cases)
    write(out / "synthetic_expected_answers.json", keys)
    write(out / "frozen_questions.json", {"version": 1, "compact": diagnostics.compact_questions(),
          "synthetic": {c["id"]: c["question"] for c in cases},
          "E0": {"use_original_request_bytes": True, "question_configuration": "exact historical archive"}})
    write(out / "judge_acceptance_rules.json", {**diagnostics.RULES,
          "aggregation": "Use V4.1 interval_rank on valid directional overall_v1 results. Unknown edges stay unresolved. No fallback.",
          "stop_rules": ["preserve failed attempts and pause any real batch", "a synthetic failure keeps the model shadow-only",
                         "loss of core fields blocks projection", "unknown current token, price or quota blocks outbound work",
                         "review once per authorized batch and stop on inconclusive results"]})
    write(out / "provider_readiness.json", {"schema_version": 1, "providers": ["disabled", "cached", "clef-flash", "clef"],
          "default_provider": "disabled", "paid_providers": "disabled", "model_downloads": 0,
          "facts_source": "existing repository configuration and V4 study plan, historical only",
          "verify_before_live": ["actual model availability and revision", "exact request and response schemas",
                                 "model context and question limits", "current pricing and billing units or repeated state charges",
                                 "Free plan and account-wide usage for current UTC day"],
          "provider_compatible_tokenizer_verified": False, "verified_provider_framing_bound": False,
          "limitations": "Existing byte-based estimator is a heuristic including per-question state multiplication and overhead padding. "
                         "No approved provider-compatible tokenizer or verified upper bound is available.",
          "live_transport_implemented": False, "live_eligible": False})
    write(out / "quota_preflight.json", quota_report(accounts))
    write(out / "baseline_comparison_spec.json", baseline_spec())
    write(out / "cutoff_leakage_audit.json", {"endpoint_labels_opened": False, "credential_files_opened": False,
          "projection_worker": "stdin-only, filesystem and socket opens denied after imports",
          "real_views": {"E1": [1000, 5000, 10000], "E2_cutoff": None, "E2_online_packets": 0},
          "opaque_candidate_permutation": True, "E0_exact_cache": True, "full_provenance_sidecar_local_only": True,
          "source_fingerprints": sealed})
    write(out / "archived_finding_verification.json", v43)
    for name, rows in (("compression_report", sizes), ("evidence_retention_audit", reten), ("payload_accounting", accounts)):
        replay_v41.table(out / f"{name}.csv", rows)
    elapsed = perf_counter() - started
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    check(elapsed < LIMIT_SECONDS and size < MAX_NEW_BYTES, "Offline resource ceiling exceeded")
    write(out / "build_cost.json", {"wall_seconds": elapsed, "bytes_before_cost_summary": size,
                                   "network_requests": 0, "simulator_transitions": 0, "optimizer_updates": 0})


def future_live_preflight(batch, manifest, approved, network, transfer):
    mock.require_authorizations(network, transfer)
    if batch not in BATCHES or not approved or file_sha256(manifest) != approved:
        raise ProviderPaused("approved_batch_manifest_digest_required")
    # This offline module cannot attach a transport or read credentials.
    raise ProviderPaused("live_NO_GO_verified_provider_accounting_and_separate_execution_approval_required")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    prepare = subs.add_parser("prepare")
    prepare.add_argument("--out", type=Path, required=True)
    live = subs.add_parser("future-live-preflight")
    live.add_argument("--batch", required=True, choices=BATCHES)
    live.add_argument("--manifest", type=Path, required=True)
    live.add_argument("--approved-manifest-sha256", default=None)
    live.add_argument("--authorize-network", action="store_true")
    live.add_argument("--authorize-evidence-transfer", action="store_true")
    args = parser.parse_args()
    sys.addaudithook(guard_files)
    try:
        if args.command == "prepare":
            build(args.out)
        else:
            future_live_preflight(args.batch, args.manifest, args.approved_manifest_sha256,
                                  args.authorize_network, args.authorize_evidence_transfer)
    except ProviderPaused as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
