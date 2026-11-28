"""Seal blind submissions and compare eligible pairs on frozen offline experience."""

import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
from itertools import combinations
import json
from math import isfinite
from pathlib import Path
from statistics import mean

import numpy as np

from card_plus.dataset.provenance import file_sha256
from card_plus.dataset.rescore import _mann_whitney_auc, load_reward_fn_from_code
from card_plus.dataset.scenario_isolation import canonical_digest
from card_plus.labels_registry import reward_code_hash
from research.gate1_v3.coverage_step7 import panel
from research.gate1_v3.coverage_step7.score import score_pairs, summary
from research.gate1_v3.learnability_step8 import evidence, signals
from research.gate1_v3.offline_benchmark.cps_scoring import transition_rewards
from research.gate1_v3.offline_benchmark.registry import DEFAULT_REGISTRY, ast_hash, read

HERE = Path(__file__).resolve().parent
REPO = evidence.REPO
RESEARCH = evidence.RESEARCH
STEP91 = RESEARCH / "prospective_step9_1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fixed_inputs():
    policy = HERE / "acquisition.v1.json"
    require(file_sha256(policy) == policy.with_suffix(".sha256").read_text(encoding="ascii").split()[0],
            "Acquisition policy fingerprint changed")
    prereg = STEP91 / "preregistration.v1.json"
    expected = read(STEP91 / "evidence.v1/freeze.v1.json")["bindings_sha256"][prereg.relative_to(REPO).as_posix()]
    require(file_sha256(prereg) == expected, "Frozen Step 9.1 matching rules changed")
    return read(policy), read(prereg)["candidate_selection"], expected


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def source_fingerprints(source):
    try:
        ast = ast_hash(source)
    except (SyntaxError, ValueError, RecursionError):
        ast = None
    return {"source_sha256": sha256(source.encode("utf-8")).hexdigest(), "canonical_ast_sha256": ast}


def normalized_inventory(doc, policy):
    require(doc.get("schema_version") == 1 and doc.get("brief_id") in ("A", "B")
            and all(nonempty(doc.get(k)) for k in ("family_id", "lineage")), "Invalid family metadata")
    declaration = doc.get("provenance_declaration", {})
    require(all(nonempty(declaration.get(k)) for k in ("author_or_process_id", "provenance", "declaration_signer"))
            and declaration.get("access_to_previous_experimental_information") in ("none", "yes", "unknown")
            and declaration.get("sealed_before_matching") is True
            and isinstance(declaration.get("shared_or_derived_sources"), list)
            and all(nonempty(v) for v in declaration["shared_or_derived_sources"]), "Incomplete provenance declaration")
    rows = doc.get("candidates", [])
    size = policy["inventory_size_per_family"]
    require(isinstance(rows, list) and size["minimum"] <= len(rows) <= size["maximum"], "Inventory size outside frozen limit")
    candidates = []
    for r in rows:
        require(all(nonempty(r.get(k)) for k in ("candidate_id", "variant_description", "author_or_process_id",
                                                 "generation_instructions", "created_at"))
                and isinstance(r.get("source"), str) and "parent_candidate_id" in r
                and (r["parent_candidate_id"] is None or nonempty(r["parent_candidate_id"]))
                and r.get("access_to_previous_experimental_information") in ("none", "yes", "unknown"),
                "Incomplete candidate provenance")
        stamp = datetime.fromisoformat(r["created_at"].replace("Z", "+00:00"))
        require(stamp.tzinfo is not None, "Candidate timestamp needs a timezone")
        hashes = source_fingerprints(r["source"])
        require(all(r.get(k, v) == v for k, v in hashes.items()), "Declared code fingerprint differs")
        candidates.append({**r, **hashes})
    parents = {r["candidate_id"]: r["parent_candidate_id"] for r in candidates}
    require(len(parents) == len(rows) and list(parents.values()).count(None) == 1, "Expected one root and unique candidate IDs")
    for key in parents:
        seen = set()
        while key is not None:
            require(key in parents and key not in seen, "Parent graph is incomplete or cyclic")
            seen.add(key)
            key = parents[key]
    return {**doc, "candidates": candidates}


def seal(doc, policy):
    inventory = normalized_inventory(doc, policy)
    return {"schema_version": 1, "inventory_sha256": canonical_digest(inventory), "inventory": inventory}


def validate_seal(value, policy):
    require(value == seal(value["inventory"], policy), "Sealed inventory or fingerprint changed")
    return value["inventory"]


def historical_hashes():
    records = read(DEFAULT_REGISTRY)["rewards"]
    sources = [row["source"] for row in records]
    for name in ("reward_zoo.json", "reward_zoo_labeled.json"):
        sources.extend(r["code"] for r in read(REPO / "results" / name)["rewards"])
    return {reward_code_hash(s) for s in sources}, {source_fingerprints(s)["canonical_ast_sha256"] for s in sources}


def publish_new(path, result):
    content = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(content)


def admission(envelopes, reviews, policy):
    docs = [validate_seal(x, policy) for x in envelopes]
    require(len(docs) == policy["families_required"] and {r["brief_id"] for r in docs} == {"A", "B"}
            and len({r["family_id"] for r in docs}) == 2, "Provide two distinct A and B submissions")
    by_seal = {r["inventory_sha256"]: r for r in reviews["reviews"]}
    require(reviews.get("schema_version") == 1 and len(by_seal) == len(reviews["reviews"]) == 2
            and set(by_seal) == {e["inventory_sha256"] for e in envelopes}, "Review must bind both complete seals")
    require(len({r["lineage_id"] for r in by_seal.values()}) == 2, "Lineage identifiers must be distinct")
    for row in by_seal.values():
        require(all(nonempty(row.get(k)) for k in ("lineage_id", "reviewer", "evidence_reference"))
                and isinstance(row.get("approved_untouched_lineage"), bool), "Incomplete human lineage review")
    pairs = sorted(zip(envelopes, docs, strict=True), key=lambda p: by_seal[p[0]["inventory_sha256"]]["lineage_id"])
    prior_source, prior_ast = historical_hashes()
    prior_families = {r["family"] for r in read(DEFAULT_REGISTRY)["rewards"]}
    sources_seen = Counter(reward_code_hash(r["source"]) for d in docs for r in d["candidates"])
    ast_seen = Counter(r["canonical_ast_sha256"] for d in docs for r in d["candidates"])
    declaration_ids = {d["provenance_declaration"]["author_or_process_id"] for d in docs}
    candidate_processes = [{r["author_or_process_id"] for r in d["candidates"]} for d in docs]
    output = []
    for envelope, doc in pairs:
        declaration = doc["provenance_declaration"]
        review = by_seal[envelope["inventory_sha256"]]
        family_reasons = []
        if len(declaration_ids) != 2 or candidate_processes[0] & candidate_processes[1]:
            family_reasons.append("Shared declared origin")
        if doc["family_id"] in prior_families or review["lineage_id"] in prior_families:
            family_reasons.append("Declared family or lineage is historical")
        if (review["approved_untouched_lineage"] is not True or review["reviewer"] in declaration_ids
                or review["reviewer"] in candidate_processes[0] | candidate_processes[1]
                or declaration["access_to_previous_experimental_information"] != "none"
                or any(r["access_to_previous_experimental_information"] != "none" for r in doc["candidates"])):
            family_reasons.append("Independent, blind lineage was not established")
        if any(reward_code_hash(r["source"]) in prior_source or
               r["canonical_ast_sha256"] is not None and r["canonical_ast_sha256"] in prior_ast for r in doc["candidates"]):
            family_reasons.append("Inventory includes an exact historical source or AST alias")
        entries = []
        for candidate in doc["candidates"]:
            reasons = list(family_reasons)
            ast = candidate["canonical_ast_sha256"]
            if sources_seen[reward_code_hash(candidate["source"])] > 1 or (ast is not None and ast_seen[ast] > 1):
                reasons.append("Duplicate source or AST in submitted inventories")
            try:
                load_reward_fn_from_code(candidate["source"])
            except (ValueError, SyntaxError, RecursionError) as exc:
                reasons.append(f"Unsupported executor source: {exc}")
            entries.append((candidate, reasons))
        output.append((envelope, doc, review, entries))
    return output


def offline_panels():
    spec, _ = evidence.frozen_spec()
    blocked = read(RESEARCH / "phase_0_6/scenario_manifest.json")["locked_final"]["effective_intervals"]
    trajectories = {name: evidence.trajectory_panel(name, blocked) for name in spec["datasets"]}
    root = RESEARCH / "coverage_step7"
    manifest, config, anchors, arrays = panel.audit_panel(root / "dataset.v1")
    label_path = root / "analysis.v1/labels.realized.v1.json"
    pairs = panel.pair_labels(manifest, config, anchors, arrays)
    require(pairs == read(label_path)["pairs"], "Step 7 frozen labels differ")
    return spec, trajectories, (arrays, config, [p for p in pairs if p["window"] == 20])


def complete_rewards(source, arrays):
    values = transition_rewards(source, arrays)
    if values["compile_error"] or any(r["errors"] for r in values["branches"].values()):
        raise ValueError("Restricted executor produced an invalid or nonfinite reward")
    return values


def measure(source, inputs):
    spec, datasets, (branches, config, pairs) = inputs
    profiles = {}
    for name, (arrays, groups, _) in datasets.items():
        raw = complete_rewards(source, arrays)
        values = {k: np.asarray(v["values"]) for k, v in raw["branches"].items()}
        signals_report = signals.reward_statistics(raw, arrays, groups, spec)
        scene_support = {k: x["effective_support"] for k, x in signals_report["by_scenario"].items()}
        outcomes = {"success": [], "sim_collision": [], "timeout": []}
        for k, a in arrays.items():
            for field, rows in outcomes.items():
                if a[field][-1]:
                    rows.append(values[k].sum())
        p = signals_report["pooled"]["reward_distribution"]["quantiles"]
        terminal = [abs(values[k][-1]) for k, a in arrays.items() if a["terminated"][-1]]
        profiles[name] = {
            "abs_p95": float(np.quantile(np.abs(np.concatenate(list(values.values()))), 0.95)),
            "signed_median": p["0.5"],
            "terminal_abs_median": float(np.median(terminal)) if terminal else None,
            "success_collision_auc": _mann_whitney_auc(np.asarray(outcomes["success"]), np.asarray(outcomes["sim_collision"])),
            "success_timeout_auc": _mann_whitney_auc(np.asarray(outcomes["success"]), np.asarray(outcomes["timeout"])),
            "effective_support": signals_report["scenario_macro"]["effective_support"],
            "leave_one_out": {s: mean(v for k, v in scene_support.items() if k != s) for s in scene_support},
        }
    raw = complete_rewards(source, branches)
    axes = {}
    for axis in ("safety", "progress"):
        report = summary(score_pairs(raw, pairs, config, axis), axis)["agreement"]
        axes[axis] = {"agreement": report["value"], "directional_pairs": report["pairs"],
                      "scenarios": len(report["scenarios"])}
    return {"trajectories": profiles, "alignment": axes}


def within_ratio(high, low, limits):
    return low > 0 and limits[0] <= high / low <= limits[1]


def compare(a, b, rules):
    # Require the same orientation on both full panels.
    first = next(iter(a["trajectories"]))
    high, low = (a, b) if a["trajectories"][first]["effective_support"] >= b["trajectories"][first]["effective_support"] else (b, a)
    results = {}
    scale = rules["scale_each_full_panel"]
    alignment = rules["alignment_each_full_panel"]
    support = rules["effective_support"]
    for name, h in high["trajectories"].items():
        l = low["trajectories"][name]
        ht, lt = h["terminal_abs_median"], l["terminal_abs_median"]
        results[name] = {
            "scale_p95": within_ratio(h["abs_p95"], l["abs_p95"], scale["absolute_reward_p95_ratio_inclusive"]),
            "scale_median": abs(h["signed_median"] - l["signed_median"]) <=
            scale["signed_median_difference_max_fraction_of_larger_absolute_p95"] * max(h["abs_p95"], l["abs_p95"]),
            "terminal_scale": ht == lt == 0 or (ht is not None and lt is not None
                              and within_ratio(ht, lt, scale["terminal_absolute_median_ratio_inclusive"])),
            "success_collision_alignment": abs(h["success_collision_auc"] - l["success_collision_auc"]) <=
            alignment["success_vs_collision_auc_max_delta"],
            "success_timeout_alignment": abs(h["success_timeout_auc"] - l["success_timeout_auc"]) <=
            alignment["success_vs_timeout_auc_max_delta"],
            "effective_support": h["effective_support"] - l["effective_support"] >= support["min_high_minus_low_on_each_full_panel"],
            "leave_one_out": all(v - l["leave_one_out"][s] >= support["min_every_leave_one_scenario_out"]
                                 for s, v in h["leave_one_out"].items()),
        }
    step7 = rules["alignment_step7_20_common_prefix"]
    results["step7"] = {}
    for axis in ("safety", "progress"):
        h, l = (candidate["alignment"][axis] for candidate in (high, low))
        results["step7"][axis] = (
            all(v["directional_pairs"] >= step7["minimum_directional_pairs_per_axis"]
                and v["scenarios"] >= step7["minimum_scenarios_per_axis"] and v["agreement"] is not None for v in (h, l))
            and abs(h["agreement"] - l["agreement"]) <= step7[f"{axis}_cps_max_delta"]
        )
    return all(ok for r in results.values() for ok in r.values()), results


def match(envelopes, reviews, policy, rules, rule_sha):
    families = admission(envelopes, reviews, policy)
    inputs = offline_panels() if all(sum(not reasons for _, reasons in entries) >= 2 for _, _, _, entries in families) else None
    output = []
    for env, doc, review, entries in families:
        checked = []
        for candidate, reasons in entries:
            metrics = None
            if inputs and not reasons:
                try:
                    metrics = measure(candidate["source"], inputs)
                    require(all(isfinite(p[k]) for p in metrics["trajectories"].values()
                                for k in ("success_collision_auc", "success_timeout_auc", "abs_p95", "effective_support")),
                            "Missing finite trajectory diagnostics")
                except (ArithmeticError, ValueError) as error:
                    reasons = [str(error)]
                    metrics = None
            checked.append({"candidate_id": candidate["candidate_id"], "source_sha256": candidate["source_sha256"],
                            "canonical_ast_sha256": candidate["canonical_ast_sha256"], "reasons": reasons, "metrics": metrics})
        eligible = sorted((r for r in checked if r["metrics"] is not None), key=lambda r: r["source_sha256"])
        pairs = []
        for a, b in combinations(eligible, 2):
            ok, detail = compare(a["metrics"], b["metrics"], rules)
            pairs.append({"hashes": [a["source_sha256"], b["source_sha256"]], "qualifies": ok, "checks": detail})
        output.append({"family_id": doc["family_id"], "lineage_id": review["lineage_id"], "seal": env["inventory_sha256"],
                       "candidates": checked, "pairs": pairs, "first_qualifying": next((p["hashes"] for p in pairs if p["qualifies"]), None)})
    ready = all(r["first_qualifying"] for r in output)
    return {"schema_version": 1, "decision": "go_for_stage_a_review" if ready else "no_go",
            "execution_authorized": False, "matching_rules_sha256": rule_sha, "families": output,
            "offline_panels_scored": inputs is not None,
            "blinded_order": sorted(h for r in output for h in r["first_qualifying"]) if ready else []}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ("seal", "verify"):
        sub = subs.add_parser(name)
        sub.add_argument("--inventory", type=Path, required=True)
        if name == "seal":
            sub.add_argument("--out", type=Path, required=True)
    sub = subs.add_parser("match")
    sub.add_argument("--inventories", nargs=2, type=Path, required=True)
    sub.add_argument("--reviews", type=Path, required=True)
    sub.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    policy, rules, rule_sha = fixed_inputs()
    if hasattr(args, "out") and args.out.exists():
        parser.error("Use a fresh output path")
    if args.command == "seal":
        result = seal(read(args.inventory), policy)
        publish_new(args.out, result)
        print(result["inventory_sha256"])
    elif args.command == "verify":
        doc = validate_seal(read(args.inventory), policy)
        print(f"Seal verified for {doc['family_id']}. File SHA-256 {file_sha256(args.inventory)}.")
    else:
        result = match([read(p) for p in args.inventories], read(args.reviews), policy, rules, rule_sha)
        publish_new(args.out, result)
        print(result["decision"])


if __name__ == "__main__":
    main()
