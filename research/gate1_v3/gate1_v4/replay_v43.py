"""V4.3 archive build, isolated acquisition, and separate endpoint scoring."""

import argparse
from collections import Counter
import csv
from fractions import Fraction
import gzip
import json
from pathlib import Path
from shutil import disk_usage
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile

from card_plus.dataset.provenance import file_sha256
from card_plus.dataset.scenario_isolation import canonical_digest
from research.gate1_v3.offline_benchmark.registry import read, write

from . import bank_v43 as bank, policy_v43 as policy, replay, replay_v41, replay_v42, scoring
from .archive import RESEARCH, RUN, check, frozen_protocols
from .compiler_v42 import wire


HERE = Path(__file__).resolve().parent
V42 = RESEARCH / "gate1_v4/reports/v4_2"
V42_HASH = "a0c406b8f481de3f19b3928ed2c16770a4cc00d273dfa014b1a33197ed05e58e"
CONFIG = HERE / "reports/v4_3/configuration.json"
SCORE_FOLDER = "endpoint_evaluation"


def accepted():
    frozen = [replay_v42.prior_fingerprints(root, sha) for root, sha in
              ((replay_v41.V40, replay_v41.ACCEPTED_MANIFEST), (replay_v42.V41, replay_v42.V41_HASH), (V42, V42_HASH))]
    entry = frozen_protocols()
    check(not entry["stage_A"]["execution_authorized"], "Stage A released")
    return {"accepted_phase_fingerprints": frozen, "historical_frozen_protocols": entry}


def verify_checkpoints(db, audit, run_map):
    gammas = set()
    for row in audit["checkpoints"]:
        path = Path(row["path"])
        check(file_sha256(path) == row["manifest_sha256"], "Checkpoint manifest changed")
        # Inspect ordinary JSON only. No SB3 model loading or pickle deserialization.
        with ZipFile(path.parent / "model.zip") as archive:
            config = json.loads(archive.read("data"))
        gammas.add(config["gamma"])
        run = run_map[row["candidate"], row["learner_seed"]]
        check(config["gamma"] == run["gamma"], "Checkpoint discount drift")
        db.execute("INSERT INTO checkpoints VALUES (?,?,?,?)", (run["run_id"], row["step"], path.as_posix(),
                                                                  row["manifest_sha256"]))
    check(len(audit["checkpoints"]) == 33 and len(gammas) == 1, "Checkpoint coverage or discount drift")


def archive_build(out, cfg):
    check(not out.exists(), "Use a fresh bank output directory")
    check(disk_usage(out.parent.resolve()).free > cfg["maximum_output_bytes"], "Insufficient preflight disk headroom")
    started = perf_counter()
    deadline = started + cfg["experimental_seconds"]
    verify = accepted()
    packages, legacy, plan, ranking = replay.load_gate1()
    check(replay.clef_replay(packages, legacy, plan, ranking) == read(
        replay_v41.V40 / "products/clef_replay.json"), "V3 archived decision drift")
    audit = read(replay_v41.V40 / "products/archive_audit.json")
    code = {k: v["payload"]["reward_code"] for k, v in packages.items()}
    out.mkdir(parents=True, exist_ok=False)
    db = bank.open_index(out / "archive_index.sqlite")
    run_map, runs = {}, []
    coverage, samples, strata = [], [], []
    for cid, pkg in packages.items():
        payload = pkg["payload"]
        provenance = payload["provenance"]
        root = replay.candidate_path(RUN, 0, provenance["slot"], provenance["attempt"])
        for seed in legacy["seeds"]:
            folder = root / f"seed_{seed}"
            report = read(folder / "report.json")
            model_path = report["history"][0]["checkpoint"].replace("\\", "/")
            with ZipFile(folder / model_path) as bundle:
                gamma = json.loads(bundle.read("data"))["gamma"]
            checked = audit["canonical_archives"][folder.as_posix()]
            row, picked, support = bank.scan_run(db, cid, folder, payload["reward_source_sha256"],
                                                  gamma, checked, cfg, deadline)
            runs.append((cid, checked["run_id"], seed, folder / "transitions", gamma))
            run_map[cid, seed] = {"run_id": checked["run_id"], "gamma": gamma}
            coverage.extend(row)
            samples.extend(picked)
            strata.extend(support)
    check(sum(r["transitions"] for r in coverage) == 1980000 and len(runs) == 6, "Unexpected canonical cohort")
    check(len({(r["run"], r["step"]) for r in samples}) == len(samples), "Duplicate balanced anchors")
    verify_checkpoints(db, audit, run_map)
    interrupted = audit["interrupted_B"]
    recovery = RUN / "recovery/B-seed-22000000-interrupted-after-10k"
    check(len(list((recovery / "anchors").glob("*.json.gz"))) == 353 and
          interrupted["report"]["confirmed_extra_rows"] == 14336, "Interrupted evidence changed")
    for shard in interrupted["seven_exact_shards"]:
        check(file_sha256(recovery / "transitions" / shard["file"]) == shard["sha256"], "Interrupted shard changed")
        binding = bank.reference(db, run_map["s01a00", 22000000]["run_id"], shard["start"])
        check(binding["sha256"] == shard["sha256"], "B recovery reproduction mismatch")
    for cid in packages:
        for k in range(1, 6):
            coverage.append({"candidate": cid, "seed": 24000000, "stage": k, "transitions": None,
                             "start_inclusive": bank.BOUNDS[k], "stop_exclusive": bank.BOUNDS[k + 1],
                             "missing": ["continuation_not_run_for_learner_seed"]})
    db.commit()
    source_rows = db.execute("SELECT COUNT(*), SUM(stop-start) FROM shards").fetchone()
    summary = {"canonical_rows": source_rows[1], "canonical_shards": source_rows[0],
               "checkpoint_manifests": len(audit["checkpoints"]),
               "episodes": db.execute("SELECT COUNT(*) FROM episodes").fetchone()[0],
               "explicit_event_rows": db.execute("SELECT COUNT(*) FROM events").fetchone()[0],
               "archive_index_sha256": file_sha256(out / "archive_index.sqlite"),
               "index_design": "run + zero-based step joins episode and shard intervals; missing event entries have all flags false",
               "interrupted_B": {"rows_excluded": 14336, "anchors_excluded": 353, "shards_verified": 7,
                                 "included_in_canonical": False},
               "initial_observation_identity_algorithm": "SHA-256 of little-endian flat float32 initial pre_obs bytes",
               "reward_precision": "restricted float64 arithmetic with learner float32 cast"}
    write(out / "archive_index_summary.json", summary)
    write(out / "stage_manifests.json", {
        "schema_version": 1, "role": cfg["role"], "stage_boundaries": list(bank.BOUNDS),
        "stage_semantics": "Zero-based [start,stop), completed training step is row+1",
        "archive_index_sha256": summary["archive_index_sha256"], "panels": coverage,
        "canonical_namespaces": {"historical_reference_behavior": "archive_index.sqlite",
            "retrospective_future_stage_analysis": "cross_reward_matrix.csv",
            "cutoff_safe_decision_evidence": "separate policy worker stdin",
            "endpoint_labels": "separate V4.0 sealed product, never read by bank or policy"},
        "source_runs": [{"candidate": cid, "seed": seed, "run_id": run, "archive": root.as_posix(), "gamma": gamma,
                         "manifest_sha256": file_sha256(root / "manifest.json")}
                        for cid, run, seed, root, gamma in runs]})
    replay_v41.table(out / "stage_coverage.csv", coverage)
    data, matrix, stats, windows, semantics = bank.relabel(out, db, runs, samples, code, cfg, deadline)
    db.close()
    write(out / "sampling_manifest.json", {"schema_version": 1, "natural": "all canonical recorder rows",
        "balanced": {"seed": cfg["sample_seed"], "rule": "lowest SHA-256 scenario keys, then lowest SHA-256 row per selected scenario",
                     "weight": "scenario_event_rows times stratum scenario count divided by selected scenario count; window rows have no independent weight",
                     "safety_note": "Diagnostic fixed-behavior data. Unweighted BALANCED frequencies are not natural incidences.",
                     "strata": strata, "samples": samples, "unique_window_rows": len(data),
                     "anchors_by_policy_source": dict(Counter(data[x["run"],x["step"]]["behavior"] for x in samples)),
                     "maximum_anchors_for_one_scenario_identity": max(Counter(s["scenario"] for s in samples).values())}})
    for name, rows in (("cross_reward_matrix", matrix), ("stage_reward_statistics", stats),
                       ("semantic_stage_analysis", semantics), ("discounted_windows", windows),
                       ("trajectory_preferences", bank.window_preferences(windows, cfg["sample_seed"]))):
        replay_v41.table(out / f"{name}.csv", rows)
    write(out / "semantic_provenance.json", {"B_world_frame_discrepancy": "Preserved unchanged; direction comparison measures the term on fixed recorded inputs.",
                                             "V4.2_timing_witness_sha256": file_sha256(V42 / "products/timing_witness.json"),
                                             "causal_learning_effect_established": False})
    (out / "relabelled_windows.jsonl.gz").write_bytes(gzip.compress(b"\n".join(wire(row) for row in data.values()) + b"\n", mtime=0))
    present=sum(r["transitions"] is not None for r in coverage)
    write(out / "bank_verification.json", {**verify, "stage_panels_present": present, "stage_panels_missing": len(coverage)-present,
                                           "processed_own_rows": source_rows[1], "cross_reward_fixed_rows": len(data),
                                           "cross_reward_evaluations": len(data) * len(code),
                                           "sample_anchors": len(samples), "wall_seconds": perf_counter() - started,
                                           "no_endpoint_product_opened": True})


def observe_point(point, role):
    cases = point["cases"]
    n = len(cases)
    stats = Counter(r["outcome"] for r in cases)
    check(n == (30 if role == "screening" else 100), "Unexpected evaluation sample size")
    path_speed = [r["path_m"] / (r["steps"] * .25) for r in cases if r.get("path_m") is not None and r["steps"] > 0]
    return {"panel": role, "step": point["steps"], "n": n, "success": stats["success"],
            "collision": stats["collided"], "timeout": stats["timeout"],
            "success_by_20s": sum(r["arrival_seconds"] is not None and r["arrival_seconds"] <= 20 for r in cases),
            "mean_arrival_seconds": point.get("mean_success_time_seconds"),
            "mean_progress": point.get("task", {}).get("normalized_progress", {}).get("mean"),
            "mean_stall_fraction": point.get("task", {}).get("stall_fraction", {}).get("mean"),
            "mean_navigation_speed_m_s": sum(path_speed) / len(path_speed) if path_speed else None,
            "mean_clearance_m": point.get("safety", {}).get("minimum_clearance", {}).get("mean"),
            "mean_discomfort_seconds": point.get("safety", {}).get("discomfort_seconds", {}).get("mean"),
            "evaluation_transitions": sum(r["steps"] for r in cases), "checkpoint_sha256": point["checkpoint_sha256"]}


def collect_monitoring(packages, ids):
    rows, scope, rosters, timings = [], {}, {}, []
    for cid, pkg in packages.items():
        pr = pkg["payload"]["provenance"]
        folder = replay.candidate_path(RUN, 0, pr["slot"], pr["attempt"])
        for seed in (22000000, 24000000):
            path = folder / f"seed_{seed}/report.json"
            for point in read(path)["history"]:
                step = point["steps"]
                role = "screening" if step <= 10000 else "monitoring"
                item = observe_point(point, role) | {"id": ids[cid], "seed": seed, "source_sha256": file_sha256(path)}
                key = role, step, seed
                roster = [(x["effective_seed"], x["observation_sha256"]) for x in point["cases"]]
                check(roster == rosters.setdefault(key, roster), "Unequal compatible panel roster")
                scope.setdefault(key, {})[ids[cid]] = point["cases"]
                rows.append(item)
                timings.append({"id": ids[cid], "seed": seed, "step": step,
                                "train_seconds": point.get("train_seconds"), "eval_seconds": point.get("eval_seconds")})
    return rows, scope, timings


def paired_results(scope):
    from itertools import combinations
    result = []
    for (role, step, seed), docs in sorted(scope.items()):
        for a,b in combinations(sorted(docs),2):
            for key, event in (("success","success"),("collision","collided")):
                counts = Counter((x["outcome"] == event, y["outcome"] == event)
                                 for x,y in zip(docs[a], docs[b], strict=True))
                result.append({"panel":role,"step":step,"seed":seed,"left":a,"right":b,"metric":key,
                               "both":counts[True,True],"left_only":counts[True,False],
                               "right_only":counts[False,True],"neither":counts[False,False]})
    return result


def run_worker(initial, monitoring):
    ledger = []
    last = 10000
    active = set(initial["ids"])
    with subprocess.Popen([sys.executable, "-m", policy.__name__], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8", bufsize=1) as proc:
        def send(obj):
            proc.stdin.write(wire(obj).decode() + "\n")
            proc.stdin.flush()
        send(initial)
        decision = None
        training = 60000
        for line in proc.stdout:
            event = json.loads(line)
            action = event["action"]
            if action == "RETAIN" and not event.get("complete"):
                check(set(event["retained"]) <= active, "Replay retention substituted candidates")
                active = set(event["retained"])
                ledger.append(event)
                continue
            if action != "REQUEST_NEXT_STAGE":
                decision = event
                ledger.append(event)
                break
            step, ids = event["step"], event["ids"]
            next_index = 0 if last == 10000 else policy.LADDER.index(last) + 1
            check(next_index < len(policy.LADDER) and step == policy.LADDER[next_index]
                  and set(ids) == active and len(ids) == len(active), "Out-of-order or substituted acquisition")
            amount = (step - last) * len(ids)
            check(training + amount <= initial["budget"], "Acquired stage exceeds frozen screening budget")
            available = all((k, step) in monitoring for k in ids)
            rows = {k: {m: monitoring[k, step][m] for m in ("success", "collision")} for k in ids} if available else {}
            send({"step": step, "available": available, "rows": rows})
            ledger.append({**event, "available": available, "training_increment": amount if available else 0,
                           "input_sha256": canonical_digest(rows), "evaluation_transitions": (
                               sum(monitoring[k, step]["evaluation_transitions"] for k in ids) if available else None)})
            if available:
                training += amount
                last = step
        proc.stdin.close()
        code = proc.wait(timeout=20)
        check(code == 0 and decision is not None, "Policy worker failed")
    return {"method": initial["method"], "fixed_cutoff": initial["cutoff"], "decision": decision,
            "last_acquired_stage": last, "screening_training_steps": training, "events": ledger,
            "nominal_fixed_stage_total": policy.projected_training(initial["cutoff"]) if initial["method"] == "P6" else None}


def policies_prepare(out, cfg):
    check(not out.exists(), "Use a fresh policy output directory")
    started = perf_counter()
    verify = accepted()
    prior = read(replay_v42.V41 / "products/partial_ranking_replay.json")
    methods = {r["method"]: r for r in prior["model_free"]}
    packages, _, _, _ = replay.load_gate1()
    ids = prior["archive_identity_crosswalk_audit_only"]
    ranked = methods["micro_rl_no_early_hard_cap"]["order"]
    rows, scope, timings = collect_monitoring(packages, ids)
    monitoring = {(r["id"], r["step"]): r for r in rows if r["panel"] == "monitoring"}
    all_ids = sorted(ids.values())
    inputs = []
    for method, ref, cutoff, budget in (
        ("P0", [], None, 1980000), ("P1", [], 10000, 60000),
        ("P2", methods["legacy_effective_ranking_only"]["order"], 10000, 60000),
        ("P3_legacy", methods["legacy_effective_hard_admission"]["hard_admitted"], 10000, 60000),
        ("P3_v2", methods["v2_hard_admission"]["hard_admitted"], 10000, 60000),
        ("P3_micro", methods["micro_rl_hard_cap"]["hard_admitted"], 10000, 60000),
        ("P4", ranked, 10000, 60000),
        ("P5", prior["partial_ranking"]["ambiguity_set"], None, cfg["adaptive_screening_budget"]),
        *(("P6", ranked if k == 10000 else [], k, 60000+3*(k-10000)) for k in cfg["fixed_cutoffs"]),
    ):
        inputs.append({"schema":policy.PROTOCOL,"method":method,"ids":all_ids,"reference":ref,
                       "cutoff":cutoff,"budget":budget,"cap_pp":cfg["collision_cap_pp"]})
    check([policy.projected_training(k) for k in cfg["fixed_cutoffs"]] == [700000,780000,980000,1280000,1680000],
          "Frozen fixed-stage arithmetic mismatch")
    ledger = [run_worker(d, monitoring) for d in inputs]
    out.mkdir(parents=True, exist_ok=False)
    write(out / "policy_acquisition_ledger.json", {"schema":policy.PROTOCOL,"inputs":inputs,"runs":ledger})
    write(out / "historical_timers.json", {"per_checkpoint": timings,
        "scope": "Historical learner timers include recorder/checkpoint work; endpoint-only and isolated overhead timers unavailable."})
    table = out / "learning_curves_pre_endpoint.csv"
    replay_v41.table(table, rows)
    replay_v41.table(out / "paired_panel_disagreement.csv", paired_results(scope))
    write(out / "policy_freeze.json", {"endpoint_labels_opened":False,"configuration_sha256":file_sha256(CONFIG),
         "ledger_sha256":file_sha256(out / "policy_acquisition_ledger.json"),"curve_sha256":file_sha256(table),
         "source_sha256":{name:file_sha256(HERE / name) for name in ("policy_v43.py","replay_v43.py")},
         "acceptance":verify})
    write(out / "cutoff_leakage_audit.json", {"endpoint_labels_opened":False,"processes":len(inputs),
         "initial_document":"Opaque IDs, predetermined baseline evidence and policy budget only",
         "later_document":"Only explicitly requested candidate IDs and monitoring counts for one step",
         "filesystem":"Worker audit hook denies file opens and network after imports",
         "offline_namespaces":["bank","policy_replay","endpoint_evaluation"], "wall_seconds":perf_counter()-started})


def load_curves(path):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for key in ("seed", "step", "n", "success", "collision", "timeout", "success_by_20s", "evaluation_transitions"):
            r[key] = int(r[key])
    return rows


def quality(decision, endpoints, margin_pp):
    uniform = decision.get("uniform_support")
    pick = decision.get("nomination")
    support = uniform or ([pick] if pick else [])
    feasible = {k for k, v in endpoints.items() if v["collision_rate"] <= .1}
    oracle = max((Fraction(str(endpoints[k]["success_rate"])) for k in feasible), default=None)
    if support:
        good = [k for k in support if k in feasible]
        outcomes = [Fraction(str(endpoints[k]["success_rate"])) for k in good]
        regret = float((oracle - sum(outcomes) / len(outcomes)) * 100) if outcomes else None
        feasible_pick = len(good) / len(support)
        near = sum((oracle - Fraction(str(endpoints[k]["success_rate"]))) * 100 <= margin_pp for k in good) / len(support)
        success = float(sum(Fraction(str(endpoints[k]["success_rate"])) for k in support) / len(support))
        collision = float(sum(Fraction(str(endpoints[k]["collision_rate"])) for k in support) / len(support))
        best = min((-endpoints[k]["success_rate"], endpoints[k]["collision_rate"]) for k in feasible) if feasible else None
        top = sum(k in feasible and (-endpoints[k]["success_rate"], endpoints[k]["collision_rate"]) == best
                  for k in support) / len(support)
    else:
        regret = feasible_pick = near = success = collision = top = None
    kept = decision.get("retained") or []
    recall = ((feasible_pick / len(feasible)) if uniform else len(set(kept) & feasible) / len(feasible)) if feasible else None
    return {"nomination": pick, "uniform_support": uniform, "nomination_coverage": int(bool(support)),
            "abstained": decision["action"] in ("ABSTAIN", "BUDGET_EXHAUSTED"),
            "retained_count": 1 if uniform else len(kept), "feasible_retention": recall,
            "feasible_omission": None if recall is None else 1 - recall,
            "feasible_nomination_probability": feasible_pick, "top_one_correct_probability": top,
            "near_optimal_feasible_probability": near, "success_regret_pp": regret,
            "observed_success": success, "observed_collision": collision,
            "constraint_violation_probability": None if feasible_pick is None else 1 - feasible_pick}


def budget_row(run, curves, labels):
    decision = run["decision"]
    acquired_cost = 60000 + sum(e["training_increment"] for e in run["events"] if e["action"] == "REQUEST_NEXT_STAGE")
    check(acquired_cost == run["screening_training_steps"], "Acquisition ledger failed cost reconciliation")
    screening = sum(r["evaluation_transitions"] for r in curves if r["panel"] == "screening")
    monitor_spent = sum(e["evaluation_transitions"] or 0 for e in run["events"] if e["action"] == "REQUEST_NEXT_STAGE")
    picks = decision.get("uniform_support") or ([decision["nomination"]] if decision.get("nomination") else [])
    reference = run["method"] == "P0"
    if reference:
        final_cases = 300
        endpoint_transitions = sum(sum(c["steps"] for c in row["cases"]) for row in labels.values())
        monitor_future, continuation = 0, 0
    elif picks:
        until = run["last_acquired_stage"]
        continuation = 650000 - until
        monitor_future = sum(r["evaluation_transitions"] for r in curves if r["panel"] == "monitoring" and
                             r["id"] in picks and r["step"] > until) / len(picks)
        endpoint_transitions = sum(sum(c["steps"] for c in labels[k]["cases"]) for k in picks) / len(picks)
        final_cases = 100
    else:
        final_cases = endpoint_transitions = monitor_future = continuation = 0
    cost = acquired_cost + continuation
    if run["nominal_fixed_stage_total"] is not None and picks:
        check(cost == run["nominal_fixed_stage_total"], "Fixed-stage total failed cost reconciliation")
    missing_slots = decision.get("next_unaffordable")
    unresolved = ((missing_slots - run["last_acquired_stage"]) * len(decision["retained"])) if missing_slots else None
    return {"hypothetical_training_steps": cost, "acquired_training_steps": acquired_cost,
            "continuation_steps": continuation, "initial_screening_evaluation_transitions": screening,
            "acquired_monitoring_evaluation_transitions": monitor_spent,
            "continuation_monitoring_evaluation_transitions": monitor_future,
            "endpoint_episodes": final_cases,"endpoint_evaluation_transitions": endpoint_transitions,
            "total_evaluation_transitions": screening+monitor_spent+monitor_future+endpoint_transitions,
            "unresolved_increment_to_next_stage": unresolved,"deployed_decision_api_cost": 0,
            "isolated_checkpoint_overhead_seconds": None,"isolated_recorder_overhead_seconds": None,
            "checkpoint_observations_acquired":sum(len(e["ids"]) for e in run["events"]
                                                   if e["action"]=="REQUEST_NEXT_STAGE" and e["available"])}


def rank_stability(curves):
    answer, previous = [], {}
    scopes = sorted({(x["panel"],x["seed"],x["step"]) for x in curves})
    for role, seed, step in scopes:
        current = [r for r in curves if (r["panel"],r["seed"],r["step"]) == (role,seed,step)]
        ordered = sorted(current,key=lambda r:(-r["success"],r["collision"],r["id"]))
        ids = [r["id"] for r in ordered]
        prior = previous.get((role, seed), (None, []))
        answer.append({"panel":role,"seed":seed,"step":step,"order":ids,"preceding_step":prior[0],
                       "order_changed":None if prior[0] is None else ids!=prior[1],
                       "feasible": [r["id"] for r in ordered if r["collision"]*10<=r["n"]]})
        previous[role, seed] = step, ids
    return answer


def make_plots(out, curves, results, index, stages, matrix, rank_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from itertools import cycle

    matplotlib.rcParams["svg.hashsalt"] = "cardpp-v4.3"

    chart = out/"figures"
    chart.mkdir()
    ids = list(index.values())
    names = dict(zip(ids,"ABC",strict=True))
    colors = dict(zip(ids,("#0072b2","#d55e00","#009e73"),strict=True))
    def save(name, fig):
        fig.tight_layout()
        for fmt in ("png","svg"):
            fig.savefig(chart/f"{name}.{fmt}",dpi=200,metadata={"Date":None} if fmt=="svg" else None)
        plt.close(fig)
    for key in ("success","collision"):
        fig, axes=plt.subplots(1,3,figsize=(11,3.8),sharey=True)
        for ax, panel, n in zip(axes,("screening","monitoring","endpoint"),(30,100,100),strict=True):
            for cid in ids:
                for seed, ls in ((22000000,"-"),(24000000,"--")):
                    sel=sorted((r for r in curves if r["panel"]==panel and r["id"]==cid and r["seed"]==seed),key=lambda q:q["step"])
                    if sel:
                        ax.plot([a["step"]/1000 for a in sel],[a[key]/n*100 for a in sel],ls+"o",color=colors[cid],
                                label=f"{names[cid]} · {seed//10**6}M")
            ax.set(title=f"{panel.title()} · {n} cases",xlabel="Cumulative training (k)",ylim=(0,103))
            if key=="collision": ax.axhline(10,ls=":",color=".45")
            ax.legend(fontsize=7)
        axes[0].set_ylabel(key.title()+" (%)")
        fig.suptitle("CARD++ 650k development cohort · distinct evaluation panels")
        save(key+"_curves",fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for reward,col in zip(("s00a01","s01a00","s02a00"),("tab:blue","tab:orange","tab:green"),strict=True):
        for seed,ls in ((22000000,"-"),(24000000,"--")):
            sel=[r for r in stages if r["candidate"]==reward and r["seed"]==seed and r["transitions"] is not None]
            ax.plot([r["stage"] for r in sel],[r["transitions"] for r in sel],ls+"o",color=col,
                    label=f"{reward} · {seed//10**6}M")
    ax.set(title="Natural archive coverage · 650k development cohort",xlabel="Stage index (0–5)",ylabel="Canonical transitions")
    ax.legend(fontsize=7)
    save("stage_coverage",fig)
    for name,ylabel in (("effective_support_centered","Centered effective support"),("absolute_q99","Absolute reward p99")):
        fig,axes=plt.subplots(1,3,figsize=(10,3.5))
        for ax,behavior in zip(axes,sorted({r["behavior"] for r in matrix}),strict=True):
            for ev, style in zip(sorted({r["evaluated"] for r in matrix}),cycle(("o-","s-","^-"))):
                sel=sorted((r for r in matrix if r["seed"]==22000000 and r["behavior"]==behavior and r["evaluated"]==ev),
                           key=lambda r:r["stage"])
                ax.plot([r["stage"] for r in sel],[r[name] for r in sel],style,label=ev)
            ax.set(title=f"Behavior {behavior}",xlabel="Stage")
            ax.legend(fontsize=7)
        axes[0].set_ylabel(ylabel)
        fig.suptitle("BALANCED archived anchors · learner seed 22M")
        save(name,fig)
    fig,axes=plt.subplots(2,3,figsize=(10,6))
    methods = sorted({r["evaluated"] for r in matrix})
    for ax,k in zip(axes.flat,range(6),strict=True):
        fit={(r["behavior"],r["evaluated"]):r["median"] for r in matrix if r["stage"]==k and r["seed"]==22000000}
        im=ax.imshow([[fit[a,b] for b in methods] for a in methods],cmap="coolwarm")
        ax.set(title=f"Stage {k}",xticks=range(3),yticks=range(3),xticklabels=list("ABC"),yticklabels=list("ABC"))
        ax.set_xlabel("Evaluated reward")
        if k in (0,3): ax.set_ylabel("Behavior")
        fig.colorbar(im,ax=ax,shrink=.7)
    fig.suptitle("Median relabeled reward · BALANCED · learner seed 22M · colors scaled per stage")
    save("cross_reward_matrix",fig)
    fig,ax=plt.subplots(figsize=(7,4))
    monitor=[r for r in rank_rows if r["panel"]=="monitoring"]
    for cid in ids:
        ax.plot([x["step"]/1000 for x in monitor],[x["order"].index(cid)+1 for x in monitor],"-o",label=names[cid])
    ax.set(title="Monitoring rank stability · seed 22M, 100 cases",xlabel="Training (k)",ylabel="Success-first rank",yticks=[1,2,3])
    ax.invert_yaxis()
    ax.legend()
    save("rank_stability",fig)
    fixed=[r for r in results if r["method"]=="P6"]
    fig,ax=plt.subplots(figsize=(7,4))
    ax.plot([r["fixed_cutoff"]/1000 for r in fixed],[r["hypothetical_training_steps"]/1e6 for r in fixed],"-o")
    ax.axhline(1.98,ls=":",color=".5",label="Keep all")
    ax.set(title="Frozen fixed-stage allocation · 650k development cohort",
           xlabel="Selection cutoff (k)",ylabel="Hypothetical training (million transitions)")
    ax.legend()
    save("fixed_training_cost",fig)
    fig,ax=plt.subplots(figsize=(8,4))
    plotted = {}
    for r in results:
        if r["observed_success"] is not None:
            label=r["method"] if r["fixed_cutoff"] is None or r["method"]!="P6" else f"P6@{r['fixed_cutoff']//1000}k"
            key=(r["hypothetical_training_steps"]/1e6,r["observed_success"]*100,bool(r["constraint_violation_probability"]))
            plotted.setdefault(key,[]).append(label)
    for (x,y,unsafe),labels in plotted.items():
        ax.scatter(x,y,c="#d55e00" if unsafe else "#009e73",marker="o")
        ax.annotate(" / ".join(labels),(x,y),xytext=(4,4),textcoords="offset points",fontsize=7)
    ax.set(title="Observed 650k endpoint · 100 cases, seed 22M",
           xlabel="Hypothetical training (million transitions)",ylabel="Observed or expected success (%)")
    save("selection_cost_quality",fig)


def score_only(out, policy_dir, bank_dir, cfg):
    check(not out.exists(), "Use a fresh endpoint scoring directory")
    freeze=read(policy_dir/"policy_freeze.json")
    specs={"configuration_sha256": CONFIG,"ledger_sha256":policy_dir/"policy_acquisition_ledger.json",
           "curve_sha256":policy_dir/"learning_curves_pre_endpoint.csv"}
    check(not freeze["endpoint_labels_opened"] and all(file_sha256(path)==freeze[k] for k,path in specs.items())
          and all(file_sha256(HERE/k)==v for k,v in freeze["source_sha256"].items()),"Frozen policy changed")
    replay_v41.verified_v40(decision_only=False)
    labels_path=replay_v41.V40/"products/evaluation_labels.json"
    labels=read(labels_path)
    prior=read(replay_v41.V40/"products/frozen_predictions.json")
    audit=scoring.score(prior,labels)
    curves=load_curves(policy_dir/"learning_curves_pre_endpoint.csv")
    case_map={r["id"]:r for r in labels["candidates"]}
    end={k:scoring.reconstruct_endpoint(row["cases"]) for k,row in case_map.items()}
    for k,row in case_map.items():
        et=observe_point({"cases":row["cases"],"steps":650000,"checkpoint_sha256":row["final_model_sha256"],
                          "mean_success_time_seconds":sum(c["arrival_seconds"] for c in row["cases"]
                                                         if c["arrival_seconds"] is not None)/sum(
                                                             c["outcome"]=="success" for c in row["cases"])}, "endpoint")
        curves.append({**et,"seed":22000000,"id":k,"source_sha256":file_sha256(labels_path)})
    ledger=read(policy_dir/"policy_acquisition_ledger.json")
    results=[]
    for run in ledger["runs"]:
        q=quality(run["decision"],end,cfg["practical_regret_margin_pp"])
        results.append({"method":run["method"],"fixed_cutoff":run["fixed_cutoff"],"status":run["decision"]["action"],**q,
                        "hard_filter_false_rejection":q["feasible_omission"] if run["method"].startswith("P3") else None,
                        **budget_row(run,curves,case_map)})
    reference=next(r for r in results if r["method"]=="P0")
    check(reference["hypothetical_training_steps"]==1980000,"Full reference cost drift")
    # Cost-quality frontier compares observed nominations with defined feasible regret only.
    valid=[r for r in results if r["constraint_violation_probability"]==0 and r["success_regret_pp"] is not None]
    frontier=[]
    for r in results:
        eligible=r in valid
        frontier.append({**r,"qualified_for_feasible_deterministic_frontier":eligible,
          "pareto_undominated":eligible and not any(
              x["hypothetical_training_steps"]<=r["hypothetical_training_steps"] and x["success_regret_pp"]<=r["success_regret_pp"]
              and (x["hypothetical_training_steps"],x["success_regret_pp"])!=(r["hypothetical_training_steps"],r["success_regret_pp"])
              for x in valid)})
    out.mkdir(parents=True,exist_ok=False)
    ranked=rank_stability(curves)
    crossing=[]
    for cid in sorted(case_map):
        points=sorted((r for r in curves if r["id"]==cid and r["panel"]=="monitoring"),key=lambda r:r["step"])
        passes=[i for i,r in enumerate(points) if r["collision"]<=cfg["collision_cap_pp"]]
        i=passes[0] if passes else None
        crossing.append({"id":cid,"first_monitoring_pass":points[i]["step"] if i is not None else None,
                         "last_observed_failure_before_pass":points[i-1]["step"] if i not in (None,0) else None,
                         "later_monitoring_violations":[r["step"] for r in points[i+1:] if r["collision"]>cfg["collision_cap_pp"]]
                                                      if i is not None else [],
                         "endpoint_pass":end[cid]["collision_rate"]<=.1})
    for title,items in (("learning_curves",curves),("rank_stability",ranked),("constraint_crossings",crossing),
                        ("policy_replay_results",results),("cost_quality_frontier",frontier)):
        replay_v41.table(out/f"{title}.csv",items)
    write(out/"endpoint_verification.json",{"label_product_sha256":file_sha256(labels_path),
         "scoring_after_policy_freeze":True,"paired_endpoint_counts":audit["paired_case_counts"],
         "uniform_expectations_exact":audit["uniform_random"],"actual_historical_training_steps":1980000,
         "actual_historical_evaluation_transitions":reference["total_evaluation_transitions"],
         "actual_V4_3_training_steps":0,"actual_V4_3_api_requests":0})
    if bank_dir:
        stages=read(bank_dir/"stage_manifests.json")["panels"]
        with (bank_dir/"cross_reward_matrix.csv").open(newline="",encoding="utf-8") as stream:
            matrix=[{**r,"seed":int(r["seed"]),"stage":int(r["stage"]),
                     **{k:float(r[k]) for k in ("effective_support_centered","absolute_q99","median")}} for r in csv.DictReader(stream)]
        ids=read(replay_v42.V41/"products/partial_ranking_replay.json")["archive_identity_crosswalk_audit_only"]
        make_plots(out,curves,results,ids,stages,matrix,ranked)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("bank","prepare","score"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--policy-dir",type=Path)
    parser.add_argument("--bank-dir",type=Path)
    args=parser.parse_args()
    cfg=read(CONFIG)
    check(not cfg["network_authorized"] and tuple(cfg["stage_boundaries"])==bank.BOUNDS,"Invalid frozen configuration")
    if args.command=="score":
        if not args.policy_dir: parser.error("score requires --policy-dir")
        score_only(args.out,args.policy_dir,args.bank_dir,cfg)
    else:
        sys.addaudithook(replay_v42.block_label_files)
        (archive_build if args.command=="bank" else policies_prepare)(args.out,cfg)


if __name__=="__main__":
    main()
