"""Archive predictions and continue all Mini candidates on one shared learner seed."""

from random import Random

from card_plus.dataset.provenance import file_sha256
from research.gate1_v3.offline_benchmark.registry import read, write

from . import gate1_stop
from .pipeline import candidate_path


PLAN = "comparative_plan.v1.json"
RESULT = "comparative_results.v1.json"


def candidate_id(row):
    return f"s{row['slot']:02d}a{row['attempt']:02d}"


def freeze_predictions(root, cfg, rounds):
    if len(rounds) != 1 or rounds[0]["round"] != 0:
        raise ValueError("Comparative Mini requires one completed Gate 1 round")
    folder = root / "gate1_v3" / "0"
    decision = rounds[0]["gate1_v3_decision"]
    if read(folder / "decision.json") != decision:
        raise ValueError("Comparative Gate 1 decision changed")
    ranking_path = folder / "ranking.v1.json"
    if file_sha256(ranking_path) != decision["hybrid"]["ranking_sha256"]:
        raise ValueError("Comparative ranking changed before sealing")
    ranking = read(ranking_path)
    legacy = decision["legacy_effective_shadow_ranking"]
    v2 = decision["v2_shadow_ranking"]
    pool = set(ranking["evidence_hashes"])
    order = [candidate_id(row) for row in legacy]
    v2_order = [candidate_id(row) for row in v2]
    judge = ranking["judge_ranking"]
    if len(pool) != 3 or any(len(seq) != 3 or set(seq) != pool for seq in (order, v2_order, judge["order"])):
        raise ValueError("Comparative Mini requires the same three candidates for all rankings")
    micro = ranking["baselines"]["B3"]
    random_pick = ranking["baselines"]["B0"]["selected"]
    remainder = sorted(pool - {random_pick})
    Random(f"{cfg['selection_seed']}:comparative-random-tail").shuffle(remainder)
    inventory = [{"round": 0, "gate1_v3_decision": {"winner": row},
                  "evidence_sha256": ranking["evidence_hashes"][candidate_id(row)]}
                 for row in sorted(legacy, key=candidate_id)]
    return {"schema_version": 1, **cfg["hybrid"]["gate3_comparison"], "inventory": inventory,
            "predictions": {
                "legacy_effective": {"order": order, "selected": order[0]},
                "v2": {"order": v2_order, "selected": v2_order[0]},
                "micro_rl": {"order": micro["feasible"], "selected": micro["selected"], "status": micro["status"]},
                "clef_hybrid": {"order": judge["order"], "selected": ranking["active"],
                                "clef_nomination": judge["selected"], "status": judge["status"],
                                "fallback": ranking["fell_back"]},
                "random": {"order": [random_pick, *remainder], "selected": random_pick},
            }}


def endpoint_comparison(predictions, trials, collision_cap=0.1):
    endpoints = {name: trial["endpoint"] for name, trial in trials.items()}
    feasible = {name: (-row["success_rate"], row["collision_rate"]) for name, row in endpoints.items()
                if row["collision_rate"] <= collision_cap}
    rank_by_candidate = {name: (1 + sum(value < feasible[name] for value in feasible.values())
                                if name in feasible else None) for name in endpoints}
    oracle = -min(feasible.values())[0] if feasible else None
    methods = {}
    for name, prediction in predictions.items():
        selected = prediction["selected"]
        endpoint = endpoints.get(selected)
        methods[name] = {
            **prediction, "selected_endpoint_success": endpoint["success_rate"] if endpoint else None,
            "selected_endpoint_collision": endpoint["collision_rate"] if endpoint else None,
            "selected_endpoint_feasible": selected in feasible if endpoint else None,
            "selected_endpoint_rank": rank_by_candidate.get(selected),
            "success_regret": oracle - endpoint["success_rate"] if selected in feasible else None,
            "rank_comparison": [{"candidate": key, "prediction_position": i, "endpoint_rank": rank_by_candidate[key]}
                                for i, key in enumerate(prediction["order"], start=1)],
        }
    return {"collision_cap": collision_cap, "feasible_endpoint_ranks": rank_by_candidate,
            "oracle_success": oracle, "methods": methods,
            "undefined": "Null denotes abstention, an infeasible candidate, or an empty feasible set as applicable."}


def run_comparison(args, cfg, rounds, saved):
    from code_generation.self_reflection import crowdnav_card_sac_h10 as runner

    path = args.out / PLAN
    if saved is None:
        if not args.stop_after_gate1:
            raise ValueError("Comparative Gate 3 requires a sealed Gate 1 run")
        runner.remaining(args)
        plan = freeze_predictions(args.out, cfg, rounds)
        write(path, plan)
        gate1_stop.complete(args.out, cfg, rounds, plan["inventory"])
    else:
        plan = read(path)
        gate1_stop.verify(args.out, cfg, plan["inventory"], saved)
    if args.stop_after_gate1:
        print(f"Gate 1 complete. Frozen comparative predictions: {path}", flush=True)
        return

    args.deadline = gate1_stop.resume_deadline(args.out, saved)
    seed = cfg["hybrid"]["gate3_comparison"]["learner_seed"]
    if seed != plan["learner_seed"] or args.final_steps != plan["checkpoints"][-1]:
        raise ValueError("Comparative learner seed or endpoint changed after Gate 1")

    queue = []
    for entry in plan["inventory"]:
        winner = entry["gate1_v3_decision"]["winner"]
        folder = candidate_path(args.out, entry["round"], winner["slot"], winner["attempt"])
        package = read(folder / "evidence.v1.json")["payload"]
        point = next(row["checkpoints"][-1] for row in package["micro_rl"] if row["learner_seed"] == seed)
        trial = folder / f"seed_{seed}"
        runner.require_probe_checkpoint(trial, read(trial / "report.json"), seed,
                                        winner["reward_sha256"], point, args.final_steps)
        queue.append((package["candidate_id"], folder, point))
    if len(queue) != 3 or len({name for name, _, _ in queue}) != 3:
        raise ValueError("Comparative Gate 3 requires three distinct trials")

    trials = {}
    for name, folder, point in queue:
        print(f"Continuing {name} on prespecified seed {seed} to {args.final_steps} steps", flush=True)
        [result] = runner.train_recorded_pair(folder, folder / "reward.py", args.final_steps, args,
                                              direct_evidence={seed: point})
        if result["seed"] != seed or result["steps"] != args.final_steps:
            raise ValueError("Comparative continuation returned a different seed or endpoint")
        trial_root = folder / f"seed_{seed}"
        history = read(trial_root / "report.json")["history"]
        stage = [row for row in history if row["steps"] > point["steps"]]
        if ([row["steps"] for row in stage] != plan["checkpoints"]
                or any(file_sha256(trial_root / row["checkpoint"]) != row["checkpoint_sha256"] for row in stage)):
            raise ValueError("Comparative checkpoint ladder is incomplete or changed")
        trials[name] = {"gate3": result, "validation_history": stage,
                        "checkpoint_root": trial_root.relative_to(args.out).as_posix()}

    runner.torch.set_num_threads(2)
    roster = None
    for trial in trials.values():
        checkpoint_root = args.out / trial["checkpoint_root"]
        endpoint = runner.evaluate_recorded_endpoint(args, checkpoint_root / trial["gate3"]["checkpoint"])
        panel = [(row["effective_seed"], row["observation_sha256"]) for row in endpoint["cases"]]
        if len(panel) != args.eval_episodes or len(set(panel)) != len(panel) or (roster is not None and panel != roster):
            raise ValueError("Comparative endpoint scenario panels differ")
        roster = panel
        trial["endpoint"] = endpoint
    write(args.out / RESULT, {"schema_version": 1, "role": "development", "endpoint_learner_seeds": [seed],
                              "endpoint_steps": args.final_steps, "endpoint_panel_seed": args.test_seed,
                              "gate2_enabled": False, "plan_sha256": file_sha256(path), "trials": trials,
                              **endpoint_comparison(plan["predictions"], trials)})
