"""Restricted numeric reward inspection and returned-component reconciliation."""

import ast
from collections import defaultdict
from math import fsum, isclose

import numpy as np

from card_plus.dataset.numeric_reward import compile_numeric_reward
from card_plus.dataset.rescore import _scalar_reward
from research.gate1_v3.jev_hybrid.evidence import model_code


ABS_TOL = 1e-10
REL_TOL = 1e-12


def structure(source):
    cleaned, digest = model_code(source)
    tree = ast.parse(cleaned)
    keyed, assignments = defaultdict(set), defaultdict(list)
    returns = [node for node in ast.walk(tree) if isinstance(node, ast.Return)]
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for name in node.targets:
                if isinstance(name, ast.Name):
                    assignments[name.id].append(ast.unparse(node.value))
    for node in returns:
        if isinstance(node.value, ast.Tuple):
            parts = node.value.elts[1]
            if isinstance(parts, ast.Name) and len(assignments[parts.id]) == 1:
                parts = ast.parse(assignments[parts.id][0], mode="eval").body
            if isinstance(parts, ast.Dict):
                for key, value in zip(parts.keys, parts.values, strict=True):
                    if isinstance(key, ast.Constant) and isinstance(key.value, str):
                        keyed[key.value].add(ast.unparse(value))
    return {
        "version": 1, "ast_sha256": digest, "components": [
            {"id": key, "expressions": sorted(exprs), "unit": "reward_unit",
             "status": "structural_observation",
             "referenced_assignments": {name: value for name, value in sorted(assignments.items())
                                        if any(name in {n.id for n in ast.walk(ast.parse(e, mode="eval"))
                                                         if isinstance(n, ast.Name)} for e in exprs)}}
            for key, exprs in sorted(keyed.items())
        ],
        "branches": [ast.unparse(n.test) for n in ast.walk(tree) if isinstance(n, (ast.If, ast.IfExp))],
        "return_expressions": [ast.unparse(n.value.elts[0] if isinstance(n.value, ast.Tuple) else n.value)
                               for n in returns],
        "numeric_literals": sorted({n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
                                    and type(n.value) in (int, float)}),
        "input_dependencies": sorted({ast.unparse(n) for n in ast.walk(tree) if isinstance(n, ast.Subscript)
                                      and ast.unparse(n.value) in {"obs", "self.pre_obs", "action"}}),
        "numeric_operations": sorted({ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}),
        "decomposition": "returned_components_require_numeric_verification" if keyed else "unsupported_decomposition",
        "global_magnitude_bound": None, "bound_reason": "no_symbolic_range_proof",
    }


def event_at(batch, i):
    if batch["timeout"][i]:
        return "timeout"
    if batch["sim_collision"][i]:
        return "native_collision"
    if batch["success"][i]:
        return "native_goal"
    return "nonterminal" if not batch["terminated"][i] and not batch["truncated"][i] else "other_end"


def quantiles(values):
    if not values:
        return None
    a = np.asarray(values, dtype=np.float64)
    q05, median, q95 = np.quantile(a, [0.05, 0.5, 0.95])
    return {"n": len(a), "mean": float(np.mean(a)), "median": float(median),
            "q05": float(q05), "q95": float(q95), "mean_absolute": float(np.abs(a).mean()),
            "absolute_q99": float(np.quantile(np.abs(a), .99)), "min": float(a.min()), "max": float(a.max()),
            "nonzero_count": int(np.count_nonzero(a))}


class ObservationAudit:
    def __init__(self, source):
        self.executor = compile_numeric_reward(source)
        self.values = defaultdict(list)
        self.mismatches = []
        self.rows = 0
        self.component_rows = 0
        self.recorded_rows = 0
        self.opposing_sign_rows = 0
        self.absolute_components = 0.0
        self.cancellation = 0.0

    def observe(self, batch, identity, *, recorded=False):
        totals, components = [], []
        for i, (pre, action, post) in enumerate(zip(*(batch[k] for k in ("pre_obs", "action", "next_obs")), strict=True)):
            result = self.executor(pre, action, post)
            total = _scalar_reward(result)
            parts = {k: _scalar_reward(v) for k, v in result[1].items()} if isinstance(result, tuple) and isinstance(result[1], dict) else None
            location = {"artifact": identity, "row": i}
            if parts is not None:
                self.component_rows += 1
                reconstructed = fsum(parts.values())
                if not isclose(reconstructed, total, rel_tol=REL_TOL, abs_tol=ABS_TOL):
                    self.mismatches.append({**location, "kind": "component_sum", "expected": total, "actual": reconstructed})
                magnitude = fsum(abs(v) for v in parts.values())
                self.absolute_components += magnitude
                self.cancellation += magnitude - abs(reconstructed)
                self.opposing_sign_rows += any(v > 0 for v in parts.values()) and any(v < 0 for v in parts.values())
            if recorded:
                self.recorded_rows += 1
                cast = float(np.float32(total))
                if cast != batch["sac_reward"][i]:
                    self.mismatches.append({**location, "kind": "recorded_float32", "expected": float(batch["sac_reward"][i]), "actual": cast})
            event = event_at(batch, i)
            for component, value in {"executor_total": total, **(parts or {})}.items():
                self.values[event, component].append(value)
                self.values["all", component].append(value)
            self.rows += 1
            totals.append(total)
            components.append(parts)
        return totals, components

    def summary(self):
        stats = []
        for (event, name), values in sorted(self.values.items()):
            share = (sum(abs(v) for v in values) / self.absolute_components
                     if event == "all" and name != "executor_total" and self.absolute_components else None)
            stats.append({"event": event, "component": name, "absolute_component_mass_share": share, **quantiles(values)})
        return {"rows": self.rows, "decomposed_rows": self.component_rows, "recorded_reward_rows": self.recorded_rows,
                "mismatches": self.mismatches, "opposing_sign_rows": self.opposing_sign_rows,
                "cancellation_fraction": self.cancellation / self.absolute_components if self.absolute_components else None,
                "absolute_tolerance": ABS_TOL, "relative_tolerance": REL_TOL,
                "recorded_tolerance": "exact_after_float32_cast", "statistics": stats}
