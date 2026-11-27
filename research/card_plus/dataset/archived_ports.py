"""Port archived CrowdNav reward source to the current numeric executor."""

import ast
from pathlib import Path

from card_plus.dataset.numeric_reward import compile_numeric_reward
from research.card_plus.dataset.reward_zoo import ZooReward, harvest_candidates_from_run


class _ArchiveSyntax(ast.NodeTransformer):
    def visit_AnnAssign(self, node):
        if isinstance(node.target, ast.Name) and node.value is not None:
            return ast.Assign([node.target], self.visit(node.value))
        return node

    def visit_Call(self, node):
        self.generic_visit(node)
        if node.keywords:
            return node
        if ast.unparse(node.func) == "np.square" and [ast.unparse(arg) for arg in node.args] == ["action"]:
            return ast.BinOp(ast.Name("action", ast.Load()), ast.Mult(), ast.Name("action", ast.Load()))
        if isinstance(node.func, ast.Name) and node.func.id == "min" and len(node.args) == 3:
            first, second, third = node.args
            return ast.Call(node.func, [ast.Call(node.func, [first, second], []), third], [])
        return node


def port_archived_reward(source: str) -> str:
    """Remove archived syntax the executor does not consume, then validate."""
    tree = ast.parse(source)
    tree.body = [
        node for node in tree.body
        if not (isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "typing"
                and all(name.name in {"Dict", "Tuple"} and name.asname is None for name in node.names))
    ]
    result = ast.unparse(ast.fix_missing_locations(_ArchiveSyntax().visit(tree))) + "\n"
    compile_numeric_reward(result)
    return result


def import_executor_candidates(run_dirs: list[Path]) -> list[ZooReward]:
    """Read archived candidate copies and keep the original source location."""
    rewards = []
    seen = set()
    for run_dir in sorted(set(run_dirs)):
        for reward in harvest_candidates_from_run(run_dir):
            original = reward.code
            try:
                compile_numeric_reward(original)
            except ValueError:
                try:
                    reward.code = port_archived_reward(original)
                except (ValueError, SyntaxError) as exc:
                    print(f"Skipping {run_dir.name}/{reward.reward_id}: {exc}")
                    continue
            code_key = ast.dump(ast.parse(reward.code))
            if code_key in seen:
                continue
            seen.add(code_key)
            step, slot = reward.reward_id.split("_cand_")
            source = run_dir / step / "candidates" / f"cand_{slot}" / "specific.py"
            reward.reward_id = f"{run_dir.name}_{reward.reward_id}"
            reward.meta = {
                "run_dir": run_dir.as_posix(),
                "step": int(step.removeprefix("code_")),
                "slot": int(slot),
                "attempt": reward.meta.get("attempt"),
                "archived_source": source.as_posix(),
                "ported": reward.code != original,
            }
            rewards.append(reward)
    return rewards
