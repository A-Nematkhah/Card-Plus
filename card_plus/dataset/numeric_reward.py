"""Compile the loop-free numeric subset used by offline CrowdNav rewards."""
import ast

import numpy as np


# Maximum positional arity excludes NumPy output buffers and dtype arguments.
_OPERATIONS = {
    "abs": (abs, 1), "float": (float, 1), "min": (min, 2), "max": (max, 2),
    "np.abs": (np.abs, 1), "np.sqrt": (np.sqrt, 1), "np.exp": (np.exp, 1),
    "np.tanh": (np.tanh, 1), "np.log": (np.log, 1), "np.sum": (np.sum, 1),
    "np.mean": (np.mean, 1), "np.clip": (np.clip, 3), "np.dot": (np.dot, 2),
    "np.minimum": (np.minimum, 2), "np.maximum": (np.maximum, 2),
    "np.linalg.norm": (np.linalg.norm, 1),
}
_SIMPLE = (ast.BinOp, ast.UnaryOp, ast.Compare, ast.IfExp, ast.BoolOp,
           ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub, ast.UAdd,
           ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq, ast.Is,
           ast.IsNot, ast.And, ast.Or, ast.Not, ast.Subscript, ast.Slice,
           ast.Index, ast.Load, ast.If, ast.Pass)


def _invalid(node):
    raise ValueError(f"Unsupported numeric reward syntax: {type(node).__name__}")


def _path(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return _path(node.value) + "." + node.attr
    # Legacy generated rewards spell np as __import__('numpy').
    if ast.dump(node) == ast.dump(ast.parse("__import__('numpy')", mode="eval").body):
        return "np"
    return ""


class _NumericBody(ast.NodeTransformer):
    def generic_visit(self, node):
        if not isinstance(node, _SIMPLE):
            _invalid(node)
        return super().generic_visit(node)

    def visit_Name(self, node):
        if node.id.startswith("_") or node.id in ("self", "np"):
            _invalid(node)
        return node

    def visit_Constant(self, node):
        if node.value is not None and type(node.value) not in (bool, int, float):
            _invalid(node)
        if type(node.value) is int and abs(node.value) > 10**9:
            _invalid(node)
        if type(node.value) is int:
            return ast.Constant(float(node.value))
        return node

    def visit_BinOp(self, node):
        if isinstance(node.op, ast.Pow):
            exponent = node.right
            if not (isinstance(exponent, ast.Constant)
                    and type(exponent.value) is int and 0 <= exponent.value <= 8):
                _invalid(node)
            node.left = self.visit(node.left)
            return node
        return self.generic_visit(node)

    def visit_Dict(self, node):
        if not all(isinstance(key, ast.Constant) and isinstance(key.value, str) for key in node.keys):
            _invalid(node)
        node.values = [self.visit(value) for value in node.values]
        return node

    def visit_Subscript(self, node):
        # CrowdNav observations are flat. Literal indices and slices keep every
        # intermediate vector within the size of the original observation.
        def valid_index(part):
            if isinstance(part, ast.UnaryOp) and isinstance(part.op, ast.USub):
                part = part.operand
            return isinstance(part, ast.Constant) and type(part.value) is int
        index = node.slice.value if isinstance(node.slice, ast.Index) else node.slice
        parts = (index.lower, index.upper, index.step) if isinstance(index, ast.Slice) else (index,)
        if not all(part is None or valid_index(part) for part in parts):
            _invalid(node)
        node.value = self.visit(node.value)
        return node

    def visit_Attribute(self, node):
        if _path(node) == "self.pre_obs":
            return ast.Name(id="_previous", ctx=ast.Load())
        _invalid(node)

    def visit_Call(self, node):
        if ast.dump(node) == ast.dump(ast.parse('getattr(self, "pre_obs", None)', mode="eval").body):
            return ast.Name(id="_previous", ctx=ast.Load())
        name = _path(node.func)
        if name not in _OPERATIONS or node.keywords or len(node.args) > _OPERATIONS[name][1]:
            _invalid(node)
        node.func = ast.Name(id="_op_" + name.replace(".", "_"), ctx=ast.Load())
        node.args = [self.visit(arg) for arg in node.args]
        return node

    def visit_Assign(self, node):
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Subscript):
            target = node.targets[0]
            key = target.slice.value if isinstance(target.slice, ast.Index) else target.slice
            if not (isinstance(target.value, ast.Name) and isinstance(key, ast.Constant)
                    and isinstance(key.value, str)):
                _invalid(target)
            # Only dictionaries can be written here. Action and observation arrays
            # remain read-only from the reward's perspective.
            return ast.Expr(ast.Call(
                ast.Name("_set_component", ast.Load()),
                [self.visit(node.value), self.visit(target.value), key],
                [],
            ))
        if not all(isinstance(t, ast.Name) for t in node.targets):
            _invalid(node)
        for target in node.targets:
            self.visit(target)
        node.value = self.visit(node.value)
        return node

    def visit_AugAssign(self, node):
        if not isinstance(node.target, ast.Name):
            _invalid(node)
        # Rebind to a new value so aliased observation slices are never modified.
        value = ast.BinOp(ast.Name(node.target.id, ast.Load()), node.op, node.value)
        return self.visit_Assign(ast.Assign([node.target], value))

    def visit_Import(self, node):
        if [(n.name, n.asname) for n in node.names] == [("numpy", "np")]:
            return ast.Pass()
        _invalid(node)

    def visit_Return(self, node):
        value = node.value
        if isinstance(value, ast.Tuple) and len(value.elts) == 2:
            total, parts = value.elts
            if not isinstance(parts, (ast.Dict, ast.Name)):
                _invalid(value)
            value.elts[0] = self.visit(total)
            value.elts[1] = self.visit(parts)
        elif value is not None:
            node.value = self.visit(value)
        return node


def _set_component(value, components, key):
    if type(components) is not dict:
        raise ValueError("Reward component assignment requires a dictionary")
    components[key] = value


def compile_numeric_reward(source):
    if len(source) > 32_768:
        raise ValueError("Reward source exceeds size limit")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ValueError("Invalid reward syntax") from exc
    body = tree.body
    if body and isinstance(body[0], ast.Import):
        _NumericBody().visit(body[0])
        body = body[1:]
    if len(body) != 1 or not isinstance(body[0], ast.FunctionDef):
        raise ValueError("Expected one compute_dense_reward function")
    fn = body[0]
    args = fn.args
    parameters = [arg.arg for arg in args.args]
    if (fn.name != "compute_dense_reward" or fn.decorator_list or args.defaults
            or args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg
            or parameters not in (["self", "action", "obs"], ["action", "obs"])):
        raise ValueError("Expected compute_dense_reward with action and obs, optionally preceded by self")
    if sum(1 for _ in ast.walk(fn)) > 2048:
        raise ValueError("Reward exceeds operation limit")
    # Build a fresh signature. Source annotations and decorators never execute.
    wrapper = ast.parse("def reward(_previous, action, obs): pass")
    statements = fn.body[1:] if ast.get_docstring(fn) is not None else fn.body
    wrapper.body[0].body = [_NumericBody().visit(stmt) for stmt in statements] or [ast.Pass()]
    namespace = {"__builtins__": {}, "_set_component": _set_component}
    namespace.update({"_op_" + k.replace(".", "_"): v[0] for k, v in _OPERATIONS.items()})
    exec(compile(ast.fix_missing_locations(wrapper), "<numeric reward>", "exec"), namespace)
    compiled = namespace["reward"]

    def evaluate(pre_obs, action, obs):
        previous = None if pre_obs is None else np.asarray(pre_obs, dtype=np.float64)
        return compiled(previous, np.asarray(action, dtype=np.float64), np.asarray(obs, dtype=np.float64))

    return evaluate
