"""Safe evaluator for task goal predicates stored in the dataset.

Predicates are tiny Python-like expressions over the final state `s`, e.g.
    s['objects']['kettle']['loc']=='stove' and s.get('ever_on_stove')
Earlier versions called eval() on them; datasets are data, so this walks a whitelisted AST
instead (subscripts, s.get(...), ==/!=/in, and/or/not, literals). Anything else raises."""
import ast

_ALLOWED = (ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.Compare, ast.Eq,
            ast.NotEq, ast.In, ast.NotIn, ast.Subscript, ast.Constant, ast.Name, ast.Load, ast.Call, ast.Attribute)


class UnsafePredicate(ValueError):
    pass


def _check(tree):
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise UnsafePredicate(f"disallowed syntax: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id != "s":
            raise UnsafePredicate(f"unknown name: {node.id}")
        if isinstance(node, ast.Attribute) and node.attr != "get":
            raise UnsafePredicate(f"disallowed attribute: {node.attr}")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Attribute) and node.func.attr == "get"):
            raise UnsafePredicate("only .get() calls are allowed")


def _ev(n, s):
    if isinstance(n, ast.Expression):
        return _ev(n.body, s)
    if isinstance(n, ast.Constant):
        return n.value
    if isinstance(n, ast.Name):
        return s
    if isinstance(n, ast.Subscript):
        base = _ev(n.value, s)
        key = _ev(n.slice, s)
        try:
            return base[key]
        except (KeyError, IndexError, TypeError):
            return None
    if isinstance(n, ast.Call):
        base = _ev(n.func.value, s)
        args = [_ev(a, s) for a in n.args]
        return base.get(*args) if isinstance(base, dict) else None
    if isinstance(n, ast.BoolOp):
        vals = (_ev(v, s) for v in n.values)
        return all(vals) if isinstance(n.op, ast.And) else any(vals)
    if isinstance(n, ast.UnaryOp):
        return not _ev(n.operand, s)
    if isinstance(n, ast.Compare):
        left = _ev(n.left, s)
        for op, comp in zip(n.ops, n.comparators):
            right = _ev(comp, s)
            ok = {ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b,
                  ast.In: lambda a, b: b is not None and a in b, ast.NotIn: lambda a, b: b is None or a not in b}[type(op)](left, right)
            if not ok:
                return False
            left = right
        return True
    raise UnsafePredicate(type(n).__name__)


def evaluate(expr: str, state: dict) -> bool:
    tree = ast.parse(expr, mode="eval")
    _check(tree)
    return bool(_ev(tree, state))
