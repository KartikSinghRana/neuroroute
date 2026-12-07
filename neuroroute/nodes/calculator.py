"""Safe arithmetic calculator node: AST-whitelist evaluator. Never uses eval/exec."""
from __future__ import annotations

import ast
import math
import operator
import re

_BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNOPS = {ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"abs": abs, "round": round, "min": min, "max": max, "sqrt": math.sqrt,
          "floor": math.floor, "ceil": math.ceil}
MAX_POW = 100
MAX_ABS = 1e15


class CalcError(ValueError):
    pass


def _normalise(expr: str) -> str:
    e = expr.strip().strip("`$").strip()
    e = e.replace("×", "*").replace("·", "*").replace("÷", "/").replace("−", "-").replace("^", "**")
    e = re.sub(r"(?<=\d),(?=\d{3}\b)", "", e)  # 1,200 -> 1200
    e = e.replace("$", "").replace("₹", "")
    e = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", e)
    e = e.split("=")[0]  # "3*4 = 12" -> "3*4"
    return e.strip()


def _ev(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _ev(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left, right = _ev(node.left), _ev(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > MAX_POW or abs(left) > 1e6):
            raise CalcError("exponent too large")
        try:
            val = _BINOPS[type(node.op)](left, right)
        except ZeroDivisionError as e:
            raise CalcError("division by zero") from e
        if isinstance(val, complex) or abs(val) > MAX_ABS:
            raise CalcError("result out of range")
        return val
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNOPS:
        return _UNOPS[type(node.op)](_ev(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id in _FUNCS and not node.keywords:
        args = [_ev(a) for a in node.args]
        try:
            return _FUNCS[node.func.id](*args)
        except (TypeError, ValueError) as e:
            raise CalcError(str(e)) from e
    raise CalcError(f"disallowed syntax: {type(node).__name__}")


def evaluate(expr: str) -> float:
    """Evaluate an arithmetic expression safely. Raises CalcError on anything else."""
    e = _normalise(expr)
    if not e or len(e) > 300:
        raise CalcError("empty or too long")
    try:
        tree = ast.parse(e, mode="eval")
    except SyntaxError as ex:
        raise CalcError(f"syntax error: {ex.msg}") from ex
    return float(_ev(tree))


def format_number(x: float) -> str:
    if math.isfinite(x) and abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:.6f}".rstrip("0").rstrip(".")


def run(expr: str | None) -> tuple[str | None, bool, str | None]:
    """Returns (formatted value or None, calc_ok, error)."""
    if not expr:
        return None, False, "no EXPR line"
    try:
        return format_number(evaluate(expr)), True, None
    except CalcError as e:
        return None, False, str(e)
