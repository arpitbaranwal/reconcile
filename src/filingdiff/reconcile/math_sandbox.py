"""AST-safe deterministic math evaluator and financial verification helpers."""

from __future__ import annotations

import ast
import operator
import re
from collections.abc import Callable, Mapping
from typing import Literal

from filingdiff.reconcile.schemas import MathProof


class UnsafeExpressionError(ValueError):
    """Raised when an expression contains disallowed AST nodes or unsafe operations."""


_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Callable[..., float]] = {
    "abs": lambda x: float(abs(x)),
    "round": lambda x, n=0: float(round(x, int(n))),
    "min": lambda *args: float(min(args)),
    "max": lambda *args: float(max(args)),
}

_SCALE_MULTIPLIER: dict[str, float] = {
    "ONE": 1.0,
    "PERCENT": 1.0,
    "BPS": 1.0,
    "THOUSAND": 1e3,
    "MILLION": 1e6,
    "BILLION": 1e9,
}

_DECIMAL_RE = re.compile(r"[-+]?\d[\d,]*(?:\.(\d+))?")


def _eval_node(node: ast.AST, variables: Mapping[str, float]) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, variables)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise UnsafeExpressionError(f"Unsupported constant type: {type(node.value).__name__}")
        return float(node.value)

    if isinstance(node, ast.Name):
        if node.id not in variables:
            raise UnsafeExpressionError(f"Unknown variable '{node.id}' in expression")
        return float(variables[node.id])

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise UnsafeExpressionError(f"Disallowed unary operator: {type(node.op).__name__}")
        return float(op_fn(_eval_node(node.operand, variables)))

    if isinstance(node, ast.BinOp):
        op_fn = _BIN_OPS.get(type(node.op))
        if op_fn is None:
            raise UnsafeExpressionError(f"Disallowed binary operator: {type(node.op).__name__}")
        left = _eval_node(node.left, variables)
        right = _eval_node(node.right, variables)
        if isinstance(node.op, ast.Div) and right == 0.0:
            raise ZeroDivisionError("Division by zero in math sandbox expression")
        return float(op_fn(left, right))

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise UnsafeExpressionError("Only simple calls to safe builtin math functions allowed")
        fn = _SAFE_FUNCS.get(node.func.id)
        if fn is None:
            raise UnsafeExpressionError(f"Disallowed function call: '{node.func.id}'")
        if not node.args:
            raise UnsafeExpressionError(f"Function '{node.func.id}' requires arguments")
        args = [_eval_node(arg, variables) for arg in node.args]
        return float(fn(*args))

    raise UnsafeExpressionError(f"Disallowed AST node: {type(node).__name__}")


def evaluate_math_expr(
    expression: str,
    variables: Mapping[str, float] | None = None,
) -> float:
    """Safely parse and evaluate a deterministic arithmetic expression via AST."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise UnsafeExpressionError(f"Invalid math expression syntax: {exc}") from exc
    return _eval_node(tree, variables or {})


def verify_ratio(
    numerator: float,
    denominator: float,
    claimed_pct: float,
    tolerance_pct: float = 0.5,
) -> MathProof:
    """Verify percentage ratio ``(numerator / denominator) * 100`` in the sandbox."""
    if denominator == 0.0:
        return MathProof(
            expression="(numerator / denominator) * 100",
            inputs={"numerator": float(numerator), "denominator": float(denominator)},
            computed_value=0.0,
            expected_value=float(claimed_pct),
            residual=None,
            passed=False,
        )
    vars_map = {"numerator": float(numerator), "denominator": float(denominator)}
    expr = "(numerator / denominator) * 100"
    computed = evaluate_math_expr(expr, vars_map)
    residual = evaluate_math_expr(
        "abs(computed - claimed)",
        {"computed": computed, "claimed": float(claimed_pct)},
    )
    return MathProof(
        expression=expr,
        inputs=vars_map,
        computed_value=round(computed, 6),
        expected_value=float(claimed_pct),
        residual=round(residual, 6),
        passed=residual <= tolerance_pct,
    )


def verify_yoy_growth(
    current: float,
    prior: float,
    claimed_pct: float,
    tolerance_pct: float = 0.5,
) -> MathProof:
    """Verify YoY percentage change ``((current - prior) / abs(prior)) * 100``."""
    if prior == 0.0:
        return MathProof(
            expression="((current - prior) / abs(prior)) * 100",
            inputs={"current": float(current), "prior": float(prior)},
            computed_value=0.0,
            expected_value=float(claimed_pct),
            residual=None,
            passed=False,
        )
    vars_map = {"current": float(current), "prior": float(prior)}
    expr = "((current - prior) / abs(prior)) * 100"
    computed = evaluate_math_expr(expr, vars_map)
    residual = evaluate_math_expr(
        "abs(computed - claimed)",
        {"computed": computed, "claimed": float(claimed_pct)},
    )
    return MathProof(
        expression=expr,
        inputs=vars_map,
        computed_value=round(computed, 6),
        expected_value=float(claimed_pct),
        residual=round(residual, 6),
        passed=residual <= tolerance_pct,
    )


def verify_free_cash_flow(
    operating_cf: float,
    capex: float,
    claimed_fcf: float,
    tolerance_rel: float = 0.01,
) -> MathProof:
    """Verify Free Cash Flow ``operating_cf - abs(capex)`` in the AST sandbox."""
    vars_map = {"operating_cf": float(operating_cf), "capex": float(capex)}
    expr = "operating_cf - abs(capex)"
    computed = evaluate_math_expr(expr, vars_map)
    residual = evaluate_math_expr(
        "abs(computed - claimed)",
        {"computed": computed, "claimed": float(claimed_fcf)},
    )
    denom = max(abs(computed), abs(float(claimed_fcf)), 1e-9)
    rel = residual / denom
    return MathProof(
        expression=expr,
        inputs=vars_map,
        computed_value=round(computed, 6),
        expected_value=float(claimed_fcf),
        residual=round(residual, 6),
        passed=rel <= tolerance_rel or residual <= 1e-6,
    )


def verify_non_gaap_bridge(
    gaap_base: float,
    adjustments: dict[str, float],
    claimed_non_gaap: float,
    denominator: float | None = None,
    tolerance_rel: float = 0.01,
) -> MathProof:
    """Verify Non-GAAP dollar or margin bridge via safe AST arithmetic."""
    inputs: dict[str, float] = {"gaap_base": float(gaap_base)}
    term_names: list[str] = ["gaap_base"]

    for idx, (raw_name, val) in enumerate(adjustments.items()):
        clean = re.sub(r"[^0-9A-Za-z_]", "_", raw_name).strip("_") or f"adj_{idx}"
        if clean[0].isdigit():
            clean = f"adj_{clean}"
        if clean in inputs:
            clean = f"{clean}_{idx}"
        inputs[clean] = float(val)
        term_names.append(clean)

    dollar_expr = " + ".join(term_names)
    if denominator is not None:
        if denominator == 0.0:
            return MathProof(
                expression=f"(({dollar_expr}) / denominator) * 100",
                inputs={**inputs, "denominator": 0.0},
                computed_value=0.0,
                expected_value=float(claimed_non_gaap),
                residual=None,
                passed=False,
            )
        inputs["denominator"] = float(denominator)
        expr = f"(({dollar_expr}) / denominator) * 100"
    else:
        expr = dollar_expr

    computed = evaluate_math_expr(expr, inputs)
    residual = evaluate_math_expr(
        "abs(computed - claimed)",
        {"computed": computed, "claimed": float(claimed_non_gaap)},
    )
    if denominator is not None:
        passed = residual <= max(0.5, abs(float(claimed_non_gaap)) * tolerance_rel)
    else:
        denom = max(abs(computed), abs(float(claimed_non_gaap)), 1e-9)
        passed = (residual / denom) <= tolerance_rel or residual <= 1e-6

    return MathProof(
        expression=expr,
        inputs=inputs,
        computed_value=round(computed, 6),
        expected_value=float(claimed_non_gaap),
        residual=round(residual, 6),
        passed=passed,
    )


def _infer_decimal_places(raw_text: str, claimed_val: float, scale_mult: float) -> int:
    """Infer decimal precision printed on slide text near the scalar number."""
    target_scaled = claimed_val / scale_mult if scale_mult > 0 else claimed_val
    matches = list(_DECIMAL_RE.finditer(raw_text))
    if not matches:
        return 0
    best_decimals = 0
    best_dist = float("inf")
    for m in matches:
        num_str = m.group(0).replace(",", "")
        try:
            parsed = float(num_str)
        except ValueError:
            continue
        dist = min(abs(abs(parsed) - abs(target_scaled)), abs(abs(parsed) - abs(claimed_val)))
        if dist < best_dist:
            best_dist = dist
            best_decimals = len(m.group(1)) if m.group(1) else 0
    return best_decimals


def check_display_rounding(
    claimed_val: float,
    actual_val: float,
    raw_text: str,
    scale: str = "ONE",
) -> tuple[Literal["VERIFIED_MATCH", "BENIGN_ROUNDING", "MISMATCH"], MathProof]:
    """Classify exact match vs benign display rounding (half-ULP) vs material mismatch."""
    c_val = float(claimed_val)
    a_val = float(actual_val)
    residual = evaluate_math_expr("abs(claimed - actual)", {"claimed": c_val, "actual": a_val})
    scale_mult = _SCALE_MULTIPLIER.get(scale.strip().upper(), 1.0)
    decimals = _infer_decimal_places(raw_text, c_val, scale_mult)
    half_ulp = 0.5 * (10.0**-decimals) * scale_mult

    if a_val == 0.0:
        exact = residual <= 1e-6
        proof = MathProof(
            expression="abs(claimed - actual)",
            inputs={"claimed": c_val, "actual": a_val, "half_ulp": half_ulp},
            computed_value=round(c_val, 6),
            expected_value=round(a_val, 6),
            residual=round(residual, 6),
            passed=exact,
        )
        return ("VERIFIED_MATCH" if exact else "MISMATCH"), proof

    rel_diff = residual / abs(a_val)
    proof = MathProof(
        expression="abs(claimed - actual) / abs(actual)",
        inputs={"claimed": c_val, "actual": a_val, "half_ulp": half_ulp, "rel_diff": round(rel_diff, 8)},
        computed_value=round(c_val, 6),
        expected_value=round(a_val, 6),
        residual=round(residual, 6),
        passed=False,
    )

    if residual <= max(1e-6, 1e-5 * abs(a_val)):
        proof.passed = True
        return "VERIFIED_MATCH", proof

    # Coarse display rounding (e.g. $115.8B vs $115,844M or $1.5B vs $1,466M)
    max_coarse_rel = 0.05 if scale.strip().upper() == "BILLION" else 0.01
    if (
        scale_mult >= 1e6
        and residual <= half_ulp + max(1.0, 1e-6 * scale_mult)
        and rel_diff <= max_coarse_rel
    ):
        proof.passed = True
        return "BENIGN_ROUNDING", proof

    if residual <= half_ulp + 1e-6 and rel_diff <= 0.01:
        proof.passed = True
        return "BENIGN_ROUNDING", proof

    if rel_diff <= 0.0015:
        proof.passed = True
        return "VERIFIED_MATCH", proof

    return "MISMATCH", proof
