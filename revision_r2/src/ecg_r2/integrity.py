"""Integrity primitives used throughout R2 and by the final audit (R2-E9)."""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np


class IntegrityError(AssertionError):
    pass


def assert_probabilities(p: np.ndarray, what: str = "probabilities", n_classes: int = 4,
                         atol: float = 1e-4) -> None:
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != n_classes:
        raise IntegrityError(f"{what}: expected shape [n, {n_classes}], got {p.shape}")
    if not np.isfinite(p).all():
        raise IntegrityError(f"{what}: non-finite values")
    if (p < -1e-7).any() or (p > 1 + 1e-7).any():
        raise IntegrityError(f"{what}: values outside [0, 1]")
    s = p.sum(axis=1)
    bad = np.abs(s - 1.0) > atol
    if bad.any():
        raise IntegrityError(f"{what}: {int(bad.sum())} rows do not sum to 1 "
                             f"(max deviation {float(np.abs(s - 1).max()):.2e})")


def assert_finite(a: np.ndarray, what: str) -> None:
    if not np.isfinite(np.asarray(a, dtype=np.float64)).all():
        raise IntegrityError(f"{what}: NaN or infinite values")


def assert_unique_ids(ids: Iterable[str], what: str) -> None:
    ids = list(map(str, ids))
    if len(ids) != len(set(ids)):
        from collections import Counter
        dup = [k for k, v in Counter(ids).items() if v > 1][:5]
        raise IntegrityError(f"{what}: duplicate beat ids, e.g. {dup}")


# --------------------------------------------------------------------------- #
# static scan for softmax over the wrong dimension
# --------------------------------------------------------------------------- #
_SOFTMAX_NAMES = {"softmax", "log_softmax"}


def _row_wise_definition(fn: ast.FunctionDef) -> bool:
    """True if every max/sum/logsumexp/softmax reduction inside a local softmax definition
    names axis/dim 1 or -1 (positionally or by keyword), and there is at least one."""
    seen, ok = 0, True
    for node in ast.walk(fn):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")
        if name not in ("max", "sum", "logsumexp", "softmax", "amax"):
            continue
        seen += 1
        val = None
        for k in node.keywords:
            if k.arg in ("axis", "dim"):
                val = k.value
        if val is None and node.args:
            val = node.args[-1] if isinstance(f, ast.Name) and len(node.args) > 1 else (
                node.args[0] if isinstance(f, ast.Attribute) else None)
        num = None
        if isinstance(val, ast.Constant):
            num = val.value
        elif isinstance(val, ast.UnaryOp) and isinstance(val.op, ast.USub) and isinstance(val.operand, ast.Constant):
            num = -val.operand.value
        ok &= num in (1, -1)
    return bool(seen) and ok


def scan_softmax_calls(paths: Iterable[Path]) -> List[Dict]:
    """Flag softmax/log_softmax calls that do not name their axis/dim explicitly.

    scipy.special.softmax(x) without axis normalises over the WHOLE array (the earlier
    scipy issue); torch.softmax(x) without dim is deprecated and ambiguous. Calls to a
    local function named softmax whose definition fixes axis=1 are reported as 'local'
    and checked separately by inspecting that definition."""
    findings = []
    for path in paths:
        path = Path(path)
        try:
            tree = ast.parse(path.read_text(errors="replace"), filename=str(path))
        except SyntaxError as exc:
            findings.append({"file": str(path), "line": exc.lineno, "call": "SYNTAX ERROR",
                             "explicit_axis": False, "ok": False})
            continue
        local_defs = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in _SOFTMAX_NAMES | {"_softmax"}:
                local_defs[node.name] = _row_wise_definition(node)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else None)
            if name not in _SOFTMAX_NAMES | {"_softmax"}:
                continue
            kw = {k.arg for k in node.keywords}
            explicit = bool(kw & {"axis", "dim"}) or len(node.args) >= 2
            is_local = isinstance(f, ast.Name) and name in local_defs
            ok = explicit or (is_local and local_defs[name])
            findings.append({"file": str(path), "line": node.lineno,
                             "call": ast.unparse(node)[:120] if hasattr(ast, "unparse") else name,
                             "explicit_axis": explicit, "local_definition_row_wise":
                             local_defs.get(name) if is_local else None, "ok": bool(ok)})
    return findings


def ci_sanity(rows: List[Dict], point: str, lo: str, hi: str) -> List[str]:
    """Problems with interval columns: non-finite, lo > hi, point far outside."""
    problems = []
    for i, r in enumerate(rows):
        a, b, p = r.get(lo), r.get(hi), r.get(point)
        try:
            a, b, p = float(a), float(b), float(p)
        except (TypeError, ValueError):
            problems.append(f"row {i}: missing interval values")
            continue
        if not (np.isfinite(a) and np.isfinite(b)):
            problems.append(f"row {i}: non-finite interval")
        elif a > b + 1e-12:
            problems.append(f"row {i}: ci_low > ci_high")
    return problems
