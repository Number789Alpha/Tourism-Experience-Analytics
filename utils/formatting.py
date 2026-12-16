"""Formatting and safe calculation helpers for Tourism360."""

from __future__ import annotations

from typing import Optional


def fmt_int(val: Optional[float | int]) -> str:
    if val is None:
        return "N/A"
    return f"{int(round(val)):,}"


def fmt_float(val: Optional[float | int], decimals: int = 2) -> str:
    if val is None:
        return "N/A"
    return f"{float(val):,.{decimals}f}"


def fmt_pct(val: Optional[float | int], decimals: int = 2, signed: bool = False) -> str:
    if val is None:
        return "N/A"
    fmt = f"{{:+.{decimals}f}}%" if signed else f"{{:.{decimals}f}}%"
    return fmt.format(float(val))


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    return float(numerator / denominator) if denominator else default
