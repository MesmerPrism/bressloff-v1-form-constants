"""Certified translated triangular-lattice disk counts for Figure 38.

The shift is represented by (u, v) in the half-open fundamental
parallelogram [0, 1)^2, with quadratic lattice norm Q(x, y)=x^2-xy+y^2.
For a closed disk, every cell is included when its exact rational minimum
of Q over the closed cell is at most (R/q)^2.  Thus boundary shifts and
boundary lattice points are covered conservatively.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

Q_NUM, Q_DEN = 2509, 2500  # 1.0036 exactly
RADIUS_SET = (20, 29)


def _q(x: int, y: int) -> int:
    return x * x - x * y + y * y


def _minimum_cell_num(i: int, j: int, ax: int, bx: int, ay: int, by: int,
                      cells: int) -> int:
    """Return 4 n^2 times min Q(i+u,j+v), using integer arithmetic."""
    x0, x1 = i * cells + ax, i * cells + bx
    y0, y1 = j * cells + ay, j * cells + by
    values = [4 * _q(x, y) for x in (x0, x1) for y in (y0, y1)]
    # On x=x0/x1, the stationary y is x/2; likewise x=y/2 on horizontal edges.
    for x in (x0, x1):
        y2 = x
        if 2 * y0 <= y2 <= 2 * y1:
            values.append(4 * _q(x, y2 // 2) if y2 % 2 == 0
                          else _q(2 * x, y2))
    for y in (y0, y1):
        x2 = y
        if 2 * x0 <= x2 <= 2 * x1:
            values.append(4 * _q(x2 // 2, y) if x2 % 2 == 0
                          else _q(x2, 2 * y))
    if x0 <= 0 <= x1 and y0 <= 0 <= y1:
        values.append(0)
    # Values are represented with denominator 4*cells^2.
    return min(values)


def _inside_cell(i: int, j: int, ax: int, bx: int, ay: int, by: int,
                 cells: int, radius: int) -> bool:
    minimum4 = _minimum_cell_num(i, j, ax, bx, ay, by, cells)
    # minimum4/(4*cells^2) <= radius^2/(Q_NUM/Q_DEN)^2.
    return (minimum4 * Q_NUM * Q_NUM <=
            4 * cells * cells * radius * radius * Q_DEN * Q_DEN)


def _threshold_num(radius: int, cells: int) -> int:
    """Numerator-side threshold for values represented over 4*cells^2."""
    return 4 * cells * cells * radius * radius * Q_DEN * Q_DEN


def _maximum_cell_num(i: int, j: int, ax: int, bx: int, ay: int, by: int,
                      cells: int) -> int:
    """Return 4*cells^2 times the maximum Q on a cell."""
    x0, x1 = i * cells + ax, i * cells + bx
    y0, y1 = j * cells + ay, j * cells + by
    return max(4 * _q(x, y) for x in (x0, x1) for y in (y0, y1))


def disk_count_at_shift(radius: int, shift_num: tuple[int, int], cells: int,
                        strict: bool = True) -> int:
    """Count one disk at one rational shift, with an explicit boundary rule."""
    if radius not in RADIUS_SET or cells < 1:
        raise ValueError("invalid radius or shift denominator")
    u, v = shift_num
    if not (0 <= u <= cells and 0 <= v <= cells):
        raise ValueError("shift must lie in the fundamental domain")
    threshold = radius * radius * cells * cells * Q_DEN * Q_DEN
    indices = _index_range(radius)
    return sum(
        (lambda value: value * Q_NUM * Q_NUM < threshold if strict
         else value * Q_NUM * Q_NUM <= threshold)(
            _q(i * cells + u, j * cells + v))
        for i in indices for j in indices)


def joint_count(shift_num: tuple[int, int], cells: int,
                strict: bool = True) -> dict[int, int]:
    """Return both disk counts at the same rational shift."""
    return {radius: disk_count_at_shift(radius, shift_num, cells, strict)
            for radius in RADIUS_SET}


def _count_points_at_shift(points: list[tuple[int, int]], shift_num: tuple[int, int],
                           cells: int, radius: int, strict: bool) -> int:
    threshold = radius * radius * cells * cells * Q_DEN * Q_DEN
    u, v = shift_num
    return sum(
        _q(i * cells + u, j * cells + v) * Q_NUM * Q_NUM < threshold
        if strict else
        _q(i * cells + u, j * cells + v) * Q_NUM * Q_NUM <= threshold
        for i, j in points)


def _classify(points: list[tuple[int, int]], radius: int, ax: int, bx: int,
              ay: int, by: int, cells: int) -> tuple[list[tuple[int, int]],
                                                      list[tuple[int, int]]]:
    """Split points into always-inside and boundary-straddling points."""
    threshold = _threshold_num(radius, cells)
    inside, straddling = [], []
    for i, j in points:
        minimum = _minimum_cell_num(i, j, ax, bx, ay, by, cells)
        if minimum * Q_NUM * Q_NUM > threshold:
            continue
        maximum = _maximum_cell_num(i, j, ax, bx, ay, by, cells)
        if maximum * Q_NUM * Q_NUM <= threshold:
            inside.append((i, j))
        else:
            straddling.append((i, j))
    return inside, straddling


def joint_branch_bound(max_depth: int = 16) -> dict:
    """Bound the joint count by dyadic subdivision of the shift domain.

    Closed-disk counts supply the upper bound.  A strict common cell-center
    count supplies the incumbent, so equality at a disk boundary is never
    reported as a strict witness.
    """
    if max_depth < 0 or max_depth > 16:
        raise ValueError("max_depth must be between 0 and 16")
    root = []
    for radius in RADIUS_SET:
        root.append([(i, j) for i in _index_range(radius)
                     for j in _index_range(radius)])
    stable = [_classify(root[k], radius, 0, 1, 0, 1, 1)[0]
              for k, radius in enumerate(RADIUS_SET)]
    boundary = [_classify(root[k], radius, 0, 1, 0, 1, 1)[1]
                for k, radius in enumerate(RADIUS_SET)]
    witness_shift = (0, 0, 1)
    witness_counts = joint_count((0, 0), 1, strict=True)
    best = sum(witness_counts.values())
    stack = [(0, 0, 0, stable, boundary)]
    visited = 0
    unresolved = 0
    unresolved_upper = best
    max_queue = 1
    while stack:
        depth, ax, ay, stable_now, boundary_now = stack.pop()
        visited += 1
        upper = sum(len(stable_now[k]) + len(boundary_now[k])
                    for k in range(2))
        if upper <= best:
            continue
        denom = 1 << depth
        center = (2 * ax + 1, 2 * ay + 1)
        center_counts = {
            radius: _count_points_at_shift(
                stable_now[k] + boundary_now[k], center, 2 * denom,
                radius, strict=True)
            for k, radius in enumerate(RADIUS_SET)
        }
        center_total = sum(center_counts.values())
        if center_total > best:
            best, witness_counts = center_total, center_counts
            witness_shift = (center[0], center[1], 2 * denom)
        if upper <= best:
            continue
        if depth >= max_depth:
            unresolved += 1
            unresolved_upper = max(unresolved_upper, upper)
            continue
        child_denom = 2 * denom
        for da in (0, 1):
            for db in (0, 1):
                ca, cb = 2 * ax + da, 2 * ax + da + 1
                cc, cd = 2 * ay + db, 2 * ay + db + 1
                child_stable, child_boundary = [], []
                child_upper = 0
                for k, radius in enumerate(RADIUS_SET):
                    always, straddle = _classify(
                        boundary_now[k], radius, ca, cb, cc, cd,
                        child_denom)
                    child_stable.append(stable_now[k] + always)
                    child_boundary.append(straddle)
                    child_upper += len(child_stable[-1]) + len(straddle)
                if child_upper > best:
                    stack.append((depth + 1, ca, cc,
                                  child_stable, child_boundary))
        max_queue = max(max_queue, len(stack))
    # A depth-limit cell whose closed upper equals the incumbent cannot contain
    # a larger strict count, so it is resolved for the strict maximum.
    exact = unresolved_upper <= best
    return {
        "joint_upper": best if exact else unresolved_upper,
        "witness_total": best, "witness_counts": witness_counts,
        "witness_shift_over_denominator": list(witness_shift),
        "max_depth": max_depth, "visited_cells": visited,
        "unresolved_cells_at_depth": unresolved,
        "unresolved_closed_upper": unresolved_upper,
        "exact": exact,
        "max_queue": max_queue,
    }


def _index_range(radius: int) -> range:
    # Q(x,y) >= 3/4 max(x^2,y^2), and shifts are in [0,1]^2.
    bound = 2 * radius * Q_DEN // Q_NUM + 5
    return range(-bound, bound + 1)


def triangle_bound(qnum, qden):
    """Independent breadth-first count on the narrow q range used here."""
    if (type(qnum) is not int or type(qden) is not int or qden <= 0
            or qnum*2500 < qden*2509 or qnum*100 > qden*101):
        raise ValueError("use a rational wave number from 1.0036 to 1.01")
    # With cell width 1/D the maximum displacement has lattice norm
    # sqrt(3)/(2D) < 7/(8D). Use the triangle inequality at the center.
    points = [(i,j,r) for i in range(-36,37) for j in range(-36,37) for r in (20,29)]
    from collections import deque
    todo=deque([(0,0,1,0,points)])
    cells, best, witness = 0, 0, None
    while todo:
        a,b,d,fixed,candidates=todo.popleft()
        cells+=1
        border=[]
        center=fixed
        for i,j,r in candidates:
            x,y=2*d*i+2*a+1, 2*d*j+2*b+1
            lhs = 4*qnum**2*((2*x-y)**2+3*y*y)
            target=8*d*r*qden
            center += int(lhs < target**2)
            if lhs < (target-7*qnum)**2:
                fixed+=1
            elif lhs <= (target+7*qnum)**2:
                border.append((i,j,r))
        if center>best:
            best, witness = center, [2*a+1, 2*b+1, 2*d]
        if d>2**22:
            raise AssertionError("unable to confirm the stated bound")
        if fixed+len(border)>best:
            for u in (0,1):
                for v in (0,1):
                    todo.append((2*a+u,2*b+v,2*d,fixed,border))
    a,b,d = witness
    counts = [sum(qnum**2*((i*d+a)**2-(i*d+a)*(j*d+b)+(j*d+b)**2) < (r*qden*d)**2
                  for i in range(-36,37) for j in range(-36,37)) for r in (20,29)]
    if sum(counts) != best:
        raise ArithmeticError("invalid joint witness")
    return dict(q_fraction=[qnum,qden], upper=best, strict_counts=counts,
                witness_shift_over_denominator=witness, cells=cells)


def run(max_depth: int = 16, m_values=(48, 96)) -> dict:
    if not m_values or any(m < 48 or m % 3 for m in m_values):
        raise ValueError("every M must be a multiple of three at least 48")
    from bressloff_angular_rate import Q
    joint = joint_branch_bound(max_depth)
    checks = [triangle_bound(Q_NUM, Q_DEN), triangle_bound(*Q.as_integer_ratio())]
    if joint["exact"] and checks[0]["upper"] != joint["joint_upper"]:
        raise ArithmeticError("independent disk covers disagree")
    return {
        "format": "bressloff-shift-count-v2",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "exact rational cell-cover translated disk count",
        "public_claim_level": "conditional analytic rank bound per shift",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "q_lower": 1.0036,
        "q_exact_fraction": [Q_NUM, Q_DEN],
        "radii": list(RADIUS_SET), "dyadic_max_depth": max_depth,
        "fundamental_shift_domain": "closed cells covering [0,1]^2; identified opposite edges",
        "boundary_convention": "closed disk and closed cells, so equality is included",
        "m_divisible_by_three": list(m_values),
        "joint_proof": joint, "triangle_checks": checks,
        "dimension_limit": joint["joint_upper"],
        "witness_dimension": joint["witness_total"],
        "common_witness_shift_over_denominator": joint["witness_shift_over_denominator"],
        "method": "Dyadic branch-and-bound starts at [0,1]^2. For each disk, only points straddling a cell boundary are passed to children; exact minima and corner maxima classify always-inside, straddling, and outside points. Closed-disk counts bound each joint cell and strict center counts provide the common-shift incumbent.",
        "limits": [
            "Unless exact=true, joint_upper is a depth-limited cell-cover bracket rather than an exact maximum.",
            "The witness is one common rational shift and uses strict disk interiors.",
            "This counts available spatial directions; it does not decide any coupled Schur complement sign.",
            "The angular rank-reduction hypotheses and ideal-continuum interpretation remain conditional.",
        ],
        "reproducible_cli": "python tools/bressloff_shift_count.py --max-depth 16 --m 48 96 --out Figure38-119/shift_count/report.json",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-depth", type=int, default=16)
    parser.add_argument("--m", type=int, nargs="+", default=[48, 96])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.max_depth, tuple(args.m))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
