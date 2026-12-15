# -*- coding: utf-8 -*-
"""沿垄行驶时的横向绕行。不依赖 Isaac，便于单独核对轨迹。"""

import math

TREE_PAD = 2.3
TREE_LEAD = 4.2
TREE_BLEND = 18.0
POND_X0 = -226.0
POND_X1 = -154.0
POND_Y = 12.8
POND_LEAD = 8.0
POND_BLEND = 26.0
LATERAL_MPS = 3.4


def _cosine(dist, inner, outer):
    if dist <= inner:
        return 1.0
    if dist >= outer:
        return 0.0
    phase = (dist - inner) / (outer - inner)
    return 0.5 * (1.0 + math.cos(math.pi * phase))


def bypass_offset(x, row_y, trees):
    """返回相对垄中心的横向偏移（米，北为正）和原因。"""
    tree_off = 0.0
    for tx, ty, crown in trees:
        need = float(crown) + TREE_PAD
        gap = abs(row_y - ty)
        if gap >= need:
            continue
        dist = abs(x - float(tx))
        inner = float(crown) + TREE_LEAD
        weight = _cosine(dist, inner, inner + TREE_BLEND)
        if weight <= 0.0:
            continue
        side = 1.0 if row_y >= ty else -1.0
        cand = side * (need - gap) * weight
        if abs(cand) > abs(tree_off):
            tree_off = cand
    pond_off = 0.0
    if row_y < POND_Y:
        if x < POND_X0:
            dist = POND_X0 - x
        elif x > POND_X1:
            dist = x - POND_X1
        else:
            dist = 0.0
        weight = _cosine(dist, POND_LEAD, POND_LEAD + POND_BLEND)
        pond_off = (POND_Y - row_y) * weight
    if abs(pond_off) >= abs(tree_off) and pond_off != 0.0:
        return pond_off, "pond"
    if tree_off != 0.0:
        return tree_off, "tree"
    return 0.0, None
