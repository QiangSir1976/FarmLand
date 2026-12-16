# -*- coding: utf-8 -*-
"""拖拉机轮距和田垄尺寸。两边共同使用，避免垄宽和轮距对不上。

田垄顶面宽度等于左右轮距（同一根轴上左右轮心的距离）。
相邻两条田垄顶边之间的空档等于轮宽的 1.5 倍。
"""

WHEEL_WIDTH = 0.32
TRACK = 1.64
RIDGE_WIDTH = TRACK
RIDGE_GAP = 1.5 * WHEEL_WIDTH
ROW_PITCH = RIDGE_WIDTH + RIDGE_GAP
RIDGE_HEIGHT = 0.08
RIDGE_SLOPE = 0.04
WHEAT_HEIGHT = 1.02
STUBBLE_HEIGHT = 0.14
# 锚点高程仍是 0。其余高程按 DEM 的形状放大，河沟和坡地才看得出。
RELIEF_GAIN = 4.0
# 西侧麦田起步，绕过树冠和池塘，收到河边再掉头。
WORK_KS = (1, 2, 3, 4)
WORK_X0 = -476.0
WORK_X1 = 126.0
HARVEST_MPS = 3.6


def work_ys():
    return tuple(ROW_PITCH * k for k in WORK_KS)
