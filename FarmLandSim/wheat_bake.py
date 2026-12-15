# -*- coding: utf-8 -*-
"""按轮距铺田垄，并生成近处麦丛和远处麦穗卡片。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import shapefile
from PIL import Image, ImageDraw
from shapely.geometry import LineString, shape

from farm_layout import (
    RIDGE_HEIGHT,
    RIDGE_SLOPE,
    RIDGE_WIDTH,
    ROW_PITCH,
    WHEAT_HEIGHT,
    WORK_X0,
    WORK_X1,
    work_ys,
)

GIS = Path(__file__).resolve().parent.parent / "GIS Data"
CROP_X = 484.0
MIN_SEGMENT_M = 8.0
CARD_ALONG = 0.8
LONG_STEP = 2.0
LONG_OFFSETS = (-0.46, 0.0, 0.46)
TILE_M = 0.5
PLANT_ALONG = 0.2
PLANT_ACROSS = np.linspace(-0.52, 0.52, 6)
NEAR_PITCHES = 2
WINDOW_M = 150.0


def _iter_lines(geom):
    if geom.is_empty:
        return
    kind = geom.geom_type
    if kind == "LineString":
        yield geom
    elif kind in ("MultiLineString", "GeometryCollection"):
        for part in geom.geoms:
            yield from _iter_lines(part)


def _load_crop():
    reader = shapefile.Reader(str(GIS / "crop_area"), encoding="utf-8")
    geoms = [shape(shp.__geo_interface__) for shp in reader.shapes()]
    reader.close()
    crop = geoms[0]
    for geom in geoms[1:]:
        crop = crop.union(geom)
    return crop


def _row_centers():
    count = int(np.floor(392.0 / ROW_PITCH))
    return np.arange(-count, count + 1, dtype=np.float64) * ROW_PITCH


def _segments(crop):
    rows = []
    for y in _row_centers():
        clipped = LineString([(-CROP_X, float(y)), (CROP_X, float(y))]).intersection(crop)
        parts = []
        for seg in _iter_lines(clipped):
            if seg.length < MIN_SEGMENT_M:
                continue
            xs = [pt[0] for pt in seg.coords]
            parts.append((float(min(xs)), float(max(xs))))
        parts.sort()
        for x0, x1 in parts:
            rows.append((float(y), x0, x1))
    return rows


def _choose_drive(rows):
    west = [row for row in rows if abs(row[0]) < 1e-6 and (row[1] + row[2]) * 0.5 < 0.0]
    if not west:
        raise RuntimeError("锚点所在麦垄没有西侧可收割的一段")
    _y, xa, xb = max(west, key=lambda row: row[2] - row[1])
    window = min(WINDOW_M, max(40.0, xb - xa - 16.0))
    room = xb - xa - window
    if room > 80.0:
        start = xa + min(80.0, room * 0.45)
    else:
        start = xa + max(4.0, room * 0.5)
    return 0.0, float(start), float(start + window)


def _stations(x0, x1, step):
    count = max(2, int(np.ceil((x1 - x0) / step)) + 1)
    return np.linspace(x0, x1, count)


def _world_uv(x, y):
    return np.column_stack([(np.asarray(x) + 500.0) / 1000.0, (np.asarray(y) + 400.0) / 800.0]).astype(np.float32)


def _quads(p00, p10, p11, p01, uv00, uv10, uv11, uv01):
    count = len(p00)
    pts = np.empty((count, 4, 3), np.float32)
    uvs = np.empty((count, 4, 2), np.float32)
    pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3] = p00, p10, p11, p01
    uvs[:, 0], uvs[:, 1], uvs[:, 2], uvs[:, 3] = uv00, uv10, uv11, uv01
    faces = np.arange(count * 4, dtype=np.int32).reshape(count, 4)
    return pts.reshape(-1, 3), faces, uvs.reshape(-1, 2)


def _cat(parts):
    parts = [part for part in parts if part is not None and len(part[0])]
    if not parts:
        empty_pts = np.zeros((0, 3), np.float32)
        empty_uv = np.zeros((0, 2), np.float32)
        return empty_pts, np.zeros((0, 4), np.int32), empty_uv
    pts = []
    faces = []
    uvs = []
    base = 0
    for block_pts, block_faces, block_uv in parts:
        pts.append(block_pts)
        uvs.append(block_uv)
        faces.append(block_faces + base)
        base += len(block_pts)
    return np.concatenate(pts), np.concatenate(faces), np.concatenate(uvs)


def _is_work_row(y):
    return any(abs(y - wy) < 0.2 for wy in work_ys())


def _skip_spans(y, x0, x1, drive_y, cut0, cut1):
    del drive_y, cut0, cut1
    if not _is_work_row(y) or x1 <= WORK_X0 or x0 >= WORK_X1:
        return [(x0, x1)] if x1 - x0 > 1.5 else []
    spans = []
    if x0 < WORK_X0 - 0.5:
        spans.append((x0, min(x1, WORK_X0)))
    if x1 > WORK_X1 + 0.5:
        spans.append((max(x0, WORK_X1), x1))
    return [(a, b) for a, b in spans if b - a > 1.5]


def _ridge(sample, y, x0, x1):
    xs = _stations(x0, x1, LONG_STEP)
    zs = sample(xs, np.full(xs.shape, y)).astype(np.float32)
    half = RIDGE_WIDTH * 0.5
    yb0 = np.full(len(xs) - 1, y - half - RIDGE_SLOPE, np.float32)
    yt0 = np.full(len(xs) - 1, y - half, np.float32)
    yt1 = np.full(len(xs) - 1, y + half, np.float32)
    yb1 = np.full(len(xs) - 1, y + half + RIDGE_SLOPE, np.float32)
    z0 = zs[:-1]
    z1 = zs[1:]
    x0s, x1s = xs[:-1], xs[1:]
    top = RIDGE_HEIGHT

    def xyz(x, yy, z, lift=0.0):
        return np.column_stack([x, yy, z + lift]).astype(np.float32)

    def uv_pair(x, yy):
        uv = _world_uv(x, yy)
        return uv, uv

    left = _quads(
        xyz(x0s, yb0, z0),
        xyz(x1s, yb0, z1),
        xyz(x1s, yt0, z1, top),
        xyz(x0s, yt0, z0, top),
        *_expand_uv(x0s, yb0, x1s, yt0),
    )
    crown = _quads(
        xyz(x0s, yt0, z0, top),
        xyz(x1s, yt0, z1, top),
        xyz(x1s, yt1, z1, top),
        xyz(x0s, yt1, z0, top),
        *_expand_uv(x0s, yt0, x1s, yt1),
    )
    right = _quads(
        xyz(x0s, yt1, z0, top),
        xyz(x1s, yt1, z1, top),
        xyz(x1s, yb1, z1),
        xyz(x0s, yb1, z0),
        *_expand_uv(x0s, yt1, x1s, yb1),
    )
    return _cat([left, crown, right])


def _expand_uv(x0s, y0, x1s, y1):
    uv00 = _world_uv(x0s, y0)
    uv10 = _world_uv(x1s, y0)
    uv11 = _world_uv(x1s, y1)
    uv01 = _world_uv(x0s, y1)
    return uv00, uv10, uv11, uv01


def _cross_cards(sample, y, x0, x1, height):
    mids = np.arange(x0 + CARD_ALONG * 0.5, x1, CARD_ALONG, dtype=np.float64)
    if len(mids) == 0:
        return None
    zs = sample(mids, np.full(mids.shape, y)).astype(np.float32) + RIDGE_HEIGHT + 0.015
    scale = (0.94 + 0.08 * np.sin(mids * 2.3 + y)).astype(np.float32)
    half = 0.58
    n = len(mids)
    y0 = np.full(n, y - half, np.float32)
    y1 = np.full(n, y + half, np.float32)
    z1 = zs + height * scale
    p00 = np.column_stack([mids, y0, zs]).astype(np.float32)
    p10 = np.column_stack([mids, y1, zs]).astype(np.float32)
    p11 = np.column_stack([mids, y1, z1]).astype(np.float32)
    p01 = np.column_stack([mids, y0, z1]).astype(np.float32)
    uv00 = np.tile(np.array([0.0, 0.0], np.float32), (n, 1))
    uv10 = np.tile(np.array([1.0, 0.0], np.float32), (n, 1))
    uv11 = np.tile(np.array([1.0, 1.0], np.float32), (n, 1))
    uv01 = np.tile(np.array([0.0, 1.0], np.float32), (n, 1))
    return _quads(p00, p10, p11, p01, uv00, uv10, uv11, uv01)


def _long_cards(sample, y, x0, x1, height):
    xs = _stations(x0, x1, LONG_STEP)
    zs = sample(xs, np.full(xs.shape, y)).astype(np.float32) + RIDGE_HEIGHT + 0.02
    wave = (0.96 + 0.06 * np.sin(xs * 1.7 + y)).astype(np.float32)
    tops = zs + height * wave
    blocks = []
    x0s, x1s = xs[:-1], xs[1:]
    for offset in LONG_OFFSETS:
        yy = np.full(len(x0s), y + offset, np.float32)
        p00 = np.column_stack([x0s, yy, zs[:-1]]).astype(np.float32)
        p10 = np.column_stack([x1s, yy, zs[1:]]).astype(np.float32)
        p11 = np.column_stack([x1s, yy, tops[1:]]).astype(np.float32)
        p01 = np.column_stack([x0s, yy, tops[:-1]]).astype(np.float32)
        u0 = (x0s / TILE_M).astype(np.float32)
        u1 = (x1s / TILE_M).astype(np.float32)
        z = np.zeros(len(x0s), np.float32)
        one = np.ones(len(x0s), np.float32)
        blocks.append(
            _quads(
                p00,
                p10,
                p11,
                p01,
                np.column_stack([u0, z]),
                np.column_stack([u1, z]),
                np.column_stack([u1, one]),
                np.column_stack([u0, one]),
            )
        )
    return _cat(blocks)


def _plants(sample, rows, drive_y, cut0, cut1, rng):
    del drive_y, cut0, cut1
    positions = []
    cut_positions = []
    for y, x0, x1 in rows:
        if not _is_work_row(y):
            continue
        a = max(x0, WORK_X0 - 4.0)
        b = min(x1, WORK_X1 + 4.0)
        if b - a < 2.0:
            continue
        xs = np.arange(a + 0.08, b, PLANT_ALONG)
        if len(xs) == 0:
            continue
        xx, offsets = np.meshgrid(xs, PLANT_ACROSS, indexing="ij")
        xx = xx.ravel()
        yy = (y + offsets.ravel()).astype(np.float64)
        xx = xx + rng.uniform(-0.035, 0.035, xx.shape)
        yy = yy + rng.uniform(-0.02, 0.02, yy.shape)
        zz = sample(xx, yy).astype(np.float32) + RIDGE_HEIGHT
        block = np.column_stack([xx, yy, zz]).astype(np.float32)
        mask = (xx >= WORK_X0) & (xx <= WORK_X1)
        if np.any(mask):
            cut_positions.append(block[mask])
        if np.any(~mask):
            positions.append(block[~mask])

    def _pack(blocks, sort_x):
        if not blocks:
            return (
                np.zeros((0, 3), np.float32),
                np.zeros(0, np.float32),
                np.zeros((0, 3), np.float32),
            )
        pos = np.concatenate(blocks)
        if sort_x:
            pos = pos[np.argsort(pos[:, 0])]
        yaw = rng.uniform(-0.7, 0.7, len(pos)).astype(np.float32)
        scale = np.empty((len(pos), 3), np.float32)
        scale[:, 0] = rng.uniform(0.88, 1.08, len(pos))
        scale[:, 1] = scale[:, 0]
        scale[:, 2] = rng.uniform(0.84, 1.16, len(pos))
        return pos, yaw, scale

    return _pack(positions, False), _pack(cut_positions, True)


def _stem_color(rng):
    return (
        int(rng.integers(245, 256)),
        int(rng.integers(206, 228)),
        int(rng.integers(24, 48)),
        255,
    )


def _draw_culm(draw, x, base, height, lean, rng, stubble=False):
    segs = 9
    reach = height * (0.2 if stubble else 1.0)
    spine = []
    for i in range(segs + 1):
        t = i / segs
        if stubble and t > 0.28:
            break
        yy = base - reach * t
        xx = x + lean * t * t + 8.0 * np.sin(t * 2.6 + lean)
        spine.append((float(xx), float(yy)))
    color = _stem_color(rng)
    shade = (255, max(color[1] - 10, 196), max(color[2] - 6, 20), 255)
    for i in range(len(spine) - 1):
        width = max(4, int(18 * (1.0 - 0.55 * i / segs)))
        draw.line([spine[i], spine[i + 1]], fill=shade, width=width + 2)
        draw.line([spine[i], spine[i + 1]], fill=color, width=width)
    tip = spine[-1]
    if stubble:
        draw.line([(tip[0] - 5, tip[1]), (tip[0] + 5, tip[1])], fill=shade, width=3)
        return
    for t_leaf, side in ((0.34, -1), (0.52, 1), (0.66, -1)):
        index = min(int(t_leaf * segs), len(spine) - 1)
        ox, oy = spine[index]
        leaf = [
            (ox, oy),
            (ox + side * rng.uniform(36, 64), oy - rng.uniform(40, 78)),
            (ox + side * rng.uniform(10, 22), oy - rng.uniform(12, 26)),
        ]
        draw.polygon(leaf, fill=(255, 220, 48, 235))
        draw.line(leaf[:2], fill=(255, 196, 24, 255), width=1)
    ear_h = height * rng.uniform(0.16, 0.22)
    ear_w = rng.uniform(16, 24)
    bend = lean * 0.35
    ear = [
        (tip[0] - 2, tip[1] + 6),
        (tip[0] - ear_w + bend, tip[1] - ear_h * 0.38),
        (tip[0] + bend * 0.4 - 2, tip[1] - ear_h),
        (tip[0] + bend * 0.4 + 3, tip[1] - ear_h),
        (tip[0] + ear_w * 0.55 + bend, tip[1] - ear_h * 0.42),
    ]
    draw.polygon(ear, fill=(255, 230, 56, 255))
    draw.line([ear[2], ear[3], (tip[0], tip[1])], fill=(255, 208, 32, 255), width=2)
    for k in range(7):
        gy = tip[1] - ear_h * (0.12 + 0.11 * k)
        gx = tip[0] + bend * 0.25
        draw.ellipse((gx - 4.5, gy - 3.2, gx + 4.5, gy + 3.2), fill=(255, 222, 40, 255))
    for k in range(9):
        gy = tip[1] - ear_h * (0.15 + 0.09 * k)
        spread = 8 + k * 3.2
        rise = 26 + k * 5
        draw.line([(tip[0], gy), (tip[0] - spread, gy - rise)], fill=(255, 236, 96, 230), width=1)
        draw.line([(tip[0], gy), (tip[0] + spread * 0.55, gy - rise * 0.8)], fill=(255, 228, 72, 220), width=1)


def _paint_card(path: Path, stubble: bool) -> None:
    width, height = (1024, 640) if stubble else (1024, 2048)
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    rng = np.random.default_rng(19 if stubble else 1976)
    count = 28 if stubble else 22
    for copy in (-1, 0, 1):
        for index in range(count):
            x = (index + 0.5) * width / count + float(rng.uniform(-16, 16)) + copy * width
            if x < -40 or x > width + 40:
                continue
            culm_h = float(rng.uniform(0.55, 0.78) * height) if stubble else float(rng.uniform(0.72, 0.98) * height)
            lean = float(rng.uniform(-46, 46))
            _draw_culm(draw, x, height - 2, culm_h, lean, rng, stubble=stubble)
    # 透明像素也写成亮黄，远处缩小采样时不会混进黑色变成褐色。
    pixels = np.array(image)
    pixels[..., 0] = 255
    pixels[..., 1] = np.where(pixels[..., 3] > 0, pixels[..., 1], 214)
    pixels[..., 2] = np.where(pixels[..., 3] > 0, np.minimum(pixels[..., 2], 72), 32)
    image = Image.fromarray(pixels, "RGBA")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def bake(sample, cache: Path):
    crop = _load_crop()
    rows = _segments(crop)
    drive_y, drive_x0, drive_x1 = _choose_drive(rows)
    ridges = []
    cards = []
    harvest_cards = []
    for y, x0, x1 in rows:
        ridges.append(_ridge(sample, y, x0, x1))
        for a, b in _skip_spans(y, x0, x1, drive_y, drive_x0, drive_x1):
            cards.append(_cross_cards(sample, y, a, b, WHEAT_HEIGHT))
            cards.append(_long_cards(sample, y, a, b, WHEAT_HEIGHT))
        if _is_work_row(y):
            a = max(x0, WORK_X0)
            b = min(x1, WORK_X1)
            if b - a > 2.0:
                harvest_cards.append(_cross_cards(sample, y, a, b, WHEAT_HEIGHT))
                harvest_cards.append(_long_cards(sample, y, a, b, WHEAT_HEIGHT))
    work_bounds = []
    for wy in work_ys():
        parts = [(a, b) for y, a, b in rows if abs(y - wy) < 0.2 and b > WORK_X0 and a < WORK_X1]
        if parts:
            x0 = max(min(a for a, _b in parts), WORK_X0)
            x1 = min(max(b for _a, b in parts), WORK_X1)
        else:
            x0, x1 = WORK_X0, WORK_X1
        work_bounds.append((wy, x0, x1))
    (plant_pos, plant_yaw, plant_scale), (cut_pos, cut_yaw, cut_scale) = _plants(
        sample, rows, drive_y, drive_x0, drive_x1, np.random.default_rng(1976)
    )
    ridge_pts, ridge_idx, ridge_uv = _cat(ridges)
    card_pts, card_idx, card_uv = _cat(cards)
    harvest_pts, harvest_idx, harvest_uv = _cat(harvest_cards)
    _paint_card(cache / "wheat_card.png", False)
    _paint_card(cache / "stubble_card.png", True)
    print(
        f"ridges {len(rows)} pitch {ROW_PITCH:.2f} m, "
        f"cards {len(card_pts)} verts, plants {len(plant_pos)} standing + {len(cut_pos)} to cut, "
        f"drive x {drive_x0:.1f} -> {drive_x1:.1f}",
        flush=True,
    )
    return {
        "ridge_pts": ridge_pts,
        "ridge_idx": ridge_idx,
        "ridge_uv": ridge_uv,
        "card_pts": card_pts,
        "card_idx": card_idx,
        "card_uv": card_uv,
        "harvest_card_pts": harvest_pts,
        "harvest_card_idx": harvest_idx,
        "harvest_card_uv": harvest_uv,
        "plant_pos": plant_pos,
        "plant_yaw": plant_yaw,
        "plant_scale": plant_scale,
        "cut_pos": cut_pos,
        "cut_yaw": cut_yaw,
        "cut_scale": cut_scale,
        "drive_y": np.float32(drive_y),
        "drive_x0": np.float32(drive_x0),
        "drive_x1": np.float32(drive_x1),
        "work_bounds": np.asarray(work_bounds, dtype=np.float32),
    }
