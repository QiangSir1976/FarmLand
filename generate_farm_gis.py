# -*- coding: utf-8 -*-
"""生成 Isaac Sim 6.2 仿真农场用的矢量与影像。

规格：1000 m × 800 m 矩形麦田，平滑不规则起伏，河流、小池塘、零星树木，
作物为即将收割的小麦，地面为正射土壤纹理。坐标系是锚在田块中心的
WGS84 局部横轴墨卡托，X 东、Y 北、Z 上，单位米，锚点地面高程为 0。

重新生成：python generate_farm_gis.py
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import shapefile
from PIL import Image, ImageDraw, ImageFont
from pyproj import CRS, Transformer
from rasterio.crs import CRS as RioCRS
from rasterio.features import rasterize
from rasterio.transform import from_origin
import rasterio
from affine import Affine

# affine 3.0.1 把变换做成了没有 __dict__ 的冻结对象，cached_property 一取值就崩溃。
Affine._astuple = property(
    lambda self: (self.a, self.b, self.c, self.d, self.e, self.f, self.g, self.h, self.i)
)
Affine.determinant = property(lambda self: self.a * self.e - self.b * self.d)
Affine.is_degenerate = property(lambda self: self.determinant == 0.0)
Affine.is_proper = property(lambda self: self.determinant > 0.0)
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from shapely import make_valid
from shapely.geometry import LinearRing, LineString, Point, Polygon, box


def merge_geoms(geoms):
    """逐个合并。当前 shapely 与 numpy 2 的 union_all 不能接收几何列表。"""
    pending = [geom for geom in geoms if geom is not None and not geom.is_empty]
    if not pending:
        return Polygon()
    merged = pending[0]
    for geom in pending[1:]:
        merged = merged.union(geom)
    return merged

# ---------------------------------------------------------------------------
# 农场规格
# ---------------------------------------------------------------------------

SEED = 1976
LAT0 = 33.968200  # 设计锚点，豫中冬小麦区，不是实测界址
LON0 = 113.712400
ANCHOR_H_M = 64.0  # 锚点正常高，用于 GNSS 高程偏移：alt = ANCHOR_H_M + z

FIELD_W = 1000.0  # 东西
FIELD_H = 800.0  # 南北
XMIN, XMAX = -FIELD_W / 2.0, FIELD_W / 2.0
YMIN, YMAX = -FIELD_H / 2.0, FIELD_H / 2.0

HEADLAND_W = 16.0
NORTH_MARGIN = 8.0
ROAD_W = 8.0
CROP_X = XMAX - HEADLAND_W  # 484
CROP_Y = YMAX - NORTH_MARGIN  # 392
ROW_SPACING = 2.0
MIN_SEGMENT_M = 8.0
PLANT_H_M = 0.90

CHANNEL_DEPTH = 1.55
CHANNEL_SIGMA = 14.0
WATER_DROP = 0.95  # 水面比未开挖地面低的米数（沿河中心线）
BANK_BARE_M = 5.0
TREE_CLEAR_M = 40.0  # 锚点周围不放树，便于农机出生
POND_CLEAR_M = 80.0

DEM_RES = 1.0
TEX_RES = 0.25

OUT = Path(__file__).resolve().parent / "GIS Data"


def water_half_width() -> float:
    """高斯河槽与常水位相交处到中心线的距离。"""
    return float(CHANNEL_SIGMA * np.sqrt(-np.log(WATER_DROP / CHANNEL_DEPTH)))


WATER_HALF = water_half_width()


def local_crs() -> CRS:
    proj4 = (
        f"+proj=tmerc +lat_0={LAT0} +lon_0={LON0} +k=1 +x_0=0 +y_0=0 "
        "+datum=WGS84 +units=m +no_defs +type=crs"
    )
    return CRS.from_proj4(proj4)


# ---------------------------------------------------------------------------
# 地形与河流
# ---------------------------------------------------------------------------


def base_relief(x, y):
    """不规则但光滑的田面，单位米。波长百米级，没有陡坎。"""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return (
        1.45 * np.sin(2 * np.pi * x / 540.0 + 0.55) * np.cos(2 * np.pi * y / 410.0 - 0.25)
        + 1.05 * np.sin(2 * np.pi * (0.58 * x + 0.81 * y) / 360.0 + 1.65)
        + 0.62 * np.cos(2 * np.pi * (0.91 * x - 0.37 * y) / 245.0 + 0.35)
        + 0.26 * np.sin(2 * np.pi * x / 165.0 + 0.15) * np.sin(2 * np.pi * y / 188.0 + 0.80)
        - 0.00085 * x
        - 0.00115 * y
    )


def river_x(y):
    """河流中心线。整体由北向南穿过麦垄，弯道平滑。"""
    y = np.asarray(y, dtype=np.float64)
    return (
        -30.0
        + 150.0 * np.sin((y + 180.0) / 2100.0 * 2 * np.pi + 0.45)
        + 70.0 * np.sin((y - 60.0) / 1100.0 * 2 * np.pi + 1.15)
        + 18.0 * np.sin((y + 240.0) / 560.0 * 2 * np.pi + 0.20)
    )


def channel_depth(dist):
    dist = np.asarray(dist, dtype=np.float64)
    return CHANNEL_DEPTH * np.exp(-((dist / CHANNEL_SIGMA) ** 2))


def river_samples(y0: float, y1: float, step: float) -> np.ndarray:
    n = int(round((y1 - y0) / step)) + 1
    ys = np.linspace(y0, y1, n)
    return np.column_stack([river_x(ys), ys])


def pond_scale(theta, phases):
    scale = (
        1.0
        + 0.070 * np.sin(2.0 * theta + phases[0])
        + 0.045 * np.sin(3.0 * theta + phases[1])
        + 0.026 * np.cos(5.0 * theta + phases[2])
    )
    return np.clip(scale, 0.84, 1.18)


def pond_r_norm(x, y, pond):
    dx = np.asarray(x, dtype=np.float64) - pond["cx"]
    dy = np.asarray(y, dtype=np.float64) - pond["cy"]
    theta = np.arctan2(dy / pond["b"], dx / pond["a"])
    scale = pond_scale(theta, pond["phases"])
    return np.sqrt((dx / pond["a"]) ** 2 + (dy / pond["b"]) ** 2) / scale


def pond_ring(pond, n=96) -> np.ndarray:
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    scale = pond_scale(theta, pond["phases"])
    x = pond["cx"] + pond["a"] * scale * np.cos(theta)
    y = pond["cy"] + pond["b"] * scale * np.sin(theta)
    ring = np.column_stack([x, y])
    return np.vstack([ring, ring[:1]])


def smoothstep(t):
    t = np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------------
# 布置池塘和树
# ---------------------------------------------------------------------------


def pick_ponds(river_tree: cKDTree) -> list[dict]:
    xs = np.arange(-440.0, 441.0, 8.0)
    ys = np.arange(-330.0, 331.0, 8.0)
    grid_x, grid_y = np.meshgrid(xs, ys)
    relief = base_relief(grid_x, grid_y)
    gy, gx = np.gradient(relief, 8.0)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    pad = np.pad(relief, 4, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(pad, (9, 9))
    depression = windows.mean(axis=(-1, -2)) - relief
    pts = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    dist, _ = river_tree.query(pts)
    dist = dist.reshape(grid_x.shape)
    radial = np.hypot(grid_x, grid_y)
    score = depression * 2.2 - slope * 0.45
    score[dist < 78.0] = -1.0e6
    score[radial < POND_CLEAR_M] = -1.0e6
    score[slope > 3.2] = -1.0e6

    sizes = ((32.0, 21.0), (24.0, 16.0), (17.0, 12.0), (13.0, 9.5))
    flat = score.ravel()
    take = min(500, flat.size)
    top = np.argpartition(flat, -take)[-take:]
    top = top[np.argsort(flat[top])[::-1]]

    field_inset = box(XMIN + 28, YMIN + 28, XMAX - 28, YMAX - 28)
    chosen: list[dict] = []
    for rim_limit in (0.32, 0.48, 0.62):
        chosen = []
        for idx in top:
            if flat[idx] < -1.0e5:
                break
            iy, ix = np.unravel_index(int(idx), score.shape)
            cx = float(grid_x[iy, ix] + ((int(ix) * 13) % 11) - 5.0)
            cy = float(grid_y[iy, ix] + ((int(iy) * 7) % 9) - 4.0)
            if any((cx - p["cx"]) ** 2 + (cy - p["cy"]) ** 2 < 190.0**2 for p in chosen):
                continue
            phases = (
                ((int(ix) * 17 + int(iy) * 3) % 360) * np.pi / 180.0,
                ((int(ix) * 9 + int(iy) * 19) % 360) * np.pi / 180.0,
                ((int(ix) * 5 + int(iy) * 11) % 360) * np.pi / 180.0,
            )
            for a, b in sizes:
                trial = {"cx": cx, "cy": cy, "a": a, "b": b, "phases": phases}
                ring = pond_ring(trial, n=72)
                poly = Polygon(ring)
                if not poly.is_valid or poly.area < 80.0:
                    continue
                if not field_inset.contains(poly):
                    continue
                d_river, _ = river_tree.query(ring[:-1])
                if float(np.min(d_river)) < WATER_HALF + BANK_BARE_M + 8.0:
                    continue
                z = base_relief(ring[:-1, 0], ring[:-1, 1])
                rim_range = float(z.max() - z.min())
                if rim_range > rim_limit:
                    continue
                trial["rim_range_m"] = rim_range
                trial["poly"] = poly
                chosen.append(trial)
                break
            if len(chosen) == 3:
                break
        if len(chosen) == 3:
            break
    if len(chosen) < 3:
        raise RuntimeError(f"只找到 {len(chosen)} 个合适的池塘位置")
    chosen.sort(key=lambda p: p["poly"].area, reverse=True)
    names = ("一号塘", "二号塘", "三号塘")
    for i, pond in enumerate(chosen, start=1):
        pond["pond_id"] = i
        pond["name"] = names[i - 1]
    return chosen


def ground_before_ponds(x, y, river_tree: cKDTree):
    pts = np.column_stack([np.ravel(x), np.ravel(y)])
    dist, _ = river_tree.query(pts)
    z = base_relief(pts[:, 0], pts[:, 1]) - channel_depth(dist)
    return z.reshape(np.shape(x))


def make_tree(x, y, kind: str, role: str, rng: np.random.Generator) -> dict:
    if kind == "poplar":
        height = float(rng.uniform(11.0, 15.8))
        crown = float(rng.uniform(3.3, 5.1))
        trunk_d = float(rng.uniform(0.36, 0.58))
        species, name = "populus", "杨树"
    else:
        height = float(rng.uniform(7.4, 10.4))
        crown = float(rng.uniform(2.7, 4.1))
        trunk_d = float(rng.uniform(0.26, 0.44))
        species, name = "sophora", "国槐"
    return {
        "x": round(float(x), 2),
        "y": round(float(y), 2),
        "species": species,
        "name_cn": name,
        "height_m": round(height, 2),
        "crown_m": round(crown, 2),
        "trunk_d": round(trunk_d, 2),
        "trunk_h": round(height * 0.42, 2),
        "role": role,
    }


def tree_ok(x, y, trees, ponds, river_tree: cKDTree, min_gap: float) -> bool:
    if x * x + y * y < TREE_CLEAR_M**2:
        return False
    if not (XMIN + 12 < x < XMAX - 12 and YMIN + ROAD_W + 6 < y < YMAX - 8):
        return False
    d_river, _ = river_tree.query([(x, y)])
    if float(d_river[0]) < WATER_HALF + 6.0:
        return False
    for pond in ponds:
        if pond["poly"].distance(Point(x, y)) < 8.0:
            return False
    for other in trees:
        if (x - other["x"]) ** 2 + (y - other["y"]) ** 2 < min_gap**2:
            return False
    return True


def place_trees(ponds, river_tree: cKDTree) -> list[dict]:
    rng = np.random.default_rng(SEED + 1)
    trees: list[dict] = []
    samples = river_samples(YMIN, YMAX, 2.0)
    sides = (1, -1, -1, 1, -1, 1, 1, -1)
    for i, y in enumerate(np.linspace(-330.0, 330.0, 8)):
        j = int(np.argmin(np.abs(samples[:, 1] - y)))
        j0, j1 = max(0, j - 2), min(len(samples) - 1, j + 2)
        tangent = samples[j1] - samples[j0]
        normal = np.array([-tangent[1], tangent[0]], dtype=np.float64)
        normal /= np.linalg.norm(normal)
        offset = 27.0 + (i % 3) * 1.6
        pos = samples[j] + sides[i] * normal * offset
        if tree_ok(pos[0], pos[1], trees, ponds, river_tree, 70.0):
            trees.append(make_tree(pos[0], pos[1], "poplar", "riparian", rng))

    designed = (
        (-468.0, 366.0, "poplar", "boundary"),
        (458.0, 358.0, "poplar", "boundary"),
        (-486.0, 140.0, "poplar", "headland"),
        (486.0, -40.0, "sophora", "headland"),
        (-120.0, 374.0, "poplar", "boundary"),
        (260.0, -368.0, "sophora", "boundary"),
    )
    for x, y, kind, role in designed:
        if tree_ok(x, y, trees, ponds, river_tree, 65.0):
            trees.append(make_tree(x, y, kind, role, rng))

    tries = 0
    while len(trees) < 20 and tries < 6000:
        tries += 1
        x = float(rng.uniform(-400.0, 400.0))
        y = float(rng.uniform(-300.0, 300.0))
        kind = "poplar" if rng.random() < 0.7 else "sophora"
        if tree_ok(x, y, trees, ponds, river_tree, 95.0):
            trees.append(make_tree(x, y, kind, "interior", rng))
    if not (16 <= len(trees) <= 24):
        raise RuntimeError(f"树木数量 {len(trees)} 不在零星范围内")
    for i, tree in enumerate(trees, start=1):
        tree["tree_id"] = i
    return trees


# ---------------------------------------------------------------------------
# 矢量
# ---------------------------------------------------------------------------


def iter_lines(geom):
    if geom.is_empty:
        return
    kind = geom.geom_type
    if kind == "LineString":
        yield geom
    elif kind in ("MultiLineString", "GeometryCollection"):
        for part in geom.geoms:
            yield from iter_lines(part)


def iter_polygons(geom):
    if geom.is_empty:
        return
    kind = geom.geom_type
    if kind == "Polygon":
        yield geom
    elif kind in ("MultiPolygon", "GeometryCollection"):
        for part in geom.geoms:
            yield from iter_polygons(part)


def as_valid(geom):
    if geom.is_empty:
        return geom
    if not geom.is_valid:
        geom = make_valid(geom)
    return geom


def esri_parts(geom) -> list[list[list[list[float]]]]:
    """每个多边形一组环：外环顺时针，洞逆时针，符合 Shapefile 约定。"""
    parts = []
    for poly in iter_polygons(as_valid(geom)):
        if poly.area < 1.5:
            continue
        outer = [[float(x), float(y)] for x, y in poly.exterior.coords]
        if LinearRing(outer).is_ccw:
            outer.reverse()
        rings = [outer]
        for hole in poly.interiors:
            ring = [[float(x), float(y)] for x, y in hole.coords]
            if not LinearRing(ring).is_ccw:
                ring.reverse()
            rings.append(ring)
        parts.append(rings)
    return parts


def build_vectors(ponds, trees, river_tree: cKDTree):
    field = box(XMIN, YMIN, XMAX, YMAX)
    line_ext = LineString(river_samples(YMIN - 40.0, YMAX + 40.0, 1.0))
    river = as_valid(
        line_ext.buffer(WATER_HALF, cap_style="flat", join_style="round", quad_segs=16).intersection(field)
    )
    crop_rect = box(-CROP_X, -CROP_Y, CROP_X, CROP_Y)
    bank = line_ext.buffer(
        WATER_HALF + BANK_BARE_M, cap_style="flat", join_style="round", quad_segs=12
    )
    crop = crop_rect.difference(bank)
    crop = crop.difference(merge_geoms(p["poly"] for p in ponds))
    tree_buf = merge_geoms(
        Point(t["x"], t["y"]).buffer(t["crown_m"] + 0.6, quad_segs=8) for t in trees
    )
    crop = as_valid(crop.difference(tree_buf))

    road = box(XMIN, YMIN, XMAX, YMIN + ROAD_W).difference(river.buffer(2.0, quad_segs=8))
    road = as_valid(road.intersection(field))
    head_w = box(XMIN, -CROP_Y, -CROP_X, CROP_Y)
    head_e = box(CROP_X, -CROP_Y, XMAX, CROP_Y)

    rows = []
    row_ys = np.arange(-390.0, 390.0 + 1e-6, ROW_SPACING)
    for row_id, y in enumerate(row_ys, start=1):
        clipped = LineString([(-CROP_X, float(y)), (CROP_X, float(y))]).intersection(crop)
        segs = [seg for seg in iter_lines(clipped) if seg.length >= MIN_SEGMENT_M]
        segs.sort(key=lambda seg: seg.interpolate(0.5, normalized=True).x)
        for part, seg in enumerate(segs, start=1):
            mid = seg.interpolate(0.5, normalized=True)
            side = "west" if mid.x < float(river_x(mid.y)) else "east"
            rows.append(
                {
                    "row_id": row_id,
                    "part": part,
                    "y_m": float(y),
                    "side": side,
                    "length_m": float(seg.length),
                    "geom": seg,
                }
            )
    return {
        "field": field,
        "river": river,
        "crop": crop,
        "road": road,
        "head_w": head_w,
        "head_e": head_e,
        "rows": rows,
        "line_ext": line_ext,
    }


# ---------------------------------------------------------------------------
# DEM 与纹理
# ---------------------------------------------------------------------------


def build_dem(ponds, river_tree: cKDTree):
    ncols = int(round((XMAX - XMIN) / DEM_RES)) + 1
    nrows = int(round((YMAX - YMIN) / DEM_RES)) + 1
    xs = XMIN + np.arange(ncols) * DEM_RES
    ys = YMAX - np.arange(nrows) * DEM_RES
    xx, yy = np.meshgrid(xs, ys)
    dist, _ = river_tree.query(np.column_stack([xx.ravel(), yy.ravel()]))
    dist = dist.reshape(xx.shape)
    dem = base_relief(xx, yy) - channel_depth(dist)

    for pond in ponds:
        ring = pond_ring(pond, n=72)
        rim = ground_before_ponds(ring[:-1, 0], ring[:-1, 1], river_tree)
        target_bed = float(np.min(rim) - 0.58)
        pond["target_bed_raw"] = target_bed
        r = pond_r_norm(xx, yy, pond)
        blend = (1.0 - smoothstep(r)) * target_bed + smoothstep(r) * dem
        inside = r <= 1.0
        dem = np.where(inside, np.minimum(dem, blend), dem)

    anchor_row = int(round((YMAX - 0.0) / DEM_RES))
    anchor_col = int(round((0.0 - XMIN) / DEM_RES))
    z_anchor = float(dem[anchor_row, anchor_col])
    dem = dem - z_anchor
    for pond in ponds:
        pond["target_bed_raw"] -= z_anchor
    return dem.astype(np.float32), xs, ys, z_anchor, anchor_row, anchor_col


def sample_dem(dem: np.ndarray, x, y) -> np.ndarray:
    col = (np.asarray(x, dtype=np.float64) - XMIN) / DEM_RES
    row = (YMAX - np.asarray(y, dtype=np.float64)) / DEM_RES
    sampled = map_coordinates(dem, [row, col], order=1, mode="nearest")
    return np.asarray(sampled, dtype=np.float64)


def measure_ponds(ponds, dem) -> None:
    for pond in ponds:
        ring = pond_ring(pond, n=64)
        rim_z = sample_dem(dem, ring[:-1, 0], ring[:-1, 1])
        bed_z = float(sample_dem(dem, [pond["cx"]], [pond["cy"]])[0])
        water_z = float(np.min(rim_z) - 0.03)
        pond["bed_z"] = round(bed_z, 3)
        pond["water_z"] = round(water_z, 3)
        pond["water_depth_m"] = round(water_z - bed_z, 3)
        pond["dig_m"] = round(float(np.median(rim_z) - bed_z), 3)
        pond["area_m2"] = round(float(pond["poly"].area), 1)


def unit_noise(height: int, width: int, cell: int, rng: np.random.Generator) -> np.ndarray:
    gh = int(np.ceil(height / cell)) + 2
    gw = int(np.ceil(width / cell)) + 2
    grid = rng.random((gh, gw), dtype=np.float32)
    image = Image.fromarray(np.ascontiguousarray(grid), mode="F")
    image = image.resize((width, height), Image.Resampling.BICUBIC)
    arr = np.array(image, dtype=np.float32, copy=True)
    arr -= arr.mean()
    arr /= arr.std() + 1.0e-6
    return arr


def build_texture(ponds, trees, vectors, dem_xs, dem_ys, dem) -> np.ndarray:
    width = int(round(FIELD_W / TEX_RES))
    height = int(round(FIELD_H / TEX_RES))
    transform = from_origin(XMIN, YMAX, TEX_RES, TEX_RES)
    rng = np.random.default_rng(SEED + 2)
    brightness = (
        0.62 * unit_noise(height, width, 48, rng)
        + 0.28 * unit_noise(height, width, 16, rng)
        + 0.10 * unit_noise(height, width, 6, rng)
    )
    brightness /= np.std(brightness) + 1.0e-6
    chroma = unit_noise(height, width, 36, rng)
    fine = gaussian_filter(rng.standard_normal((height, width)).astype(np.float32), sigma=0.55)
    fine /= fine.std() + 1.0e-6

    # 大尺度干湿和地形同相：高处略干、略亮，低处略暗。
    relief = base_relief(dem_xs[None, :], dem_ys[:, None])
    relief_n = (relief - relief.mean()) / (relief.std() + 1.0e-6)
    relief_img = np.asarray(
        Image.fromarray(relief_n.astype(np.float32), mode="F").resize(
            (width, height), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    )

    rgb = np.empty((height, width, 3), dtype=np.float32)
    rgb[..., 0] = 150.0 + brightness * 11.0 + chroma * 5.0 + relief_img * 4.0 + fine * 10.0
    rgb[..., 1] = 118.0 + brightness * 9.0 + chroma * 1.2 + relief_img * 3.0 + fine * 8.0
    rgb[..., 2] = 74.0 + brightness * 6.0 - chroma * 2.5 + relief_img * 2.0 + fine * 5.0

    classes = np.zeros((height, width), dtype=np.uint8)
    burn_list = [
        (vectors["crop"], 1),
        (vectors["head_w"], 2),
        (vectors["head_e"], 2),
        (vectors["road"], 3),
        (vectors["river"], 4),
    ]
    for pond in ponds:
        burn_list.append((pond["poly"], 4))
    for geom, value in burn_list:
        burned = rasterize(
            [(g, value) for g in iter_polygons(geom)],
            out_shape=(height, width),
            transform=transform,
            fill=0,
            dtype="uint8",
        )
        classes[burned > 0] = value

    rows = np.arange(height, dtype=np.float32)
    cols = np.arange(width, dtype=np.float32)
    y_coord = (YMAX - (rows + 0.5) * TEX_RES)[:, None]
    x_coord = (XMIN + (cols + 0.5) * TEX_RES)[None, :]
    furrow = np.broadcast_to(
        np.cos(2 * np.pi * y_coord / ROW_SPACING), (height, width)
    )
    crop = classes == 1
    rgb[crop, 0] += 5.0 + furrow[crop] * 8.0
    rgb[crop, 1] += 3.0 + furrow[crop] * 6.0
    rgb[crop, 2] += 1.0 + furrow[crop] * 3.0

    head = classes == 2
    rgb[head, 0] += 4.0
    rgb[head, 1] += 3.0
    rgb[head, 2] += 2.0

    road = classes == 3
    rgb[road] = np.stack(
        [
            np.full(int(road.sum()), 176.0),
            np.full(int(road.sum()), 152.0),
            np.full(int(road.sum()), 114.0),
        ],
        axis=1,
    )
    rgb[road, 0] += brightness[road] * 6.0
    rgb[road, 1] += brightness[road] * 5.0
    rgb[road, 2] += brightness[road] * 4.0
    rut = np.exp(-0.5 * ((y_coord - (YMIN + 2.4)) / 0.32) ** 2) + np.exp(
        -0.5 * ((y_coord - (YMIN + 5.6)) / 0.32) ** 2
    )
    rut = rut * (0.75 + 0.25 * np.sin(x_coord / 8.0))
    rgb[road, 0] -= 16.0 * rut[road]
    rgb[road, 1] -= 13.0 * rut[road]
    rgb[road, 2] -= 9.0 * rut[road]

    water = (classes == 4).astype(np.float32)
    halo = gaussian_filter(water, sigma=10.0)
    moist = (halo > 0.04) & (classes != 4)
    damp = np.clip((halo[moist] - 0.04) / 0.35, 0.0, 1.0)
    rgb[moist, 0] -= 22.0 * damp
    rgb[moist, 1] -= 14.0 * damp
    rgb[moist, 2] -= 8.0 * damp

    for tree in trees:
        col = int(round((tree["x"] - XMIN) / TEX_RES))
        row = int(round((YMAX - tree["y"]) / TEX_RES))
        radius = int(round((tree["crown_m"] + 0.8) / TEX_RES))
        r0, r1 = max(0, row - radius), min(height, row + radius + 1)
        c0, c1 = max(0, col - radius), min(width, col + radius + 1)
        if r0 >= r1 or c0 >= c1:
            continue
        yy, xx = np.ogrid[r0:r1, c0:c1]
        disk = ((yy - row) ** 2 + (xx - col) ** 2) / max(radius, 1) ** 2
        litter = np.clip(1.0 - disk, 0.0, 1.0) ** 1.4
        patch = classes[r0:r1, c0:c1] != 4
        shade = (litter * patch)[..., None]
        rgb[r0:r1, c0:c1] -= shade * np.array([18.0, 14.0, 10.0], dtype=np.float32)

    water_mask = classes == 4
    n = brightness
    rgb[water_mask, 0] = 86.0 + n[water_mask] * 8.0
    rgb[water_mask, 1] = 104.0 + n[water_mask] * 6.0
    rgb[water_mask, 2] = 94.0 + n[water_mask] * 5.0

    return np.clip(rgb, 0, 255).astype(np.uint8), classes, transform


# ---------------------------------------------------------------------------
# 写文件
# ---------------------------------------------------------------------------


def esri_wkt(crs: CRS) -> str:
    try:
        return crs.to_wkt(version="WKT1_ESRI")
    except Exception:
        return crs.to_wkt()


def clear_vector(stem: Path) -> None:
    for ext in (".shp", ".shx", ".dbf", ".prj", ".cpg", ".sbn", ".sbx"):
        path = stem.with_suffix(ext)
        if path.exists():
            path.unlink()


def write_prj(stem: Path, wkt: str) -> None:
    stem.with_suffix(".prj").write_text(wkt, encoding="utf-8")
    cpg = stem.with_suffix(".cpg")
    if not cpg.exists():
        cpg.write_text("UTF-8", encoding="ascii")


def add_fields(writer: shapefile.Writer, fields: list[tuple]) -> None:
    for name, kind, size, decimal in fields:
        if kind == "F":
            writer.field(name, kind, size=size, decimal=decimal)
        else:
            writer.field(name, kind, size=size)


def write_polygons(stem: Path, fields: list[tuple], records: list[tuple], wkt: str) -> int:
    clear_vector(stem)
    count = 0
    with shapefile.Writer(stem, shapeType=shapefile.POLYGON, encoding="utf-8") as writer:
        add_fields(writer, fields)
        for values, geom in records:
            for rings in esri_parts(geom):
                writer.poly(rings)
                writer.record(*values)
                count += 1
    write_prj(stem, wkt)
    return count


def write_lines(stem: Path, fields: list[tuple], records: list[tuple], wkt: str) -> int:
    clear_vector(stem)
    with shapefile.Writer(stem, shapeType=shapefile.POLYLINE, encoding="utf-8") as writer:
        add_fields(writer, fields)
        for values, geom in records:
            writer.line([[[float(x), float(y)] for x, y in geom.coords]])
            writer.record(*values)
    write_prj(stem, wkt)
    return len(records)


def write_points(stem: Path, fields: list[tuple], records: list[tuple], wkt: str) -> int:
    clear_vector(stem)
    with shapefile.Writer(stem, shapeType=shapefile.POINT, encoding="utf-8") as writer:
        add_fields(writer, fields)
        for values, x, y in records:
            writer.point(float(x), float(y))
            writer.record(*values)
    write_prj(stem, wkt)
    return len(records)


def write_dem(path: Path, dem: np.ndarray, wkt: str) -> None:
    transform = from_origin(XMIN - DEM_RES / 2.0, YMAX + DEM_RES / 2.0, DEM_RES, DEM_RES)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=dem.shape[0],
        width=dem.shape[1],
        count=1,
        dtype="float32",
        crs=RioCRS.from_wkt(wkt),
        transform=transform,
        compress="deflate",
        predictor=3,
        tiled=True,
    ) as dst:
        dst.write(dem, 1)
        dst.update_tags(
            AREA_OR_POINT="Point",
            VERTICAL_DATUM="height_above_anchor_m",
            ANCHOR_GROUND_Z="0",
        )


def write_texture(path_tif: Path, rgb: np.ndarray, transform, wkt: str) -> None:
    height, width, _ = rgb.shape
    with rasterio.open(
        path_tif,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=3,
        dtype="uint8",
        crs=RioCRS.from_wkt(wkt),
        transform=transform,
        compress="deflate",
        predictor=2,
        tiled=True,
        photometric="RGB",
    ) as dst:
        dst.write(np.transpose(rgb, (2, 0, 1)))
    png = path_tif.with_name("soil_texture.png")
    Image.fromarray(rgb, mode="RGB").save(png, compress_level=6)
    # world file 记录左上角像元中心
    c = transform.c + transform.a * 0.5
    f = transform.f + transform.e * 0.5
    pgw = "\n".join(
        [
            f"{transform.a:.10f}",
            f"{transform.d:.10f}",
            f"{transform.b:.10f}",
            f"{transform.e:.10f}",
            f"{c:.10f}",
            f"{f:.10f}",
        ]
    )
    png.with_suffix(".pgw").write_text(pgw + "\n", encoding="ascii")
    aux = (
        "<PAMDataset>\n  <SRS>"
        + html.escape(wkt)
        + "</SRS>\n</PAMDataset>\n"
    )
    Path(str(png) + ".aux.xml").write_text(aux, encoding="utf-8")


def hillshade(dem: np.ndarray) -> np.ndarray:
    z_factor = 2.5  # 只用于总览图，DEM 本身不夸大
    gy, gx = np.gradient(dem.astype(np.float64), DEM_RES)
    gx *= z_factor
    gy *= z_factor
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    azimuth = np.radians(360.0 - 325.0 + 90.0)
    altitude = np.radians(38.0)
    shaded = np.sin(altitude) * np.cos(slope) + np.cos(altitude) * np.sin(slope) * np.cos(
        azimuth - aspect
    )
    return np.clip(shaded, 0.0, 1.0)


def load_font(size: int) -> ImageFont.ImageFont:
    for face in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
        if Path(face).exists():
            return ImageFont.truetype(face, size=size)
    return ImageFont.load_default()


def draw_poly(draw: ImageDraw.ImageDraw, geom, fill, outline=None, width=1, ox=0, oy=0):
    for poly in iter_polygons(geom):
        pts = [to_px(x, y, ox, oy) for x, y in poly.exterior.coords]
        draw.polygon(pts, fill=fill, outline=outline)
        if outline is not None and width > 1:
            draw.line(pts, fill=outline, width=width)


def to_px(x, y, ox=0, oy=0):
    col = ox + (x - XMIN) / FIELD_W * 2000.0
    row = oy + (YMAX - y) / FIELD_H * 1600.0
    return (col, row)


def write_overview(path: Path, rgb: np.ndarray, dem: np.ndarray, ponds, trees, vectors) -> None:
    soil = rgb.reshape(1600, 2, 2000, 2, 3).mean(axis=(1, 3))
    shade = hillshade(dem)
    shade_img = np.asarray(
        Image.fromarray((shade * 255).astype(np.uint8)).resize((2000, 1600), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    factor = 0.52 + 0.48 * shade_img
    base = np.clip(soil * factor[..., None], 0, 255).astype(np.uint8)
    map_img = Image.fromarray(base, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", map_img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    draw_poly(draw, vectors["head_w"], (196, 168, 122, 150))
    draw_poly(draw, vectors["head_e"], (196, 168, 122, 150))
    draw_poly(draw, vectors["road"], (186, 154, 104, 210))
    for row in vectors["rows"]:
        pts = [to_px(x, y) for x, y in row["geom"].coords]
        draw.line(pts, fill=(96, 62, 32, 230), width=1)
    draw_poly(draw, vectors["river"], (64, 104, 112, 220), outline=(40, 72, 78, 255))
    for pond in ponds:
        draw_poly(draw, pond["poly"], (58, 98, 122, 220), outline=(36, 68, 88, 255))
    for tree in trees:
        r = tree["crown_m"] / FIELD_W * 2000.0
        cx, cy = to_px(tree["x"], tree["y"])
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(58, 110, 62, 200), outline=(28, 70, 34, 255))
        draw.ellipse((cx - 2.5, cy - 2.5, cx + 2.5, cy + 2.5), fill=(90, 60, 36, 255))
    draw.rectangle([to_px(XMIN, YMAX), to_px(XMAX, YMIN)], outline=(40, 32, 24, 255), width=3)
    ax, ay = to_px(0, 0)
    draw.line((ax - 16, ay, ax + 16, ay), fill=(180, 40, 36, 255), width=3)
    draw.line((ax, ay - 16, ax, ay + 16), fill=(180, 40, 36, 255), width=3)
    draw.ellipse((ax - 5, ay - 5, ax + 5, ay + 5), outline=(180, 40, 36, 255), width=2)
    small_font = load_font(18)
    for pond in ponds:
        px, py = to_px(pond["cx"], pond["cy"])
        draw.text((px + 8, py - 12), pond["name"], font=small_font, fill=(232, 244, 248, 255))
    map_img = Image.alpha_composite(map_img, overlay).convert("RGB")

    canvas = Image.new("RGB", (2000, 1760), (244, 240, 230))
    canvas.paste(map_img, (0, 0))
    legend = ImageDraw.Draw(canvas)
    title_font = load_font(26)
    text_font = load_font(18)
    legend.text((28, 1614), "仿真小麦农场   1000 m × 800 m   即将收割", font=title_font, fill=(36, 28, 20))
    legend.text((1180, 1620), "晕渲夸大 2.5 倍，DEM 本身不夸大", font=small_font, fill=(90, 72, 52))
    swatches = [
        ((176, 132, 48), "麦垄 2 m，东西向"),
        ((64, 104, 112), "河流"),
        ((58, 98, 122), "池塘"),
        ((58, 110, 62), "树木"),
        ((168, 140, 96), "南侧土路"),
        ((190, 168, 130), "东西田头"),
    ]
    for i, (color, label) in enumerate(swatches):
        col = 28 + i * 250
        legend.rectangle((col, 1662, col + 26, 1680), fill=color)
        legend.text((col + 34, 1658), label, font=text_font, fill=(36, 28, 20))
    legend.rectangle((28, 1716, 428, 1728), fill=(36, 28, 20))
    legend.text((28, 1694), "0", font=small_font, fill=(36, 28, 20))
    legend.text((200, 1694), "100 m", font=small_font, fill=(36, 28, 20))
    legend.text((390, 1694), "200 m", font=small_font, fill=(36, 28, 20))
    legend.polygon([(1868, 1696), (1856, 1736), (1868, 1724), (1880, 1736)], fill=(36, 28, 20))
    legend.text((1890, 1704), "北", font=text_font, fill=(36, 28, 20))
    zmin, zmax = float(dem.min()), float(dem.max())
    legend.text(
        (470, 1704),
        f"锚点高程 0    地形 {zmin:.2f}–{zmax:.2f} m    "
        f"树 {len(trees)}    塘 {len(ponds)}    垄 {len({r['row_id'] for r in vectors['rows']})}",
        font=text_font,
        fill=(36, 28, 20),
    )
    canvas.save(path, compress_level=6)


def slope_stats(dem: np.ndarray, dist: np.ndarray) -> dict:
    gy, gx = np.gradient(dem.astype(np.float64), DEM_RES)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    open_field = dist > (WATER_HALF + BANK_BARE_M + 8.0)
    return {
        "min_m": round(float(dem.min()), 3),
        "max_m": round(float(dem.max()), 3),
        "range_m": round(float(dem.max() - dem.min()), 3),
        "anchor_z_m": 0.0,
        "slope_p95_deg": round(float(np.percentile(slope, 95)), 2),
        "slope_max_deg": round(float(slope.max()), 2),
        "open_field_slope_p95_deg": round(float(np.percentile(slope[open_field], 95)), 2),
        "open_field_slope_max_deg": round(float(slope[open_field].max()), 2),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    crs = local_crs()
    wkt = crs.to_wkt()
    wkt_esri = esri_wkt(crs)
    to_wgs84 = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lon, lat = to_wgs84.transform(0.0, 0.0)
    if abs(lon - LON0) > 1e-8 or abs(lat - LAT0) > 1e-8:
        raise RuntimeError(f"锚点反算偏差 lon={lon}, lat={lat}")

    samples = river_samples(YMIN - 40.0, YMAX + 40.0, 1.0)
    river_tree = cKDTree(samples)
    print("布置池塘和树木…")
    ponds = pick_ponds(river_tree)
    trees = place_trees(ponds, river_tree)
    print("生成矢量…")
    vectors = build_vectors(ponds, trees, river_tree)
    print("生成 DEM…")
    dem, dem_xs, dem_ys, z_shift, anchor_row, anchor_col = build_dem(ponds, river_tree)
    if abs(float(dem[anchor_row, anchor_col])) > 1e-4:
        raise RuntimeError("锚点高程不是 0")
    measure_ponds(ponds, dem)
    for pond in ponds:
        if pond["water_depth_m"] < 0.35:
            raise RuntimeError(f"{pond['name']} 水深只有 {pond['water_depth_m']} m")
    xx, yy = np.meshgrid(dem_xs, dem_ys)
    dist, _ = river_tree.query(np.column_stack([xx.ravel(), yy.ravel()]))
    dist = dist.reshape(xx.shape)
    terrain = slope_stats(dem, dist)

    print("生成土壤纹理…")
    rgb, _classes, tex_transform = build_texture(ponds, trees, vectors, dem_xs, dem_ys, dem)

    print("写 Shapefile…")
    poly_fields_boundary = [
        ("name", "C", 20, 0),
        ("crop", "C", 16, 0),
        ("stage", "C", 16, 0),
        ("east_m", "F", 10, 1),
        ("north_m", "F", 10, 1),
        ("area_ha", "F", 10, 2),
    ]
    write_polygons(
        OUT / "field_boundary",
        poly_fields_boundary,
        [(("小麦田", "wheat", "preharvest", FIELD_W, FIELD_H, 80.0), vectors["field"])],
        wkt_esri,
    )
    write_polygons(
        OUT / "headland",
        [("side", "C", 8, 0), ("width_m", "F", 8, 1), ("kind", "C", 16, 0)],
        [
            (("west", HEADLAND_W, "headland"), vectors["head_w"]),
            (("east", HEADLAND_W, "headland"), vectors["head_e"]),
        ],
        wkt_esri,
    )
    road_records = []
    for part, geom in enumerate(iter_polygons(vectors["road"]), start=1):
        road_records.append((("南侧土路", "soil", ROAD_W, part), geom))
    write_polygons(
        OUT / "field_road",
        [("name", "C", 20, 0), ("surface", "C", 12, 0), ("width_m", "F", 8, 1), ("part", "N", 4, 0)],
        road_records,
        wkt_esri,
    )
    write_polygons(
        OUT / "river",
        [("name", "C", 20, 0), ("kind", "C", 12, 0), ("width_m", "F", 8, 2), ("depth_m", "F", 8, 2)],
        [(("穿田河", "river", round(WATER_HALF * 2.0, 2), round(CHANNEL_DEPTH - WATER_DROP, 2)), vectors["river"])],
        wkt_esri,
    )
    pond_records = []
    for pond in ponds:
        pond_records.append(
            (
                (
                    pond["pond_id"],
                    pond["name"],
                    pond["area_m2"],
                    pond["water_z"],
                    pond["bed_z"],
                    pond["water_depth_m"],
                    pond["dig_m"],
                ),
                pond["poly"],
            )
        )
    write_polygons(
        OUT / "ponds",
        [
            ("pond_id", "N", 6, 0),
            ("name", "C", 16, 0),
            ("area_m2", "F", 12, 1),
            ("water_z", "F", 8, 3),
            ("bed_z", "F", 8, 3),
            ("wdepth_m", "F", 8, 3),
            ("dig_m", "F", 8, 3),
        ],
        pond_records,
        wkt_esri,
    )
    crop_records = []
    crop_area = 0.0
    for part, geom in enumerate(iter_polygons(vectors["crop"]), start=1):
        crop_area += geom.area
        crop_records.append((("wheat", "preharvest", part, round(geom.area, 1)), geom))
    write_polygons(
        OUT / "crop_area",
        [("crop", "C", 16, 0), ("stage", "C", 16, 0), ("part", "N", 4, 0), ("area_m2", "F", 14, 1)],
        crop_records,
        wkt_esri,
    )
    write_lines(
        OUT / "wheat_rows",
        [
            ("row_id", "N", 6, 0),
            ("part", "N", 4, 0),
            ("crop", "C", 12, 0),
            ("stage", "C", 16, 0),
            ("space_m", "F", 8, 2),
            ("y_m", "F", 10, 2),
            ("side", "C", 8, 0),
            ("length_m", "F", 10, 2),
            ("plant_h", "F", 8, 2),
        ],
        [
            (
                (
                    row["row_id"],
                    row["part"],
                    "wheat",
                    "preharvest",
                    ROW_SPACING,
                    round(row["y_m"], 2),
                    row["side"],
                    round(row["length_m"], 2),
                    PLANT_H_M,
                ),
                row["geom"],
            )
            for row in vectors["rows"]
        ],
        wkt_esri,
    )

    center_pts = river_samples(YMIN, YMAX, 5.0)
    # 水面相对未开挖的两岸地面下降，不是相对已经挖过的河床再下降。
    raw_bank = base_relief(center_pts[:, 0], center_pts[:, 1]) - z_shift
    water_z = raw_bank - WATER_DROP
    clear_vector(OUT / "river_centerline")
    with shapefile.Writer(OUT / "river_centerline", shapeType=shapefile.POLYLINEZ, encoding="utf-8") as writer:
        add_fields(
            writer,
            [
                ("name", "C", 20, 0),
                ("kind", "C", 12, 0),
                ("width_m", "F", 8, 2),
            ],
        )
        line = [
            [float(x), float(y), float(z)]
            for (x, y), z in zip(center_pts, water_z)
        ]
        writer.linez([line])
        writer.record("穿田河", "centerline", round(WATER_HALF * 2.0, 2))
    write_prj(OUT / "river_centerline", wkt_esri)

    write_points(
        OUT / "trees",
        [
            ("tree_id", "N", 6, 0),
            ("species", "C", 16, 0),
            ("name_cn", "C", 16, 0),
            ("height_m", "F", 8, 2),
            ("crown_m", "F", 8, 2),
            ("trunk_d", "F", 8, 2),
            ("trunk_h", "F", 8, 2),
            ("role", "C", 16, 0),
        ],
        [
            (
                (
                    t["tree_id"],
                    t["species"],
                    t["name_cn"],
                    t["height_m"],
                    t["crown_m"],
                    t["trunk_d"],
                    t["trunk_h"],
                    t["role"],
                ),
                t["x"],
                t["y"],
            )
            for t in trees
        ],
        wkt_esri,
    )

    print("写 DEM 和纹理…")
    write_dem(OUT / "dem.tif", dem, wkt)
    write_texture(OUT / "soil_texture.tif", rgb, tex_transform, wkt)
    write_overview(OUT / "overview.png", rgb, dem, ponds, trees, vectors)

    # 质检
    lengths = np.array([row["length_m"] for row in vectors["rows"]])
    row_ids = {row["row_id"] for row in vectors["rows"]}
    if 0.0 not in {round(row["y_m"], 2) for row in vectors["rows"]}:
        raise RuntimeError("锚点所在的 y=0 麦垄不存在")
    for row in vectors["rows"]:
        if row["geom"].distance(vectors["river"]) < 3.0:
            raise RuntimeError("麦垄进入了河流")
    for tree in trees:
        if tree["x"] ** 2 + tree["y"] ** 2 < TREE_CLEAR_M**2:
            raise RuntimeError("锚点附近有树")
    corners = {}
    for name, xy in {
        "center": (0.0, 0.0),
        "southwest": (XMIN, YMIN),
        "southeast": (XMAX, YMIN),
        "northwest": (XMIN, YMAX),
        "northeast": (XMAX, YMAX),
    }.items():
        clon, clat = to_wgs84.transform(*xy)
        corners[name] = {"x_m": xy[0], "y_m": xy[1], "longitude_deg": clon, "latitude_deg": clat}

    files = []
    for file in sorted(OUT.iterdir(), key=lambda p: p.name.lower()):
        if file.name.startswith("_"):
            continue
        files.append({"name": file.name, "bytes": file.stat().st_size})

    metadata = {
        "name": "仿真小麦农场",
        "synthetic": True,
        "purpose": "供 NVIDIA Isaac Sim 6.2 搭建农机智能驾驶仿真农场。几何在场外投到锚点，再写入 USD。",
        "anchor": {
            "latitude_deg": LAT0,
            "longitude_deg": LON0,
            "orthometric_height_m": ANCHOR_H_M,
            "local_x_m": 0.0,
            "local_y_m": 0.0,
            "ground_z_m": 0.0,
            "region": "河南省许昌市西南麦区（设计位置，不是实测地块）",
            "spawn": {
                "x_m": 0.0,
                "y_m": 0.0,
                "ground_z_m": 0.0,
                "note": "锚点在 y=0 麦垄中心、河西侧。周围 40 m 无树，80 m 无池塘。底盘原点放在轮子刚好着地的高度。",
            },
        },
        "crs": {
            "name": "WGS84 local transverse mercator",
            "proj4": crs.to_proj4(),
            "axes": "X east, Y north, Z up, metre",
            "note": "投影原点就是锚点，坐标已经是减去锚点之后的米。USD 用这套坐标，不要再减一次。",
            "gnss": "经纬度由本投影反算；高程 alt = 64 + z_local。RTK 报文用这组值加噪声，不要把舞台真值直接交给算法。",
        },
        "extent_m": {"min_x": XMIN, "max_x": XMAX, "min_y": YMIN, "max_y": YMAX},
        "corners_wgs84": corners,
        "field": {
            "width_m": FIELD_W,
            "height_m": FIELD_H,
            "area_ha": 80.0,
            "area_mu": 1200.0,
            "headland_m": HEADLAND_W,
            "north_margin_m": NORTH_MARGIN,
            "road": "南边界向内 8 m 土路，在河道处断开，没有桥",
        },
        "terrain": {
            **terrain,
            "cell_m": DEM_RES,
            "cols": int(dem.shape[1]),
            "rows": int(dem.shape[0]),
            "registration": "节点。col 0 在 x=-500，row 0 在 y=400，锚点节点 col=500, row=400。",
            "file": "dem.tif",
            "collision": "用三角网，不要用凸包。网格盖住整块田，含田头和土路。",
        },
        "soil_texture": {
            "file_png": "soil_texture.png",
            "file_tif": "soil_texture.tif",
            "pixel_m": TEX_RES,
            "width_px": int(rgb.shape[1]),
            "height_px": int(rgb.shape[0]),
            "extent_m": {"min_x": XMIN, "max_x": XMAX, "min_y": YMIN, "max_y": YMAX},
            "image_row_0": "north",
            "uv": "u=(x+500)/1000，v=(y+400)/800。左下 (0,0) 是西南角，右上 (1,1) 是东北角。",
            "material": "黄土状旱地土壤。麦垄位置只有浅色垄沟，麦株不要画进贴图。粗糙度宜高。",
        },
        "wheat": {
            "stage": "preharvest",
            "stage_zh": "即将收割",
            "row_spacing_m": ROW_SPACING,
            "row_direction": "east-west",
            "row_count": len(row_ids),
            "segment_count": len(vectors["rows"]),
            "plant_height_m": PLANT_H_M,
            "stem": "秸秆色",
            "ear": "金黄",
            "length_min_m": round(float(lengths.min()), 2),
            "length_median_m": round(float(np.median(lengths)), 2),
            "length_max_m": round(float(lengths.max()), 2),
            "total_length_m": round(float(lengths.sum()), 1),
            "crop_area_ha": round(crop_area / 10000.0, 2),
            "geometry": "沿 wheat_rows 放连续秆穗，树冠和水体处已经断开。叶子不要加碰撞。",
        },
        "river": {
            "name": "穿田河",
            "flow": "由北向南",
            "water_width_m": round(WATER_HALF * 2.0, 2),
            "thalweg_depth_below_bank_m": CHANNEL_DEPTH,
            "water_depth_m": round(CHANNEL_DEPTH - WATER_DROP, 2),
            "bare_bank_m": BANK_BARE_M,
            "centerline_z": "水面高程，相对锚点",
            "note": "等宽水面按平地水位线确定。两岸有横坡时，水边会和多边形差一两米。岸坡在 DEM 里，用碰撞；水面可以只显示。",
        },
        "ponds": [
            {
                "name": p["name"],
                "area_m2": p["area_m2"],
                "water_z_m": p["water_z"],
                "bed_z_m": p["bed_z"],
                "water_depth_m": p["water_depth_m"],
                "center_m": [round(p["cx"], 2), round(p["cy"], 2)],
            }
            for p in ponds
        ],
        "trees": {
            "count": len(trees),
            "by_role": {
                role: sum(1 for t in trees if t["role"] == role)
                for role in ("riparian", "boundary", "headland", "interior")
            },
            "collision": "树干圆柱用 trunk_d 和 trunk_h，树冠只显示。",
        },
        "layers": [
            {"file": "field_boundary", "geometry": "polygon", "what": "田块边界"},
            {"file": "headland", "geometry": "polygon", "what": "东西田头转弯空地"},
            {"file": "field_road", "geometry": "polygon", "what": "南侧土路"},
            {"file": "river", "geometry": "polygon", "what": "水面"},
            {"file": "river_centerline", "geometry": "polylineZ", "what": "河流中心线，Z 为水面高程"},
            {"file": "ponds", "geometry": "polygon", "what": "池塘"},
            {"file": "trees", "geometry": "point", "what": "树木"},
            {"file": "crop_area", "geometry": "polygon", "what": "小麦种植范围"},
            {"file": "wheat_rows", "geometry": "polyline", "what": "麦垄中线"},
            {"file": "dem.tif", "geometry": "raster", "what": "地面高程"},
            {"file": "soil_texture.tif", "geometry": "raster", "what": "土壤纹理（带坐标）"},
            {"file": "soil_texture.png", "geometry": "raster", "what": "土壤纹理（给 UsdUVTexture）"},
        ],
        "files": files,
    }
    (OUT / "farm_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: metadata[k] for k in ("terrain", "wheat", "river", "trees")}, ensure_ascii=False, indent=2))
    print("池塘", json.dumps(metadata["ponds"], ensure_ascii=False))
    print("完成", OUT)


if __name__ == "__main__":
    main()
