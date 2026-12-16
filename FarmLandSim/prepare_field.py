# -*- coding: utf-8 -*-
"""把 GIS Data 收成 FarmLandSim 能直接建舞台的网格。

坐标系与 GIS 一致：X 东、Y 北、Z 上，米，锚点在田块中心。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
import shapefile

from farm_layout import RELIEF_GAIN
from wheat_bake import bake

ROOT = Path(__file__).resolve().parent
GIS = ROOT.parent / "GIS Data"
CACHE = ROOT / "cache"

XMIN, YMAX = -500.0, 400.0
TERRAIN_STEP = 2


def load_dem():
    with rasterio.open(GIS / "dem.tif") as src:
        dem = src.read(1).astype(np.float32)
    return dem


def sampler(dem: np.ndarray):
    height, width = dem.shape

    def sample(x, y):
        xc = np.clip(np.asarray(x, dtype=np.float64) - XMIN, 0.0, width - 1.001)
        yc = np.clip(YMAX - np.asarray(y, dtype=np.float64), 0.0, height - 1.001)
        c0 = np.floor(xc).astype(np.int32)
        r0 = np.floor(yc).astype(np.int32)
        c1 = np.minimum(c0 + 1, width - 1)
        r1 = np.minimum(r0 + 1, height - 1)
        tc = (xc - c0).astype(np.float32)
        tr = (yc - r0).astype(np.float32)
        return (
            dem[r0, c0] * (1.0 - tc) * (1.0 - tr)
            + dem[r0, c1] * tc * (1.0 - tr)
            + dem[r1, c0] * (1.0 - tc) * tr
            + dem[r1, c1] * tc * tr
        ).astype(np.float32)

    return sample


def terrain_mesh(dem: np.ndarray):
    grid = dem[::TERRAIN_STEP, ::TERRAIN_STEP]
    rows, cols = grid.shape
    xs = XMIN + np.arange(cols, dtype=np.float32) * TERRAIN_STEP
    ys = YMAX - np.arange(rows, dtype=np.float32) * TERRAIN_STEP
    xx, yy = np.meshgrid(xs, ys)
    pts = np.column_stack([xx.ravel(), yy.ravel(), grid.ravel()]).astype(np.float32)
    uv = np.column_stack([(xx.ravel() - XMIN) / 1000.0, (yy.ravel() + 400.0) / 800.0]).astype(np.float32)

    faces = np.empty((rows - 1, cols - 1, 2, 3), dtype=np.int32)
    base = (np.arange(rows - 1, dtype=np.int32)[:, None] * cols + np.arange(cols - 1, dtype=np.int32)[None, :])
    a = base
    b = base + cols
    c = base + 1
    d = base + cols + 1
    # 从上方看为逆时针，Y 随行号减小。
    faces[:, :, 0, 0] = a
    faces[:, :, 0, 1] = b
    faces[:, :, 0, 2] = c
    faces[:, :, 1, 0] = c
    faces[:, :, 1, 1] = b
    faces[:, :, 1, 2] = d
    faces = faces.reshape(-1, 3)

    normals = np.zeros_like(pts)
    v0, v1, v2 = pts[faces[:, 0]], pts[faces[:, 1]], pts[faces[:, 2]]
    face_n = np.cross(v1 - v0, v2 - v0)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_n)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    normals /= np.maximum(length, 1e-8)
    return pts, faces, uv, normals.astype(np.float32)


def read_trees():
    reader = shapefile.Reader(str(GIS / "trees"), encoding="utf-8")
    rows = []
    for shp, rec in zip(reader.shapes(), reader.records()):
        rows.append(
            (
                float(shp.points[0][0]),
                float(shp.points[0][1]),
                float(rec["height_m"]),
                float(rec["crown_m"]),
                float(rec["trunk_d"]),
                float(rec["trunk_h"]),
                1.0 if rec["species"] == "populus" else 0.0,
            )
        )
    reader.close()
    return np.array(rows, dtype=np.float32)


def read_river():
    reader = shapefile.Reader(str(GIS / "river_centerline"))
    shape = reader.shape(0)
    pts = np.array([[x, y, z] for (x, y), z in zip(shape.points, shape.z)], dtype=np.float64)
    reader.close()
    half = 19.59 / 2.0
    left = np.empty_like(pts)
    right = np.empty_like(pts)
    for i in range(len(pts)):
        j0 = max(0, i - 1)
        j1 = min(len(pts) - 1, i + 1)
        tangent = pts[j1, :2] - pts[j0, :2]
        normal = np.array([-tangent[1], tangent[0]], dtype=np.float64)
        norm = np.linalg.norm(normal)
        normal = normal / norm if norm > 1e-6 else np.array([1.0, 0.0])
        left[i, 0:2] = pts[i, 0:2] + normal * half
        right[i, 0:2] = pts[i, 0:2] - normal * half
        left[i, 2] = pts[i, 2] * RELIEF_GAIN + 0.06
        right[i, 2] = pts[i, 2] * RELIEF_GAIN + 0.06
    n = len(pts)
    verts = np.empty((n * 2, 3), dtype=np.float32)
    verts[0::2] = left
    verts[1::2] = right
    quads = np.stack(
        [
            np.arange(0, (n - 1) * 2, 2, dtype=np.int32),
            np.arange(1, (n - 1) * 2, 2, dtype=np.int32),
            np.arange(3, n * 2, 2, dtype=np.int32),
            np.arange(2, n * 2, 2, dtype=np.int32),
        ],
        axis=1,
    )
    return verts, quads


def read_ponds(sample):
    reader = shapefile.Reader(str(GIS / "ponds"), encoding="utf-8")
    parts = []
    for shp, rec in zip(reader.shapes(), reader.records()):
        ring = np.array(shp.points[:-1], dtype=np.float64)
        z = float(rec["water_z"]) * RELIEF_GAIN + 0.05
        center = ring.mean(axis=0)
        verts = np.column_stack([ring[:, 0], ring[:, 1], np.full(len(ring), z)]).astype(np.float32)
        center_v = np.array([[center[0], center[1], z]], dtype=np.float32)
        all_pts = np.vstack([center_v, verts])
        fan = []
        count = len(ring)
        for i in range(count):
            fan.append((0, 1 + i, 1 + ((i + 1) % count)))
        parts.append((all_pts, np.array(fan, dtype=np.int32)))
    reader.close()
    return concat_triangles(parts)


def concat_triangles(parts):
    if not parts:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32)
    verts, faces, base = [], [], 0
    for pts, tri in parts:
        verts.append(pts)
        faces.append(tri + base)
        base += len(pts)
    return np.concatenate(verts), np.concatenate(faces)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    dem = load_dem() * np.float32(RELIEF_GAIN)
    sample = sampler(dem)
    terrain_pts, terrain_idx, terrain_uv, terrain_nrm = terrain_mesh(dem)
    wheat = bake(sample, CACHE)
    river_pts, river_idx = read_river()
    pond_pts, pond_idx = read_ponds(sample)
    trees = read_trees()
    trees_z = sample(trees[:, 0], trees[:, 1])

    out = CACHE / "field.npz"
    np.savez_compressed(
        out,
        dem=dem,
        terrain_pts=terrain_pts,
        terrain_idx=terrain_idx,
        terrain_uv=terrain_uv,
        terrain_nrm=terrain_nrm,
        river_pts=river_pts,
        river_idx=river_idx,
        pond_pts=pond_pts,
        pond_idx=pond_idx,
        trees=trees,
        trees_z=trees_z.astype(np.float32),
        **wheat,
    )
    print(f"terrain {terrain_pts.shape[0]} pts")
    print(out)


if __name__ == "__main__":
    main()
