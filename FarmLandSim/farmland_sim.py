# -*- coding: utf-8 -*-
"""FarmLandSim：用 Isaac Sim 6.2 打开 GIS 农田，并让拖拉机沿麦垄收割。

坐标：X 东、Y 北、Z 上，米。锚点在田块中心，地面高程为 0。
"""

from __future__ import annotations

import argparse
import ctypes
import math
import os
import sys
from pathlib import Path


def _preload_system_crt() -> None:
    """先加载系统 MSVC 运行库，避免 Kit 自带的旧版 msvcp140 在启动时崩溃。"""
    system = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
    for name in ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll"):
        path = os.path.join(system, name)
        if os.path.isfile(path):
            ctypes.WinDLL(path)


_preload_system_crt()

INSIDE_KIT = "omni.kit.app" in sys.modules

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache" / "field.npz"
GIS_TEXTURE = ROOT.parent / "GIS Data" / "soil_texture.png"
SCENE_PATH = ROOT / "scenes" / "farmland_harvest.usd"

parser = argparse.ArgumentParser(description="FarmLandSim wheat harvest in Isaac Sim 6.2")
parser.add_argument("--headless", action="store_true")
parser.add_argument("--seconds", type=float, default=0.0, help="收割演示秒数。0 表示一直开到窗口关闭。")
parser.add_argument("--screenshot", default="")
args, _unknown = parser.parse_known_args()

simulation_app = None
if not INSIDE_KIT:
    from isaacsim import SimulationApp

    experience = os.path.join(os.environ["EXP_PATH"], "isaacsim.exp.full.kit")
    simulation_app = SimulationApp(
        {
            "headless": args.headless,
            "renderer": "RayTracedLighting",
            "active_gpu": 0,
            "multi_gpu": False,
            "width": 1600,
            "height": 900,
            "anti_aliasing": 1,
        },
        experience=experience,
    )

import numpy as np
import omni.kit.app
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

from autopilot import LATERAL_MPS, bypass_offset
from farm_layout import HARVEST_MPS, ROW_PITCH, TRACK, WHEEL_WIDTH

ANCHOR_LAT = 33.9682
ANCHOR_LON = 113.7124
ANCHOR_ALT = 64.0
HEADER_REACH = 2.6
TURN_SECONDS = 4.4


def _enable(name: str) -> None:
    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(name, True)


def _vec3(array: np.ndarray):
    data = np.ascontiguousarray(array, dtype=np.float32)
    if hasattr(Vt.Vec3fArray, "FromNumpy"):
        return Vt.Vec3fArray.FromNumpy(data)
    return Vt.Vec3fArray([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in data])


def _vec2(array: np.ndarray):
    data = np.ascontiguousarray(array, dtype=np.float32)
    if hasattr(Vt.Vec2fArray, "FromNumpy"):
        return Vt.Vec2fArray.FromNumpy(data)
    return Vt.Vec2fArray([Gf.Vec2f(float(p[0]), float(p[1])) for p in data])


def _ints(array: np.ndarray):
    data = np.ascontiguousarray(array, dtype=np.int32).reshape(-1)
    if hasattr(Vt.IntArray, "FromNumpy"):
        return Vt.IntArray.FromNumpy(data)
    return Vt.IntArray(data.tolist())


def _int64(array: np.ndarray):
    data = np.ascontiguousarray(array, dtype=np.int64).reshape(-1)
    if hasattr(Vt.Int64Array, "FromNumpy"):
        return Vt.Int64Array.FromNumpy(data)
    return Vt.Int64Array(data.tolist())


def _quath(yaw: np.ndarray):
    half = np.asarray(yaw, dtype=np.float64) * 0.5
    real = np.cos(half)
    imag = np.sin(half)
    return Vt.QuathArray(
        [Gf.Quath(float(w), 0.0, 0.0, float(z)) for w, z in zip(real, imag)]
    )


def _v3f(values) -> Gf.Vec3f:
    return Gf.Vec3f(float(values[0]), float(values[1]), float(values[2]))


def _visibility(prim, visible: bool) -> None:
    imageable = UsdGeom.Imageable(prim)
    if visible:
        imageable.MakeVisible()
    else:
        imageable.MakeInvisible()


def _mesh(stage, path, pts, faces, color, normals=None, uvs=None):
    if len(faces) == 0 or len(pts) == 0:
        return None
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(_vec3(pts))
    mesh.CreateFaceVertexCountsAttr(_ints(np.full(len(faces), faces.shape[1], dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(_ints(faces))
    mesh.CreateDisplayColorAttr([_v3f(color)])
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    lo = np.min(pts, axis=0)
    hi = np.max(pts, axis=0)
    mesh.CreateExtentAttr([_v3f(lo), _v3f(hi)])
    if normals is not None:
        primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "normals", Sdf.ValueTypeNames.Normal3fArray, UsdGeom.Tokens.vertex
        )
        primvar.Set(_vec3(normals))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    if uvs is not None:
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set(_vec2(uvs))
    return mesh


def _bind_water(stage, mesh):
    """河流和池塘共用一块蓝绿色水面。"""
    if mesh is None:
        return
    material = UsdShade.Material.Define(stage, "/World/Looks/Water")
    surface = UsdShade.Shader.Define(stage, "/World/Looks/Water/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.16, 0.74, 0.70))
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.28)
    surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    surface.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(material)


def _bind_soil(stage, mesh):
    looks = UsdGeom.Scope.Define(stage, "/World/Looks")
    del looks
    material = UsdShade.Material.Define(stage, "/World/Looks/Soil")
    surface = UsdShade.Shader.Define(stage, "/World/Looks/Soil/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.92)
    surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    reader = UsdShade.Shader.Define(stage, "/World/Looks/Soil/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    texture = UsdShade.Shader.Define(stage, "/World/Looks/Soil/Diffuse")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(GIS_TEXTURE)))
    texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
    surface.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(material)


def _bind_cutout(stage, mesh, texture_path: Path, name: str):
    """OmniPBR 按透明度裁切，麦穗卡片的空白处不再变成黑块。"""
    material = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
    shader = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/Shader")
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    asset = Sdf.AssetPath(str(texture_path))
    shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(asset)
    shader.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0, 1.0, 1.0))
    shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.72)
    shader.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("enable_opacity", Sdf.ValueTypeNames.Bool).Set(True)
    shader.CreateInput("enable_opacity_texture", Sdf.ValueTypeNames.Bool).Set(True)
    shader.CreateInput("opacity_texture", Sdf.ValueTypeNames.Asset).Set(asset)
    shader.CreateInput("opacity_mode", Sdf.ValueTypeNames.Int).Set(0)
    shader.CreateInput("opacity_threshold", Sdf.ValueTypeNames.Float).Set(0.15)
    shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
    UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(material)


def _collision(prim):
    UsdPhysics.CollisionAPI.Apply(prim)
    mesh_api = UsdPhysics.MeshCollisionAPI.Apply(prim)
    mesh_api.CreateApproximationAttr("none")


def _apply_anchor(stage):
    world = stage.GetPrimAtPath("/World")
    try:
        _enable("omni.usd.schema.geospatial")
    except Exception as exc:
        print(f"[FarmLandSim] geospatial extension: {exc}", flush=True)
    position = Gf.Vec3d(ANCHOR_LAT, ANCHOR_LON, ANCHOR_ALT)
    try:
        import OmniGeospatial

        api = OmniGeospatial.WGS84ReferencePositionAPI.Apply(world)
        api.CreateReferencePositionAttr().Set(position)
        api.CreateTangentPlaneAttr().Set("ENU")
        api.CreateOrientationAttr().Set(Gf.Vec3d(0.0, 0.0, 0.0))
        print("[FarmLandSim] WGS84ReferencePositionAPI anchored", flush=True)
    except Exception as exc:
        world.CreateAttribute(
            "omni:geospatial:wgs84:reference:referencePosition", Sdf.ValueTypeNames.Double3
        ).Set(position)
        world.CreateAttribute("omni:geospatial:wgs84:reference:tangentPlane", Sdf.ValueTypeNames.Token).Set("ENU")
        world.CreateAttribute(
            "omni:geospatial:wgs84:reference:orientation", Sdf.ValueTypeNames.Double3
        ).Set(Gf.Vec3d(0.0, 0.0, 0.0))
        print(f"[FarmLandSim] authored WGS84 reference attributes ({exc})", flush=True)


def _cube(stage, path, scale, translate, color):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.CreateDisplayColorAttr([_v3f(color)])
    xform = UsdGeom.Xformable(cube.GetPrim())
    xform.AddTranslateOp().Set(Gf.Vec3d(float(translate[0]), float(translate[1]), float(translate[2])))
    xform.AddScaleOp().Set(_v3f(scale))
    return cube


def _cylinder(stage, path, radius, height, axis, translate, color):
    cylinder = UsdGeom.Cylinder.Define(stage, path)
    cylinder.CreateRadiusAttr(radius)
    cylinder.CreateHeightAttr(height)
    cylinder.CreateAxisAttr(axis)
    cylinder.CreateDisplayColorAttr([_v3f(color)])
    UsdGeom.Xformable(cylinder.GetPrim()).AddTranslateOp().Set(
        Gf.Vec3d(float(translate[0]), float(translate[1]), float(translate[2]))
    )
    return cylinder


def _sphere(stage, path, radius, translate, color, scale=None):
    sphere = UsdGeom.Sphere.Define(stage, path)
    sphere.CreateRadiusAttr(radius)
    sphere.CreateDisplayColorAttr([_v3f(color)])
    xform = UsdGeom.Xformable(sphere.GetPrim())
    xform.AddTranslateOp().Set(Gf.Vec3d(float(translate[0]), float(translate[1]), float(translate[2])))
    if scale is not None:
        xform.AddScaleOp().Set(_v3f(scale))
    return sphere


def _cone(stage, path, radius, height, translate, color):
    cone = UsdGeom.Cone.Define(stage, path)
    cone.CreateRadiusAttr(radius)
    cone.CreateHeightAttr(height)
    cone.CreateAxisAttr("Z")
    cone.CreateDisplayColorAttr([_v3f(color)])
    UsdGeom.Xformable(cone.GetPrim()).AddTranslateOp().Set(
        Gf.Vec3d(float(translate[0]), float(translate[1]), float(translate[2]))
    )
    return cone


def _wheel(stage, path, radius, center):
    """轮胎、轮辋和轮毂。轮心距仍是田垄宽度。"""
    _cylinder(stage, f"{path}/Tire", radius, WHEEL_WIDTH, "Y", center, (0.08, 0.08, 0.08))
    _cylinder(stage, f"{path}/Rim", radius * 0.58, WHEEL_WIDTH * 0.55, "Y", center, (0.78, 0.78, 0.80))
    _cylinder(stage, f"{path}/Hub", radius * 0.22, WHEEL_WIDTH * 0.78, "Y", center, (0.25, 0.25, 0.26))


def build_tractor(stage):
    """绿色拖拉机拖着黄色小麦割台，朝 +X 收割。轮距与田垄顶宽一致。"""
    body = UsdGeom.Xform.Define(stage, "/World/Tractor")
    root = "/World/Tractor/Body"
    UsdGeom.Xform.Define(stage, root)
    green = (0.13, 0.36, 0.12)
    hood = (0.18, 0.46, 0.15)
    yellow = (0.95, 0.74, 0.08)
    dark = (0.10, 0.10, 0.10)
    glass = (0.62, 0.80, 0.86)
    parts = {
        "Chassis": ([1.70, 1.15, 0.38], [0.15, 0.0, 0.78], green),
        "Belly": ([1.35, 0.72, 0.16], [0.05, 0.0, 0.58], (0.16, 0.16, 0.15)),
        "Hood": ([1.05, 0.78, 0.40], [0.72, 0.0, 1.18], hood),
        "Nose": ([0.38, 0.62, 0.28], [1.28, 0.0, 1.02], hood),
        "Grille": ([0.05, 0.42, 0.24], [1.48, 0.0, 1.04], dark),
        "Cab": ([0.92, 0.98, 0.92], [-0.22, 0.0, 1.68], glass),
        "CabFrame": ([1.02, 1.08, 0.06], [-0.22, 0.0, 2.16], green),
        "Roof": ([1.18, 1.22, 0.07], [-0.20, 0.0, 2.28], (0.10, 0.28, 0.10)),
        "RearDeck": ([0.70, 1.05, 0.22], [-0.95, 0.0, 1.05], green),
        "Feeder": ([0.72, 0.62, 0.32], [1.62, 0.0, 0.82], yellow),
        "HeaderPan": ([0.78, 2.10, 0.20], [2.28, 0.0, 0.52], yellow),
        "HeaderBack": ([0.10, 2.00, 0.48], [1.92, 0.0, 0.74], (0.86, 0.62, 0.06)),
        "Cutter": ([0.05, 2.16, 0.05], [2.66, 0.0, 0.40], (0.55, 0.55, 0.52)),
        "DividerL": ([0.62, 0.07, 0.16], [2.58, 1.06, 0.58], yellow),
        "DividerR": ([0.62, 0.07, 0.16], [2.58, -1.06, 0.58], yellow),
        "FenderRL": ([0.82, 0.08, 0.14], [-1.05, 0.58, 1.18], green),
        "FenderRR": ([0.82, 0.08, 0.14], [-1.05, -0.58, 1.18], green),
        "StepL": ([0.28, 0.16, 0.06], [0.15, 0.62, 0.62], dark),
        "StepR": ([0.28, 0.16, 0.06], [0.15, -0.62, 0.62], dark),
    }
    for name, (scale, translate, color) in parts.items():
        _cube(stage, f"{root}/{name}", scale, translate, color)
    for name, translate in {
        "PostFL": [-0.58, 0.42, 1.72],
        "PostFR": [-0.58, -0.42, 1.72],
        "PostRL": [0.16, 0.42, 1.72],
        "PostRR": [0.16, -0.42, 1.72],
    }.items():
        _cube(stage, f"{root}/{name}", [0.06, 0.06, 0.85], translate, green)
    _cube(stage, f"{root}/LightL", [0.08, 0.12, 0.10], [1.42, 0.28, 1.22], (0.95, 0.95, 0.82))
    _cube(stage, f"{root}/LightR", [0.08, 0.12, 0.10], [1.42, -0.28, 1.22], (0.95, 0.95, 0.82))
    _cylinder(stage, f"{root}/Auger", 0.11, 1.72, "Y", [2.15, 0.0, 0.60], (0.90, 0.55, 0.08))
    _cylinder(stage, f"{root}/ReelAxle", 0.045, 1.85, "Y", [2.42, 0.0, 1.12], (0.35, 0.35, 0.32))
    for bat, offset in enumerate(((0.0, 0.26), (0.24, 0.0), (0.0, -0.26), (-0.22, 0.0))):
        _cylinder(
            stage,
            f"{root}/ReelBat{bat}",
            0.02,
            1.78,
            "Y",
            [2.42 + offset[0], 0.0, 1.12 + offset[1]],
            (0.72, 0.50, 0.12),
        )
    _cylinder(stage, f"{root}/ReelPlateL", 0.30, 0.04, "Y", [2.42, 0.92, 1.12], (0.45, 0.32, 0.08))
    _cylinder(stage, f"{root}/ReelPlateR", 0.30, 0.04, "Y", [2.42, -0.92, 1.12], (0.45, 0.32, 0.08))
    _cylinder(stage, f"{root}/Exhaust", 0.045, 0.85, "Z", [-0.55, 0.38, 1.55], (0.18, 0.18, 0.18))
    _cylinder(stage, f"{root}/Tank", 0.16, 0.55, "X", [-0.85, 0.42, 1.15], (0.12, 0.32, 0.12))
    half_track = TRACK * 0.5
    _wheel(stage, f"{root}/WheelFL", 0.42, [1.05, half_track, 0.42])
    _wheel(stage, f"{root}/WheelFR", 0.42, [1.05, -half_track, 0.42])
    _wheel(stage, f"{root}/WheelRL", 0.55, [-1.05, half_track, 0.55])
    _wheel(stage, f"{root}/WheelRR", 0.55, [-1.05, -half_track, 0.55])
    xform = UsdGeom.Xformable(body.GetPrim())
    translate = xform.AddTranslateOp()
    orient = xform.AddOrientOp()
    orient.Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    return translate, orient


def _limb(stage, path, radius, start, end, color):
    """一段斜生的树枝。圆柱沿两端连线放置。"""
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    delta = end - start
    length = float(np.linalg.norm(delta))
    if length < 0.08:
        return
    mid = (start + end) * 0.5
    quat = _quat_wxyz_from_look(-delta)
    cylinder = UsdGeom.Cylinder.Define(stage, path)
    cylinder.CreateRadiusAttr(float(radius))
    cylinder.CreateHeightAttr(length)
    cylinder.CreateAxisAttr("Z")
    cylinder.CreateDisplayColorAttr([_v3f(color)])
    xform = UsdGeom.Xformable(cylinder.GetPrim())
    xform.AddTranslateOp().Set(Gf.Vec3d(float(mid[0]), float(mid[1]), float(mid[2])))
    xform.AddOrientOp().Set(Gf.Quatf(*[float(v) for v in quat]))


def build_trees(stage, data):
    """按 GIS 的树高、胸径和树冠画。树干约占全高四成，主枝细于树干，叶子结在枝端。"""
    trees = data["trees"]
    ground = data["trees_z"]
    bark = (0.36, 0.22, 0.12)
    dark_bark = (0.26, 0.16, 0.09)
    for index, (tree, ground_z) in enumerate(zip(trees, ground)):
        x, y, height, crown, trunk_d, trunk_h, poplar = [float(value) for value in tree]
        z = float(ground_z)
        path = f"/World/Trees/Tree_{index:02d}"
        UsdGeom.Xform.Define(stage, path)
        rng = np.random.default_rng(index + 41)
        breast = max(trunk_d * 0.5, 0.07)
        clear = max(trunk_h, height * 0.28)
        _cylinder(stage, path + "/Flare", breast * 1.45, clear * 0.12, "Z", [x, y, z + clear * 0.06], dark_bark)
        _cylinder(stage, path + "/Bole", breast, clear * 0.62, "Z", [x, y, z + clear * 0.40], bark)
        _cylinder(stage, path + "/Leader", breast * 0.58, clear * 0.34, "Z", [x, y, z + clear * 0.84], bark)
        if poplar > 0.5:
            _poplar(stage, path, rng, x, y, z, height, crown, clear, breast, bark)
        else:
            _sophora(stage, path, rng, x, y, z, height, crown, clear, breast, bark)


def _poplar(stage, path, rng, x, y, z, height, crown, clear, breast, bark):
    """窄塔形树冠，短枝贴着树干向上，不横生出冠外。"""
    leaf = ((0.16, 0.42, 0.14), (0.22, 0.50, 0.17), (0.13, 0.36, 0.12))
    crown_h = max(height - clear, crown * 1.4)
    base = z + clear * 0.90
    for layer, (frac, width, stretch) in enumerate(
        ((0.10, 0.38, 1.45), (0.30, 0.55, 1.55), (0.50, 0.48, 1.5), (0.70, 0.32, 1.4), (0.88, 0.16, 1.65))
    ):
        _sphere(
            stage,
            path + f"/Crown{layer}",
            crown * width,
            [x, y, base + crown_h * frac],
            leaf[layer % 3],
            (0.62, 0.62, stretch),
        )
    _cone(stage, path + "/Tip", crown * 0.14, crown_h * 0.22, [x, y, base + crown_h * 0.96], leaf[2])
    for arm in range(8):
        angle = arm * math.tau / 8.0 + float(rng.uniform(-0.12, 0.12))
        length = crown * float(rng.uniform(0.28, 0.42))
        start = np.array([x, y, base + crown_h * float(rng.uniform(0.02, 0.28))])
        end = start + np.array([math.cos(angle) * length * 0.42, math.sin(angle) * length * 0.42, length * 0.9])
        _limb(stage, path + f"/Limb{arm}", breast * 0.16, start, end, bark)


def _sophora(stage, path, rng, x, y, z, height, crown, clear, breast, bark):
    """主枝撑起圆冠，细枝伸出，小叶簇落在树冠外缘。"""
    leaf = ((0.34, 0.50, 0.15), (0.42, 0.56, 0.17), (0.28, 0.44, 0.13), (0.48, 0.60, 0.20))
    crown_h = max(height - clear, crown * 1.15)
    center_z = z + clear + crown_h * 0.42
    _sphere(
        stage,
        path + "/Canopy",
        crown * 0.34,
        [x, y, center_z],
        (0.26, 0.40, 0.12),
        (1.0, 1.0, 0.72),
    )
    clump = 0
    for arm in range(6):
        angle = arm * math.tau / 6.0 + float(rng.uniform(-0.18, 0.18))
        start = np.array([x, y, z + clear * 0.92])
        end = np.array(
            [
                x + math.cos(angle) * crown * 0.58,
                y + math.sin(angle) * crown * 0.58,
                center_z + float(rng.uniform(-0.12, 0.18)) * crown,
            ]
        )
        _limb(stage, path + f"/Limb{arm}", breast * 0.22, start, end, bark)
        for side in (-1.0, 1.0):
            twig = end + np.array(
                [
                    math.cos(angle + side * 0.55) * crown * 0.30,
                    math.sin(angle + side * 0.55) * crown * 0.30,
                    crown * float(rng.uniform(0.04, 0.16)),
                ]
            )
            _limb(stage, path + f"/Twig{clump}", breast * 0.09, end, twig, bark)
            _sphere(
                stage,
                path + f"/Leaf{clump}",
                crown * 0.18,
                twig,
                leaf[clump % 4],
                (1.0, 0.9, 0.7),
            )
            clump += 1


def _sample(dem, x, y):
    height, width = dem.shape
    col = min(max(x + 500.0, 0.0), width - 1.001)
    row = min(max(400.0 - y, 0.0), height - 1.001)
    c0 = int(math.floor(col))
    r0 = int(math.floor(row))
    c1 = min(c0 + 1, width - 1)
    r1 = min(r0 + 1, height - 1)
    tc = col - c0
    tr = row - r0
    return float(
        dem[r0, c0] * (1.0 - tc) * (1.0 - tr)
        + dem[r0, c1] * tc * (1.0 - tr)
        + dem[r1, c0] * (1.0 - tc) * tr
        + dem[r1, c1] * tc * tr
    )


def _quat_wxyz_from_look(direction: np.ndarray) -> np.ndarray:
    forward = np.asarray(direction, dtype=np.float64)
    forward /= np.linalg.norm(forward)
    z_axis = -forward
    up = np.array([0.0, 0.0, 1.0])
    x_axis = np.cross(up, z_axis)
    if np.linalg.norm(x_axis) < 1e-8:
        x_axis = np.array([1.0, 0.0, 0.0])
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    rotation = np.stack([x_axis, y_axis, z_axis], axis=1)
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (rotation[2, 1] - rotation[1, 2]) / scale
        y = (rotation[0, 2] - rotation[2, 0]) / scale
        z = (rotation[1, 0] - rotation[0, 1]) / scale
    else:
        w, x, y, z = 1.0, 0.0, 0.0, 0.0
    quat = np.array([w, x, y, z], dtype=np.float64)
    quat /= np.linalg.norm(quat)
    return quat


def _set_xform(translate_op, orient_op, position, quat):
    translate_op.Set(Gf.Vec3d(float(position[0]), float(position[1]), float(position[2])))
    orient_op.Set(Gf.Quatf(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])))


def _add_tris(points, indices, corners):
    start = len(points)
    points.extend(corners)
    indices.extend((start, start + 1, start + 2))


def _tuft_mesh(stubble: bool):
    """一小丛麦秆。麦穗下弯，并带芒。留茬只有被割断的短秆。"""
    rng = np.random.default_rng(29 if stubble else 11)
    stem_pts, stem_idx = [], []
    ear_pts, ear_idx = [], []
    count = 5 if stubble else 8
    for _ in range(count):
        angle = float(rng.uniform(0.0, math.tau))
        radius = float(rng.uniform(0.006, 0.05))
        base = np.array([math.cos(angle) * radius, math.sin(angle) * radius])
        direction = np.array([math.cos(angle + 0.6), math.sin(angle + 0.6)])
        side = np.array([-direction[1], direction[0]])
        lean = float(rng.uniform(0.02, 0.1))
        height = float(rng.uniform(0.08, 0.14) if stubble else rng.uniform(0.76, 1.0))
        segments = 2 if stubble else 3

        def spine(t, stem_h=height, stem_base=base, stem_dir=direction, stem_lean=lean):
            droop = 0.0 if stubble else 0.12 * max(t - 0.58, 0.0) ** 2
            xy = stem_base + stem_dir * (stem_lean * t)
            return xy, stem_h * t - droop

        for segment in range(segments):
            t0 = segment / segments
            t1 = (segment + 1) / segments
            xy0, z0 = spine(t0)
            xy1, z1 = spine(t1)
            w0 = 0.016 * (1.0 - 0.35 * t0)
            w1 = 0.016 * (1.0 - 0.35 * t1)
            corners = [
                [*(xy0 - side * w0), z0],
                [*(xy0 + side * w0), z0],
                [*(xy1 + side * w1), z1],
                [*(xy1 - side * w1), z1],
            ]
            _add_tris(stem_pts, stem_idx, corners[0:3])
            _add_tris(stem_pts, stem_idx, [corners[0], corners[2], corners[3]])
        if stubble:
            xy, z = spine(1.0)
            cap = 0.008
            _add_tris(
                stem_pts,
                stem_idx,
                [[*(xy - side * cap), z], [*(xy + side * cap), z], [*(xy), z + 0.004]],
            )
            continue
        xy, z = spine(1.0)
        ear_len = float(rng.uniform(0.13, 0.18))
        ear_w = 0.034
        tip = xy + direction * 0.045
        tip_z = z + ear_len * 0.75
        ear = [
            [*(xy - side * ear_w * 0.35), z],
            [*(xy + side * ear_w * 0.35), z],
            [*(tip + side * ear_w), z + ear_len * 0.25],
            [*(tip - side * 0.004), tip_z],
        ]
        _add_tris(ear_pts, ear_idx, ear[0:3])
        _add_tris(ear_pts, ear_idx, [ear[0], ear[2], ear[3]])
        for awn in range(4):
            along = 0.25 + awn * 0.18
            origin = xy * (1.0 - along) + tip * along
            origin_z = z + ear_len * along
            flick = side * (0.012 + awn * 0.008) * (1 if awn % 2 == 0 else -1)
            _add_tris(
                ear_pts,
                ear_idx,
                [
                    [*origin, origin_z],
                    [*(origin + flick), origin_z + 0.01],
                    [*(origin + direction * 0.01 + flick * 1.8), origin_z + 0.055],
                ],
            )
    stems = np.asarray(stem_pts, dtype=np.float32).reshape(-1, 3)
    stem_faces = np.asarray(stem_idx, dtype=np.int32).reshape(-1, 3)
    if ear_pts:
        ears = np.asarray(ear_pts, dtype=np.float32).reshape(-1, 3)
        ear_faces = np.asarray(ear_idx, dtype=np.int32).reshape(-1, 3)
    else:
        ears = np.zeros((0, 3), np.float32)
        ear_faces = np.zeros((0, 3), np.int32)
    return stems, stem_faces, ears, ear_faces


def _harvest_card_chunks(stage, data, texture: Path):
    if "harvest_card_pts" not in data or len(data["harvest_card_pts"]) == 0:
        return []
    points = np.asarray(data["harvest_card_pts"])
    faces = np.asarray(data["harvest_card_idx"])
    uvs = np.asarray(data["harvest_card_uv"])
    anchor_x = points[faces[:, 0], 0]
    anchor_y = points[faces[:, 0], 1]
    bins = np.round(anchor_y / ROW_PITCH).astype(np.int32) * 100000 + np.floor(anchor_x / 4.0).astype(np.int32)
    chunks = []
    for index, bin_id in enumerate(np.unique(bins)):
        chosen = faces[bins == bin_id]
        used = np.unique(chosen)
        remap = np.full(len(points), -1, np.int32)
        remap[used] = np.arange(len(used), dtype=np.int32)
        mesh = _mesh(
            stage,
            f"/World/Wheat/HarvestCards/Cut_{index:03d}",
            points[used],
            remap[chosen],
            (1.0, 0.86, 0.10),
            uvs=uvs[used],
        )
        _bind_cutout(stage, mesh, texture, "WheatCard")
        taken = bins == bin_id
        chunks.append(
            {
                "xy": (float(anchor_x[taken].mean()), float(anchor_y[taken].mean())),
                "prim": mesh.GetPrim(),
                "gone": False,
            }
        )
    return chunks


def _instancer(stage, path, positions, yaw, scale, stubble: bool):
    instancer = UsdGeom.PointInstancer.Define(stage, path)
    prototype = UsdGeom.Xform.Define(stage, f"{path}/Proto")
    stems, stem_faces, ears, ear_faces = _tuft_mesh(stubble)
    stem_color = (0.98, 0.84, 0.16) if stubble else (1.0, 0.86, 0.08)
    _mesh(stage, f"{path}/Proto/Stems", stems, stem_faces, stem_color)
    if len(ears):
        _mesh(stage, f"{path}/Proto/Ears", ears, ear_faces, (1.0, 0.92, 0.16))
    instancer.CreatePrototypesRel().SetTargets([prototype.GetPrim().GetPath()])
    instancer.CreatePositionsAttr(_vec3(positions))
    instancer.CreateScalesAttr(_vec3(scale))
    instancer.CreateOrientationsAttr(_quath(yaw))
    instancer.CreateProtoIndicesAttr(_ints(np.zeros(len(positions), dtype=np.int32)))
    hidden = instancer.CreateInvisibleIdsAttr()
    return hidden


def build_scene(data):
    _enable("omni.usd.schema.geospatial")
    omni.usd.get_context().new_stage()
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    _apply_anchor(stage)

    physics = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
    physics.CreateGravityMagnitudeAttr(9.81)

    sun = UsdLux.DistantLight.Define(stage, "/World/Lights/Sun")
    sun.CreateIntensityAttr(3500.0)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.95, 0.86))
    sun.CreateAngleAttr(0.53)
    sun_quat = _quat_wxyz_from_look(np.array([-0.82, -0.28, -0.46]))
    sun_xf = UsdGeom.Xformable(sun.GetPrim())
    sun_orient = sun_xf.AddOrientOp()
    sun_orient.Set(Gf.Quatf(*[float(v) for v in sun_quat]))
    sky = UsdLux.DomeLight.Define(stage, "/World/Lights/Sky")
    sky.CreateIntensityAttr(620.0)
    sky.CreateColorAttr(Gf.Vec3f(0.62, 0.76, 0.95))

    print("[FarmLandSim] terrain", flush=True)
    soil = _mesh(
        stage,
        "/World/Terrain/Soil",
        data["terrain_pts"],
        data["terrain_idx"],
        (0.62, 0.48, 0.30),
        normals=data["terrain_nrm"],
        uvs=data["terrain_uv"],
    )
    _bind_soil(stage, soil)
    _collision(soil.GetPrim())

    print("[FarmLandSim] ridges and wheat", flush=True)
    if len(data["ridge_pts"]):
        ridges = _mesh(
            stage,
            "/World/Field/Ridges",
            data["ridge_pts"],
            data["ridge_idx"],
            (0.55, 0.40, 0.24),
            uvs=data["ridge_uv"],
        )
        _bind_soil(stage, ridges)
    wheat_card = ROOT / "cache" / "wheat_card.png"
    if len(data["card_pts"]):
        cards = _mesh(
            stage,
            "/World/Wheat/Cards",
            data["card_pts"],
            data["card_idx"],
            (1.0, 0.86, 0.10),
            uvs=data["card_uv"],
        )
        _bind_cutout(stage, cards, wheat_card, "WheatCard")
    card_chunks = _harvest_card_chunks(stage, data, wheat_card)
    if len(data["plant_pos"]):
        _instancer(stage, "/World/Wheat/Nearby", data["plant_pos"], data["plant_yaw"], data["plant_scale"], False)
    stand_hide = None
    stub_hide = None
    plant_xy = np.zeros((0, 2), np.float64)
    if len(data["cut_pos"]):
        plant_xy = np.asarray(data["cut_pos"][:, :2], dtype=np.float64)
        stand_hide = _instancer(stage, "/World/Wheat/Harvest", data["cut_pos"], data["cut_yaw"], data["cut_scale"], False)
        stub_hide = _instancer(stage, "/World/Wheat/Stubble", data["cut_pos"], data["cut_yaw"], data["cut_scale"], True)
        stub_hide.Set(_int64(np.arange(len(plant_xy), dtype=np.int64)))

    print("[FarmLandSim] water and trees", flush=True)
    water = (0.16, 0.74, 0.70)
    if len(data["river_pts"]):
        _bind_water(stage, _mesh(stage, "/World/Water/River", data["river_pts"], data["river_idx"], water))
    if len(data["pond_pts"]):
        _bind_water(stage, _mesh(stage, "/World/Water/Ponds", data["pond_pts"], data["pond_idx"], water))
    build_trees(stage, data)

    bounds = np.asarray(data["work_bounds"], dtype=np.float64)
    trees = np.asarray(data["trees"], dtype=np.float64)
    translate, orient = build_tractor(stage)
    chase = UsdGeom.Camera.Define(stage, "/World/Cameras/Chase")
    chase.CreateFocalLengthAttr(22.0)
    chase.CreateClippingRangeAttr(Gf.Vec2f(0.25, 800.0))
    chase_xf = UsdGeom.Xformable(chase.GetPrim())
    chase_t = chase_xf.AddTranslateOp()
    chase_o = chase_xf.AddOrientOp()
    overview = UsdGeom.Camera.Define(stage, "/World/Cameras/Overview")
    overview.CreateFocalLengthAttr(14.0)
    overview.CreateClippingRangeAttr(Gf.Vec2f(0.5, 2500.0))

    return {
        "stage": stage,
        "dem": data["dem"],
        "translate": translate,
        "orient": orient,
        "chase_t": chase_t,
        "chase_o": chase_o,
        "x": float(bounds[0, 1]),
        "y": float(bounds[0, 0]),
        "row_y": float(bounds[0, 0]),
        "yaw": 0.0,
        "speed": 0.0,
        "direction": 1.0,
        "mode": "harvest",
        "row_i": 0,
        "bounds": bounds,
        "turn_p": 0.0,
        "turn_x": 0.0,
        "turn_y": 0.0,
        "turn_yaw": 0.0,
        "turn_pitch": ROW_PITCH,
        "tree_note": False,
        "trees": np.column_stack([trees[:, 0], trees[:, 1], trees[:, 3]]),
        "river_xy": np.asarray(data["river_pts"][::6, :2], dtype=np.float64),
        "plant_xy": plant_xy,
        "cut_mask": np.zeros(len(plant_xy), dtype=bool),
        "cut_count": -1,
        "cut_tick": 0,
        "stand_hide": stand_hide,
        "stub_hide": stub_hide,
        "card_chunks": card_chunks,
    }


def _row_limit(state):
    """本垄只在地头或河边结束。树冠不作为停车点。"""
    direction = state["direction"]
    row = state["bounds"][state["row_i"]]
    return float(row[2] if direction > 0 else row[1])


def _begin_turn(state):
    if state["row_i"] + 1 >= len(state["bounds"]):
        state["mode"] = "done"
        state["speed"] = 0.0
        print("[FarmLandSim] 作业完成", flush=True)
        return
    state["mode"] = "turn"
    state["turn_p"] = 0.0
    state["turn_x"] = state["x"]
    state["turn_y"] = state["y"]
    state["turn_yaw"] = state["yaw"]
    nxt = state["bounds"][state["row_i"] + 1]
    state["turn_pitch"] = float(nxt[0] - state["turn_y"])
    where = "河边" if state["direction"] > 0 else "地头"
    print(f"[FarmLandSim] {where}掉头，下一条垄 y={nxt[0]:.1f}", flush=True)


def _step_mission(state, dt):
    if state["mode"] == "done":
        return
    if state["mode"] == "turn":
        state["turn_p"] = min(1.0, state["turn_p"] + dt / TURN_SECONDS)
        p = state["turn_p"]
        bulge = 5.2 * math.sin(math.pi * p)
        state["x"] = state["turn_x"] + state["direction"] * bulge
        state["y"] = state["turn_y"] + state["turn_pitch"] * p
        state["yaw"] = state["turn_yaw"] + math.pi * p
        if p >= 1.0:
            state["row_i"] += 1
            state["direction"] *= -1.0
            state["yaw"] = 0.0 if state["direction"] > 0 else math.pi
            state["y"] = float(state["bounds"][state["row_i"], 0])
            state["row_y"] = state["y"]
            state["mode"] = "harvest"
            state["tree_note"] = False
            state["speed"] = 0.8
        return
    limit = _row_limit(state)
    gap = (limit - state["x"]) * state["direction"]
    if gap < 0.7:
        _begin_turn(state)
        return
    if gap < 9.0:
        state["speed"] = max(0.8, HARVEST_MPS * gap / 9.0)
    else:
        state["speed"] = min(HARVEST_MPS, state["speed"] + 1.4 * dt)
    row_y = float(state["bounds"][state["row_i"], 0])
    offset, reason = bypass_offset(state["x"], row_y, state["trees"])
    if reason == "tree" and not state["tree_note"]:
        state["tree_note"] = True
        print("[FarmLandSim] 绕过树冠，沿当前垄继续收割", flush=True)
    elif reason != "tree":
        state["tree_note"] = False
    target_y = row_y + offset
    lat = max(-LATERAL_MPS * dt, min(LATERAL_MPS * dt, target_y - state["y"]))
    dx = state["direction"] * state["speed"] * dt
    state["y"] += lat
    state["x"] += dx
    state["row_y"] = row_y
    if abs(dx) > 1e-6:
        state["yaw"] = math.atan2(lat, dx)


def _cut_wheat(state):
    if state["mode"] != "harvest" or len(state["plant_xy"]) == 0 or state["stand_hide"] is None:
        return
    if abs(state["y"] - state["row_y"]) > 0.75:
        return
    fx, fy = math.cos(state["yaw"]), math.sin(state["yaw"])
    hx = state["x"] + fx * HEADER_REACH
    hy = state["y"] + fy * HEADER_REACH
    rx, ry = fy, -fx
    rel = state["plant_xy"] - np.array([hx, hy])
    along = rel[:, 0] * fx + rel[:, 1] * fy
    lateral = rel[:, 0] * rx + rel[:, 1] * ry
    hit = (along < 0.4) & (along > -6.0) & (np.abs(lateral) < 1.15)
    if np.any(hit):
        state["cut_mask"][hit] = True
    for chunk in state["card_chunks"]:
        if chunk["gone"]:
            continue
        cx, cy = chunk["xy"]
        along_c = (cx - hx) * fx + (cy - hy) * fy
        lateral_c = (cx - hx) * rx + (cy - hy) * ry
        if -6.0 < along_c < 0.8 and abs(lateral_c) < 1.35:
            _visibility(chunk["prim"], False)
            chunk["gone"] = True
    count = int(state["cut_mask"].sum())
    state["cut_tick"] += 1
    if count == state["cut_count"] or state["cut_tick"] % 5 != 0:
        return
    state["cut_count"] = count
    state["stand_hide"].Set(_int64(np.flatnonzero(state["cut_mask"])))
    state["stub_hide"].Set(_int64(np.flatnonzero(~state["cut_mask"])))


def _place(state):
    x = state["x"]
    y = state["y"]
    z = _sample(state["dem"], x, y)
    yaw = state["yaw"]
    state["translate"].Set(Gf.Vec3d(x, y, z))
    state["orient"].Set(Gf.Quatf(math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5)))
    forward = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    right = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
    pos = np.array([x, y, z])
    eye = pos - forward * 14.0 + right * 3.6
    eye[2] += 6.2
    target = pos + forward * 8.0
    target[2] += 1.1
    quat = _quat_wxyz_from_look(target - eye)
    _set_xform(state["chase_t"], state["chase_o"], eye, quat)
    _cut_wheat(state)


def _aim_camera(path):
    try:
        import omni.kit.viewport.utility as viewport_utils

        viewport = viewport_utils.get_active_viewport()
        if viewport is not None:
            viewport.camera_path = path
    except Exception as exc:
        print(f"[FarmLandSim] viewport camera: {exc}", flush=True)


def _aim_chase():
    _aim_camera("/World/Cameras/Chase")


def _capture(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import omni.kit.viewport.utility as viewport_utils

        viewport = viewport_utils.get_active_viewport()
        if viewport is None:
            print("[FarmLandSim] no viewport to capture", flush=True)
            return
        viewport_utils.capture_viewport_to_file(viewport, str(path))
        print(f"[FarmLandSim] screenshot requested {path}", flush=True)
    except Exception as exc:
        print(f"[FarmLandSim] screenshot failed: {exc}", flush=True)


def main():
    if not CACHE.is_file():
        raise SystemExit(f"缺少 {CACHE}。请先运行 prepare_field.py")
    data = np.load(CACHE)
    state = build_scene(data)
    _place(state)
    overview_eye = np.array([state["x"] + 40.0, state["y"] - 70.0, 42.0])
    overview_target = np.array([state["x"] + 80.0, state["y"] + 6.0, 0.5])
    overview_quat = _quat_wxyz_from_look(overview_target - overview_eye)
    overview = UsdGeom.Xformable(state["stage"].GetPrimAtPath("/World/Cameras/Overview"))
    overview.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in overview_eye]))
    overview.AddOrientOp().Set(Gf.Quatf(*[float(v) for v in overview_quat]))
    SCENE_PATH.parent.mkdir(parents=True, exist_ok=True)
    state["stage"].GetRootLayer().Export(str(SCENE_PATH))
    print(f"[FarmLandSim] saved {SCENE_PATH}", flush=True)
    for _ in range(24):
        simulation_app.update()
    _aim_chase()

    limit = args.seconds if args.seconds > 0.0 else (12.0 if args.headless else 0.0)
    shot = Path(args.screenshot) if args.screenshot else ROOT / "output" / "harvest.png"
    elapsed = 0.0
    captured = False
    print(
        f"[FarmLandSim] 地边起步 x={state['x']:.1f} y={state['y']:.1f}，"
        f"共 {len(state['bounds'])} 条垄",
        flush=True,
    )
    while simulation_app.is_running():
        simulation_app.update()
        dt = 1.0 / 60.0
        elapsed += dt
        _step_mission(state, dt)
        _place(state)
        avoiding = state["tree_note"] and abs(state["x"] + 265.0) < 5.0 and state["mode"] == "harvest"
        if not captured and (avoiding or (limit > 0.0 and elapsed >= limit - 0.05)):
            print(
                f"[FarmLandSim] 记录 x={state['x']:.1f} y={state['y']:.1f} "
                f"yaw={state['yaw']:.2f} mode={state['mode']}",
                flush=True,
            )
            _capture(shot)
            captured = True
            for _ in range(36):
                simulation_app.update()
                _place(state)
        if limit > 0.0 and elapsed >= limit:
            break
    if args.headless:
        simulation_app.close()


if __name__ == "__main__":
    main()
