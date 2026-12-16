# FarmLand

本项目把一块真实麦田搬进 NVIDIA Isaac Sim 6.2.0，用来训练智能农机模型。田块不是在仿真器里随便搭的一块平地：范围、起伏、土壤、河流、池塘、树木和即将收割的小麦都来自这块田的 GIS，再写入舞台。

案例里的作业是收割。拖拉机挂接割台，从西边地头起步，沿垄收割，绕过树冠，在河边或地头掉头后继续作业。车体、割台、麦株和树干在舞台中按 GIS 位置生成，位姿可以换回该田的经纬度，供定位和规控模型使用。

## 效果

拖拉机向西行驶，从国槐树冠南侧绕过，割过的垄留下短茬，相邻垄的小麦仍立着。

![拖拉机绕开树冠，沿当前垄继续收割](docs/images/harvest.png)

下图是同一块田的平面总览。高程晕渲放大了 2.5 倍，只为看清起伏；`dem.tif` 本身不夸大。仿真里的河流和池塘为蓝绿色，小麦为亮黄色，地面贴的是土壤纹理，不是这张示意图的配色。

![1000 m × 800 m 麦田平面总览](docs/images/field_overview.png)

下图从斜侧看同一块地面。源 DEM 高程约 −6.04 … +0.30 m。舞台按这份起伏的形状放大 4 倍，锚点仍为 0，河沟、坡地和三口池塘才看得出来。静图又把高度再拉开一些，只为在平面上看清起伏；舞台用的是源高程的 4 倍，不是图上的额外拉伸。

![按 DEM 放大后的地形起伏](docs/images/terrain.png)

## 场景

| 项 | 内容 |
| --- | --- |
| 田块 | 1000 m × 800 m，长边东西向 |
| 坐标 | X 东、Y 北、Z 上，米。原点在田块中心，地面高程为 0 |
| 锚点 | 河南省许昌市西南冬小麦区，33.9682°N，113.7124°E，正常高 64.0 m |
| 地形 | 形状来自 DEM。源数据开阔地坡度大多在 3° 以内。舞台高程为源高程的 4 倍，锚点仍为 0 |
| 作物 | 即将收割的小麦，远近都是亮黄色 |
| 地面 | 土壤纹理，0.25 m，4000 × 3200 |
| 水体 | 一条南北向河流，三口池塘，水面为蓝绿色 |
| 树木 | 20 棵杨树和国槐。树干约占全高四成，胸径按 GIS；杨树是窄塔冠，国槐分出主枝，叶簇结在冠缘 |
| 农机 | 绿色拖拉机，黄色割台、拨禾轮和搅龙 |

仿真使用的垄距按这台拖拉机确定，与 `GIS Data/wheat_rows.shp` 里的 2.0 m 源数据不是同一套间距。

| 项 | 值 |
| --- | --- |
| 轮宽 | 0.32 m |
| 左右轮距 | 1.64 m |
| 垄顶宽度 | 与轮距相同，1.64 m |
| 垄间净空 | 轮宽的 1.5 倍，0.48 m |
| 垄距 | 2.12 m |
| 作业垄 | y = 2.12、4.24、6.36、8.48 m |
| 作业范围 | x = −476 m 至河边 x = 126 m |
| 收割速度 | 3.6 m/s |

作业垄西边从地头起步，向东收到河边掉头，向西收到地头掉头。途中的国槐在 (−265 m, 7.2 m)，树冠半径约 2.8 m。车体会横向让开树冠和挡路的池塘，回到原垄后继续收割，不在树前停车。

## GIS Data

`GIS Data` 是这块真实麦田的空间数据，也是仿真环境的输入。`prepare_field.py` 读取这些文件，生成地面、水面和小麦网格；`farmland_sim.py` 再把它们放进 Isaac Sim。更换或更新 GIS 后重新运行，舞台里的田就会跟着变。

坐标已经是相对田块中心的米：X 向东，Y 向北，Z 向上。锚点地面高程为 0，GIS 里的 GNSS 高程用 `64 + z`。经纬度由锚点处的 WGS84 局部横轴墨卡托反算。舞台里的地面、河面和树根使用这份高程的 4 倍；把舞台高程换回 GNSS 时，用 `64 + z / 4`。

| 输入 | 文件 | 进入仿真后 |
| --- | --- | --- |
| 田块边界 | `field_boundary` | 1000 m × 800 m 的作业范围 |
| 东西田头 | `headland` | 地头转弯空地，各宽 16 m |
| 南侧土路 | `field_road` | 田边道路，河道处断开 |
| 地面高程 | `dem.tif` | 地面三角网。源数据 1 m 网格，高程约 −6.04 … +0.30 m。舞台乘以 4，锚点仍为 0 |
| 土壤纹理 | `soil_texture.png` | 贴在地面上的旱地土壤，不含麦株 |
| 穿田河 | `river`、`river_centerline` | 蓝绿色水面。河宽约 19.6 m，中心线带水面高程 |
| 池塘 | `ponds` | 三口池塘的蓝绿色水面：一号塘、二号塘、三号塘 |
| 树木 | `trees` | 20 棵的位置、树高、胸径、枝下高和树冠。舞台据此分开画树干、树枝和树叶，避障仍用树冠半径 |
| 种植范围 | `crop_area` | 扣除河岸、池塘和树冠之后的麦田 |
| 麦垄 | `wheat_rows` | 东西向垄中线。源数据垄距 2.0 m，遇河、塘、树冠断开 |
| 字段说明 | `farm_metadata.json`、`GISData_ReadMe.md` | 锚点、投影、图层属性和统计 |

每个 Shapefile 都带 `.shp`、`.shx`、`.dbf`、`.prj`、`.cpg`。属性为 UTF-8。图层字段、河塘高程和单株树木的完整说明见 [GIS Data/GISData_ReadMe.md](GIS%20Data/GISData_ReadMe.md)。

## 目录

```text
FarmLand/
├── README.md
├── requirements.txt
├── generate_farm_gis.py      生成 GIS 矢量与影像
├── docs/images/               效果图
├── GIS Data/                  田块、高程、土壤、河塘、树木、麦垄
└── FarmLandSim/
    ├── run_farmlandsim.bat    烘网格并启动 Isaac Sim
    ├── prepare_field.py       由 GIS 生成地面、水面和小麦网格
    ├── wheat_bake.py
    ├── farm_layout.py         轮距、垄距和地形放大
    ├── autopilot.py           绕树、绕塘和地头掉头
    └── farmland_sim.py        舞台、农机和作业循环
```

`FarmLandSim/cache/` 与 `FarmLandSim/scenes/farmland_harvest.usd` 在第一次运行时写出。场景文件超过常见的单文件上限，因此不放进版本库。

## 环境

- Windows
- NVIDIA Isaac Sim 6.2.0，使用完整体验 `isaacsim.exp.full.kit`
- 系统 Python 3.12，只用于生成 GIS 和烘网格

```bat
pip install -r requirements.txt
```

Isaac Sim 自带的 Python 用来打开舞台，不要用它安装上面的依赖。

## 运行

把 `ISAACSIM_PYTHON` 指到 Isaac Sim 6.2.0 的 `python.bat`。未设置时，启动脚本会尝试本机的 `D:\is\_build\windows-x86_64\release\python.bat`。

```bat
set ISAACSIM_PYTHON=C:\path\to\isaac-sim\python.bat
cd FarmLandSim
run_farmlandsim.bat
```

窗口会一直运行到关闭。无界面跑一段并截图：

```bat
run_farmlandsim.bat --headless --seconds 60 --screenshot output\harvest.png
```

`--seconds 0` 在有窗口时表示一直运行。

跟拍相机锁在车后上方。要自己转着看，把视口相机从 Chase 换成 Perspective：滚轮缩放，Alt+左键旋转，Alt+中键平移。

GIS 数据已经附在 `GIS Data`。若要按同一规格重做这套矢量与影像：

```bat
python generate_farm_gis.py
```

该命令会覆盖 `GIS Data` 里的现有文件。
