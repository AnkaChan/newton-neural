# 双手抽桌布

这是 G1 餐桌镜头的快速预览。先看全景，再用右手特写、桌面视角和 SPH 粒子视图检查同一帧。
快抽和慢抽共用同一场景、控制路径和材质。只改关节目标走完路径所用的时长。
指令时长不等于桌布滑出桌面的时间。

## 重放

使用 newton-neural 的 `ankac/nedo-siggraph-demos` 工作区。基线为 `eb77527`。
如果使用回放压缩包，在仓库根目录解压。脚本读取本机 MuJoCo Menagerie 的 Unitree G1 模型。
设置 `G1_XML` 指向 `unitree_g1/g1_with_hands.xml`，保留其相邻的 assets 目录。
如果没有设置，脚本会查找 Newton 缓存下的模型。压缩包不包含 G1 网格和 NeDO 权重。

在已有的 NeDO CUDA 环境中运行。测试使用 Python 3.12、Newton 1.8、Warp 1.19 和 MuJoCo 3.17。
预览需要 EGL 和 OpenGL 3.3。用 `--gpu` 指定 EGL 设备号，默认值为 0。

```bash
uv pip install --python .venv/bin/python moderngl pillow imageio-ffmpeg scipy scikit-image trimesh libigl==2.6.3 python-fcl==0.7.0.11
for take in pull spill
do
    uv run --no-sync python scripts/banquet/preview.py "$take"
    uv run --no-sync python scripts/banquet/preview.py "$take" --hand
    uv run --no-sync python scripts/banquet/preview.py "$take" --close
    uv run --no-sync python scripts/banquet/preview.py "$take" --close --dots
done
uv run --no-sync python scripts/banquet/review.py
```

生成的 `data/banquet/fingers/G1-review.html` 内嵌八段视频。按空格开始或暂停，左右键逐帧查看。
用 `--frames 21 32 48` 快速查看三张图。每秒仿真记录 60 帧，视频每秒播放 24 帧。
第 21 帧开始拉动。快抽为 192 ms，慢抽为 600 ms。短片开头有液体初始化的暂态。
HTML 展示全时段。剪辑版从第 18 帧开始。

## 重新仿真

```bash
uv run --no-sync python scripts/banquet/take.py pull --trace
uv run --no-sync python scripts/banquet/take.py spill --duration 0.60 --trace
uv run --no-sync python scripts/banquet/take.py zero --grip-mu 0 --seconds 1.1 --trace
OPENBLAS_NUM_THREADS=1 uv run --no-sync python scripts/banquet/check_cloth.py --trace pull spill zero
OPENBLAS_NUM_THREADS=1 uv run --no-sync python scripts/banquet/check_hands.py --trace pull spill zero
uv run --no-sync python scripts/banquet/test_grip.py
```

每次运行覆盖同名的 NPZ 文件。可以换名字做实验。GPU 原子累加顺序可能令翻倒轨迹出现差异。
`--dry` 用于空杯对照。`review.py` 检查默认两组完整的三层杯塔数据和视频。
它检查初始稳定性、桌布是否离开桌面、快抽时物体中心和杯塔角度、慢抽时倾倒和粒子位置。

## 回放检查

本次交付的快抽、慢抽和零摩擦对照各自通过逐子步的手布相交和布料自相交检查。
抓取用的两个镜头在起拉后，左右两手的拇指和食指末节全程承压。零摩擦对照在起拉约 40 ms 后失去接触。
在回放包中，`audit.csv` 前三行对应交付的三次仿真。其余行是额外试跑。
780 ms 和 1350 ms 两次试跑虽未检出穿插，但起拉后的单个指节法向力峰值约为 241 N 和 315 N。
这两次的瞬时力数值异常，不能用来推断真实硬件载荷。交付的 600 ms 慢抽起拉后单个指节法向力峰值约为 21 N。
这些检查适用于已记录的轨迹。新动作和材料需要重新验证。

## 布料自接触

NeDO 使用 BVH 检测自接触。默认相互作用距离为 5 mm，额外搜索间距为 6 mm。
软接触刚度 `soft_ke` 从 800 调至 1400，也影响布与刚体的接触。
渲染直接使用求解器导出的 `triangles`，并按同一组面计算法线。

`review.py` 用 libigl 的 CGAL 接口检查每个回放帧。布面相交时停止打包。
仿真时加 `--trace` 可保存每次手部接触求解后的节点位置和网格位姿，完整镜头约 95 MiB。
`check_cloth.py --trace` 先核对回放帧，再检查全部子步。去掉该参数可只检查 NPZ 内的帧。
预览加 `--mark` 可将相交的三角形标红。
两个检查器都只检查离散时刻，不保证子步之间没有瞬时穿插。

## 手指接触

桌布一开始放在张开的拇指和食指之间。两手按关节目标闭合后抽布。抓取只靠接触和摩擦，
没有固定布点、切向位置锚点或额外的夹持几何体。抽布过程中可以滑动和脱手。

每只手用 MuJoCo 中的七个指节、手掌和腕部末端的原始可视网格做碰撞检测。
接触求解和渲染使用相同的顶点、面和关节变换。`check_hands.py` 用 FCL 独立检查手部三角形与布面三角形是否相交。
`--trace` 同时保存每个仿真子步的手部变换。MuJoCo 每两步更新一次，步间用平移和归一化四元数插值。

`grip.py` 在每个布面三角形的边和内部做面积加权采样，每条边默认分成 9 段。Warp 在各手部网格上查询最近点。
程序用投影迭代求单侧法向接触，压缩量上限为接触层厚度的 58%。每个接触点的切向冲量反向抵消该子步的相对滑动，
大小不超过法向冲量乘以摩擦系数。重新查询几何后再求一次残余接触。每次都按重心坐标向布面节点分配冲量，
并将等大反向的力和相应力矩回传到实际接触的指节。

手布接触使用 3 mm 有效布厚，法向刚度参数为 6 × 10⁸ N/m³。`--grip-mu` 默认为 1.35。
这些是演示参数，未用实测材料标定。布与桌面等物体的接触仍使用 0.85 mm 节点半径。
`review.py` 检查起拉后每个子步的双手拇指和食指末节有无承压、摩擦上限、手布穿插和零摩擦脱手。
`test_grip.py` 检查静摩擦、滑动、零摩擦、分离、采样权重、关节位姿以及合力和合力矩守恒。

## 耦合与近似

- MuJoCo 使用固定骨盆的 G1 关节模型。每个 NeDO 子步后，在 Warp 中单独求手部接触冲量。
  G1 每 1/1080 秒取上两个子步的平均力和力矩，施加到对应指节。模型没有全身平衡控制。
- SolverNeDO 每 1/2160 秒推进一次，共八轮迭代，联合求解 1568 个布料节点和 22 个自由刚体。
  布料已开自碰撞。下身使用静态胶囊代理。餐具、杯底和杯口用简化的碰撞体，圆形玻璃网格只负责显示。
- Warp 弱可压 SPH 使用 Warp 示例中的密度核。每只香槟杯有 253 个粒子。
  移动杯碗以截锥近似，壁面冲量以反向力和力矩回传给杯子。溢出的粒子仍参与 SPH，固体边界只处理桌面和地面。
  红酒杯为空，酒瓶为单个刚体。物性和摩擦参数用于镜头试验，没有用实测数据标定。
- NPZ 中的 `cloth`、`cups`、`water`、`q`、`hands` 和 `load` 按帧对齐。
  `cups` 依次存放 14 只香槟杯、瓷盘、叉、刀、三个水果、酒瓶和红酒杯，位姿为 xyz 加 xyzw 四元数。
  `load` 是左右手接收到的反作用力。液体表面用粒子密度场提取，粒子视图直接展示采样点。
- `contact` 每秒记录 2160 个子步，第二维按左手、右手排列，第三维按 `arm.MESHES` 排列。
  最后一维依次表示法向力大小之和（N）、切向力大小之和（N）、承压采样点次数、单点最大切向与法向力之比、容量溢出标记。
  反向的力在大小求和时也计入。两次求解可能在同一位置产生接触。

## 圣诞餐桌离线渲染

用 Blender 4.4.3 的 Cycles 渲染。圣诞树、灯串和房间只在渲染中出现。
手、桌布和餐具沿用回放数据。香槟表面由已记录的 SPH 粒子重建，合并重合顶点后平滑三次。
全景、右手跟拍和桌面俯拍回放同一次快抽。慢抽对照使用另一条轨迹。两段均按 0.4 倍速播放。

在仓库根目录运行。已有 `data/banquet/noel` 渲染缓存时可跳过导出。
重新导出需要上面的预览依赖、G1 模型和 `fingers` 下的两条 NPZ 记录。

```bash
uv run --no-sync python scripts/banquet/export_cycles.py pull
uv run --no-sync python scripts/banquet/export_cycles.py spill
```

确保 `blender` 在 PATH 中。默认用 OptiX，设置 `DEVICE=CPU` 可使用 CPU。
先渲染低分辨率试帧，再按需生成 4K 封面、1080p 快抽和慢抽。
`SAVE=1` 为每个指定帧另存一个独立的静态场景。帧范围包含两端。

```bash
blender -b --factory-startup --python-exit-code 1 -P scripts/banquet/noel.py
SAVE=1 WIDTH=3840 SPP=192 JOB=stills SHOTS=wide,29 \
  blender -b --factory-startup --python-exit-code 1 -P scripts/banquet/noel.py
WIDTH=1920 SPP=96 JOB=film SHOTS='wide,11,124;hand,0,87;detail,10,75' \
  blender -b --factory-startup --python-exit-code 1 -P scripts/banquet/noel.py
WIDTH=1920 SPP=80 JOB=control TAKE=spill SHOTS=wide,11,124 \
  blender -b --factory-startup --python-exit-code 1 -P scripts/banquet/noel.py
uv run --no-project --with imageio-ffmpeg python scripts/banquet/encode_cycles.py film G1-Noel.mp4
uv run --no-project --with imageio-ffmpeg python scripts/banquet/encode_cycles.py control G1-Noel-spill.mp4
```

输出目录为 `data/banquet/noel/$JOB`。用 `RESUME=1` 跳过已经生成的 PNG。
分配多张 GPU 时，每个进程单独设置 `CUDA_VISIBLE_DEVICES` 和从 0 开始的 `WORKER`，并将 `WORKERS` 设为进程总数。
