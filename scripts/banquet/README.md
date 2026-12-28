# 双手抽桌布

这是 G1 餐桌镜头的快速预览。先看全景，再用桌面视角和 SPH 粒子视图检查同一帧。
快抽和慢抽共用同一场景、控制路径和材质。只改关节目标走完路径所用的时长。
指令时长不等于桌布滑出桌面的时间。

## 重放

使用 newton-neural 的 `ankac/nedo-siggraph-demos` 工作区。基线为 `9b829d2`。
如果使用回放压缩包，在仓库根目录解压。脚本读取本机 MuJoCo Menagerie 的 Unitree G1 模型。
设置 `G1_XML` 指向 `unitree_g1/g1_with_hands.xml`，保留其相邻的 assets 目录。
如果没有设置，脚本会查找 Newton 缓存下的模型。压缩包不包含 G1 网格和 NeDO 权重。

在已有的 NeDO CUDA 环境中运行。测试使用 Python 3.12、Newton 1.8、Warp 1.19 和 MuJoCo 3.17。
预览需要 EGL 和 OpenGL 3.3。用 `--gpu` 指定 EGL 设备号，默认值为 0。

```bash
uv pip install --python .venv/bin/python moderngl pillow imageio-ffmpeg scipy scikit-image trimesh
for take in pull spill
do
    uv run --no-sync python scripts/banquet/preview.py "$take"
    uv run --no-sync python scripts/banquet/preview.py "$take" --close
    uv run --no-sync python scripts/banquet/preview.py "$take" --close --dots
done
uv run --no-sync python scripts/banquet/review.py
```

生成的 `data/banquet/G1-review.html` 内嵌六段视频。按空格开始或暂停，左右键逐帧查看。
用 `--frames 21 32 48` 快速查看三张图。每秒仿真记录 60 帧，视频每秒播放 24 帧。
第 21 帧开始拉动。快抽为 178 ms，慢抽为 1350 ms。短片开头有液体初始化的暂态。
HTML 展示全时段。剪辑版从第 18 帧开始。

## 重新仿真

```bash
uv run --no-sync python scripts/banquet/take.py pull
uv run --no-sync python scripts/banquet/take.py spill --duration 1.35
```

每次运行覆盖同名的 NPZ 文件。可以换名字做实验。GPU 原子累加顺序可能令翻倒轨迹出现差异。
`--dry` 用于空杯对照。`review.py` 检查默认两组完整的三层杯塔数据和视频。
它检查初始稳定性、桌布是否离开桌面、快抽时物体中心和杯塔角度、慢抽时倾倒和粒子位置。

## 耦合与近似

- MuJoCo 使用固定骨盆的 G1 关节模型。左右手各连接六个布边节点，弹簧阻尼力反向施加到腕部。
  G1 每 1/1080 秒取上两个子步的平均力，更新手的位置。手指没有单独求解捏布接触，也没有全身平衡控制。
- SolverNeDO 每 1/2160 秒推进一次，共八轮迭代，联合求解 1519 个布料节点和 22 个自由刚体。
  布料未开自碰撞。下身使用静态胶囊代理。餐具、杯底和杯口用简化的碰撞体，圆形玻璃网格只负责显示。
- Warp 弱可压 SPH 使用 Warp 示例中的密度核。每只香槟杯有 253 个粒子。
  移动杯碗以截锥近似，壁面冲量以反向力和力矩回传给杯子。溢出的粒子仍参与 SPH，固体边界只处理桌面和地面。
  红酒杯为空，酒瓶为单个刚体。物性和摩擦参数用于镜头试验，没有用实测数据标定。
- NPZ 中的 `cloth`、`cups`、`water`、`q` 和 `load` 按帧对齐。
  `cups` 依次存放 14 只香槟杯、瓷盘、叉、刀、三个水果、酒瓶和红酒杯，位姿为 xyz 加 xyzw 四元数。
  `load` 是左右手接收到的反作用力。液体表面用粒子密度场提取，粒子视图直接展示采样点。
