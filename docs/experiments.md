# E1 的证据与复现顺序

这组实验分别检查实拍初始化、遮挡处的几何可读性和生成视频的增量作用。仓库不含任务日志、模型、场景或实验结果。数据、第三方代码、模型及缓存只在服务器的持久化任务目录内准备。每次代码更新先核对 GitHub 提交，再将该提交拉到新的服务器目录。旧版结果和正在执行的进程继续引用原来的代码。

## 目录与依赖

先按 [CamI2V 配置](cami.md) 和 [初始化配置](initialization.md) 固定上游版本。用独立环境安装 `experiments/requirements-v100.txt`，并用四卡预检确认 FP16、带掩码 SDPA、xFormers 三项算子均能实际执行。复现实验使用 Python 3.12、PyTorch 2.4.1、CUDA 12.1 轮子。依赖范围文件只用于建环境，每次另存实际版本清单。

- `TASK` 是绝对路径，须已存在并且可持久保存。将 HOME、TMPDIR、XDG_CACHE_HOME、HF_HOME、TORCH_HOME、CUDA_CACHE_PATH 和 Python 缓存限制在此任务目录下。设置 `PYTHON_BIN` 为独立解释器的绝对路径。
- `external/mast3r`、`external/mast3r/dust3r`、`external/mast3r/dust3r/croco`、`external/DA`、`external/CamI2V` 均位于 TASK 中。权重放入 `models/`。脚本在载入前核验模型摘要。
- 四个开发场景为 24、37、40、106。以 25 号为参考，另两张为 22、28。相机矩阵直接使用同编号 world_mat，长度由毫米换算到米。先裁切 1200 像素正方形，再按像素中心变换内参并缩放至 256 像素。只有显式的 inputs 和 truth 命令会联网。归档采用 HTTP 206 按成员提取，校验解压大小和 CRC，记录成员 SHA256，不声称下载或校验了完整 ZIP。

~~~bash
set -euo pipefail
mkdir -p "$TASK"/{runs,logs,cache,tmp}
"$PYTHON_BIN" -m pip freeze > "$TASK/logs/freeze-$(date -u +%Y%m%dT%H%M%SZ).txt"
"$PYTHON_BIN" -m experiments.dtu --root "$TASK" --action inputs --host hf-mirror.net
"$PYTHON_BIN" -m experiments.dtu --root "$TASK" --action check
"$PYTHON_BIN" -m experiments.dtu --root "$TASK" --action truth --points mirror
bash scripts/oracle_sweep.sh
bash scripts/replay_e1.sh --extract
~~~

首次运行时 `--extract` 在四张 GPU 上分别提取 MASt3R 匹配和 DA V2-S 相对逆深度。已有 `runs/dtu_e1/scan*/features.npz` 与对应 `features.json` 的任务可去掉 `--extract`，从冻结输入回放。也可单独调用任一阶段，例如以下命令将结果写到全新的位置。

~~~bash
out="$TASK/runs/check-$(date -u +%Y%m%dT%H%M%SZ)"
for scan in 24 37 40 106; do
  args=(--root "$TASK" --scan "$scan" --runs "$out")
  "$PYTHON_BIN" -m experiments.real holdout "${args[@]}"
  "$PYTHON_BIN" -m experiments.weighted spatial "${args[@]}"
  "$PYTHON_BIN" -m experiments.weighted crosscam "${args[@]}"
  "$PYTHON_BIN" -m experiments.gate predict "${args[@]}"
done
"$PYTHON_BIN" -m experiments.audit --root "$TASK" --runs "$out"
for scan in 24 37 40 106; do
  "$PYTHON_BIN" -m experiments.gate score --root "$TASK" --scan "$scan" --runs "$out"
done
~~~

## 预先区分指标与推断范围

| 阶段 | 计量对象 | 能回答的问题 |
|---|---|---|
| spatial | 32 像素块的五折留出 | 邻域锚点能否预测被留出的匹配深度 |
| crosscam | 依次整体留出 22 或 28 号，主指标排除参考图中取整后重复的像素 | 换到另一来源视角时代理误差如何变化 |
| audit | 25 号有效 PFM 像素，按场景等权 | 原始坐标系下的可见深度误差和到结构光点云的单向最近距离 |
| gate | 按 5×5 截断 RGB 残差比较候选与原始面 | 改善或损伤超过 5 mm 的像素比例，及保留原面造成的机会损失 |
| routes | 每个策略预算均为一段 16 帧轨迹 | 组合选路能否超过单独的可见性、锚点或弱区评分 |
| timing | 路程、方向、终点和帧数固定，仅改变取样时刻 | 显露后持续可见并产生视差的预测能否指导取帧 |
| hull | 复用同一批三角化轨迹 | 收紧凸包后误补的降低是否足以补偿召回损失 |

匹配留出仅用作诊断。结构光评测禁止利用真值拟合尺度、配准、选路或更新。它只评测参考图可见区域，不能替代含观测掩膜、平面裁切及反向距离的官方 DTU Chamfer。0.8 米和 8 像素分组只用于事后定位失败。四个场景已经用于探索，正式检验应冻结方法并换用独立场景。均匀随机方向以四种单次选择的精确期望计分，穷举候选的开销与单策略调用预算分开记录。

## 生成视频和不可辨识性对照

真实生成调用沿用 [四卡入口](cami.md)。对受控配对，用 `cases/c0` 到 `cases/c3` 的三视图输入各生成一次固定轨迹和一次主动轨迹。不得把真值传给生成或读出。待四个 slot 全部成功后执行以下命令。

~~~bash
"$PYTHON_BIN" -m experiments.twins --root "$TASK" --batch "$TASK/runs/cami_main" \
  --out "$TASK/runs/cami_twins"
~~~

每个方向含有面和空区域两种真值，两者公开输入哈希必须完全一致。同一份冻结预测按两种真值分别评分。报告有面召回、空区域误补、两种标签的弱区平均误差、有效位姿、估计末端位移与命令位移的比值。无有效末帧时该比值为空。生成失败、不可解算、拒绝更新及有效更新是不同事件。不得用命令位姿补缺，也不得用理想真帧替代失败的生成结果。

## 追溯

`scripts/replay_e1.sh` 在 `runs/replay-提交前缀-UTC时间/` 保存解释器、提交、每卡日志、退出码和阶段产物。已有完整旧版结果时，`experiments.compare` 检查逐景数值及路由选择，写出全部差异。未通过检查时保留输出，先查原因，再到新目录运行修正版本。只需检查单个几何对照时可单独运行 `python -m experiments.routes --root "$TASK" --families ideal038 --turns 0`，timing 与 hull 支持相同参数。
