# 三视图条件下的高斯表面修正与遮挡补全

E1 检验一条虚拟相机轨迹能否帮助回答两个问题。已经看到但深度不确定的面应该移动吗？被前景挡住的位置应该保留为空，还是增加一层表面？同一组三张已标定输入支持三种策略，分别是无视频、固定方向视频和按候选表面选路的视频。

**这是局部几何机制实验。** 代码包含实拍初始化、切向高斯生成、轨迹排序、冻结 CamI2V 适配器、从视频独立恢复机位、表面更新和独立评测。受控模式使用程序生成的纹理和理想相机，不加载模型。真实模式需在服务器准备三张去畸变实拍、标定、目标区域、外部模型和权重。推理与评测均离线运行。仓库不包含数据集或权重。

四卡实拍初始化、结构光评测、选路和等路程取帧实验见[复现实验协议](docs/experiments.md)。数据和模型只在服务器准备。显式运行数据下载命令才会联网。

## 先在 CPU 检查完整链路

在仓库根目录使用 Python 3.10 或更新的独立环境。下列命令只安装基础依赖，在本地生成一个受控场景。也可将依赖安装在服务器上。

~~~bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m e1.controlled runs/check
python -m e1.run --input runs/check/input/scene.npz --out runs/check/ideal \
  --backend oracle --world runs/check/audit/world.json --baseline 0.38
python -m e1.evaluate --run runs/check/ideal --input runs/check/input/scene.npz \
  --world runs/check/audit/world.json --tolerance-m 0.05
~~~

查看 `runs/check/ideal/run.json` 和 `metrics.json`。无视频分支保留原始面与空隐藏层。其余两组各使用 16 帧，三组从相同的初始面出发。**oracle 是理想真帧诊断**，只表示所选机位有正确图像时几何读出器能做到什么。它不代表 CamI2V 的预测能力。0.38 米的横向位移与 0.05 米的评价容差仅用于这个米级受控样例。

| 模式 | 可读输入和用途 |
|---|---|
| `--backend none` | 只读 scene.npz，检查初始化和无视频结果。不会加载 CamI2V。 |
| `--backend oracle` | 仅用于合成诊断。轨迹选定后额外读取 world.json 产生正确视图。跟踪器仍需从画面恢复机位。 |
| `--backend cami` | 从首张实拍、裁切后的内参和相对位姿命令生成视频。拒绝传入 world.json。生成或模型加载失败时保留失败状态，不调用 oracle 代替。 |

### 检查选择偏差

再执行 `python -m e1.controlled runs/twin --far --empty`。默认与此双例包含逐像素相同的三张输入、相同的单目先验、匹配与搜索体积，弱区深度和遮挡物后方的真值相反。对相同输入和固定随机流，生成先验无法凭空得到区分这两个世界的观测。测试同时改变场景朝向，防止固定偏向某个运动方向。不同朝向和随机种子属于重复控制，不能当作独立真实场景。

## 在服务器运行

为每次实验建立独立持久化目录。以发布的提交 SHA 核对仓库版本。在服务器检查是否已有可用数据和权重，按来源使用获准的镜像，分别验证上游版本与模型摘要。将模型、第三方仓库、缓存和输出保存在代码仓库之外。先查看[相机模型与四卡环境](docs/cami.md)，再按以下顺序执行。

1. 在特征提取环境照[实拍清单](docs/prepare.md)准备原始输入，明确原图尺寸、相机编号、长度单位、曲面标签、弱观测掩膜和探索体积。DTU 可读 IDR 格式的 world_mat，另支持显式 K 和 w2c。预标的区域只依赖允许使用的三张图。
2. 按[实拍匹配与单目初始化](docs/initialization.md)设置四个模型路径。完成特征提取后可退出该进程，释放显存。
3. 在视频推理环境设置 CAMI2V_REPO、CAMI2V_CKPT。先用单个样例校准 MODEL_SCALE（每米对应的模型平移单位）并按场景尺度预定 BASELINE（米）。确认算子、完整视频和恢复位姿都正常，再开四卡。运行前按分配设置 CUDA_VISIBLE_DEVICES。

~~~bash
set -euo pipefail
: "${TASK:?persistent task root}" "${SCENE:?scene directory}"
RUN="$TASK/scene01"
mkdir -p "$RUN/input" "$RUN/logs"
python -m e1.prepare "$SCENE/scene.json" "$RUN/input/raw.npz"
python -m e1.features "$RUN/input/raw.npz" "$RUN/input/scene.npz" \
  --mast-repo "$MA_REPO" --mast-weights "$MA_WEIGHTS" \
  --da-repo "$DA_REPO" --da-weights "$DA_WEIGHTS" --device cuda
python -m e1.run --backend none --input "$RUN/input/scene.npz" \
  --baseline "$BASELINE" --out "$RUN/check-init"
~~~

切换至 CamI2V 环境。也可将下一段的输入替换为受控场景的 input/scene.npz，对照理想帧与真实生成器。保持三个模式的输出目录分开。

~~~bash
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m e1.preflight --expect-gpus 1 --gpu-smoke \
  --checkpoint "$CAMI2V_CKPT" --verify-sha | tee "$RUN/logs/preflight.json"
python -u -m e1.run --backend cami --input "$RUN/input/scene.npz" \
  --repo "$CAMI2V_REPO" --checkpoint "$CAMI2V_CKPT" --model-scale "$MODEL_SCALE" \
  --seed 23 --baseline "$BASELINE" --out "$RUN/cami" 2>&1 | tee "$RUN/logs/cami.log"
~~~

四卡按独立样例分进程，显存按单卡核算。以下四个输入文件按相同长度尺度约定准备。若各场景需要不同物理基线，分别运行单场景命令。四卡脚本会自动预检并等待全部退出。

~~~bash
export BASELINE MODEL_SCALE CAMI2V_REPO CAMI2V_CKPT
bash scripts/run_four.sh "$TASK/batch01" \
  "$TASK/scene01/input/scene.npz" "$TASK/scene02/input/scene.npz" \
  "$TASK/scene03/input/scene.npz" "$TASK/scene04/input/scene.npz"
~~~

## 如何读结果

- `initial.npz` 保存参考视图深度、锚、二义深度、来源掩膜和切向高斯。用已标定射线重新三角化，正尺度仿射对齐单目逆深度，按同层邻接做局部梯度拟合。上游 MAtCha 的完整形变与训练基线留给整场景实验。
- `run.json` 保存源码和输入指纹、各方向分数、设备、种子、实际尝试次数、耗时、失败及输出摘要。固定方向默认朝下，可用 --fixed 修改。主动方向从上下左右的等长平移中选择，按共同可见的候选视差与潜在显露比例等权评分，锚覆盖不足时降权。两条轨迹相同也按两次独立请求计费。首轮评分是几何启发式，尚未用独立场景校准查询成功率。
- `NN_fixed/` 和 `NN_active/` 下的 command.json 保存命令，clip/ 保存视频或诊断渲染。tracks.npz 中的 poses 来自独立定姿。失败帧以 NaN 标记，readout.json 记录原因。详见[读出与退化处理](docs/readout.md)。
- 每组的 `prediction.npz` 保存工作深度、切向高斯和独立隐藏面。弱区在初始深度的 0.89、1、1.11 倍间竞争，证据不足保持父面。隐藏区从新显露的纹理轨迹拟合局部正视面，保留有近邻支撑并通过三视图遮挡检查的单元。隐藏高斯单独保存位置、切向、尺度和不透明度，外观未定。预测面不升级为实测。
- 中断后核查旧进程与记录，原命令加 --resume。已完成策略的输入、代码及输出摘要通过后才跳过，失败重试另建目录，保留之前的尝试。样本不完整时评测拒绝仅统计成功组。四卡入口的恢复方式见[服务器说明](docs/cami.md)。

## 独立真值评测

受控场景用上面的 --world。真实局部评测使用单独准备的 --labels 文件，只允许在预测冻结后交给评测程序。文件是禁用 pickle 的 NPZ，须包含三个字段。

| 字段 | 约定 |
|---|---|
| input_sha256 | 对应 scene.npz 的 SHA-256 十六进制字符串标量 |
| weak_depth_m | 256×256 参考相机裁切后的光轴深度，单位米，缺测填 NaN |
| hidden_z_m | 探索体积 XY 平面 32×32 网格的真值 Z，行沿 Y、列沿 X，每格取中心。正值表示有面，0 表示确认空，NaN 表示未知 |

~~~bash
python -m e1.evaluate --run "$RUN/cami" --input "$RUN/input/scene.npz" \
  --labels "$AUDIT/labels.npz" --tolerance-m "$FROZEN_TOLERANCE_M"
~~~

弱区按像素投影足迹比较 MAE、改善、退化及跨越容差的修正与破坏。隐藏区以 XY 网格分别计算找回、虚构、遗漏面积。深度超差同时计为漏检和虚构，未核验区域不计作正确或错误。无分母的指标为 null。实际生成时间、模型加载和峰值显存见 clip/generation.json，不能把并行进程墙钟相加当成总历时。

**边界**　这份实现针对局部近正视单层面和一个额外隐藏层。初始区域及搜索范围需预先指定，点采样遮挡检查不能证明全局不可见。没有自动从 DTU 扫描推断未知区域的真值，也不输出官方全场 Chamfer。完整多曲面优化、跨场景校准、图像扩散分支和去噪中途校正属于后续实验。
