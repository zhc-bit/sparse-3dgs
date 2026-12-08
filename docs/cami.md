# 在服务器运行 CamI2V

E1 调用冻结的 256×256 相机条件模型。默认配置用一张 RGB 参考图、16 个位姿、25 步原生 DDIM、η=1、CFG=7.5、相机 CFG=1、guidance rescale=0.7 和帧间隔 1。模型输出仍需经过独立定姿与几何判决。此处的命令面向已分配的 Linux GPU 服务器。仓库中不含数据、模型、上游源码、生成帧或登录信息。

## 准备固定版本

优先复用服务器已有副本。在允许的持久化根目录下设置 TASK。只使用已获准且支持对应来源的镜像。GitHub 镜像不能直接替代 Hugging Face 或 PyTorch 的下载源。以下示例中的 CAM_GIT_URL 须指向上游公开代码的克隆地址，CAM_HF_BASE 须为支持 Hugging Face 路径的域名根地址。仅缺少相应文件时执行下载步骤。若通过离线包转入，使用相同的版本与摘要验证。

- [CamI2V 官方发布](https://github.com/ZGCTroy/CamI2V/tree/c5d7b2fcdeb89a1ce9a0ef376909d9539b95639f) 对应提交 c5d7b2fcdeb89a1ce9a0ef376909d9539b95639f。
- [256_cami2v.pt](https://huggingface.co/MuteApo/CamI2V/blob/62760e03d6e28d9c00b246502b8211eefedb53fd/256_cami2v.pt) 应有 5,742,264,858 字节。摘要来自该版 Hugging Face LFS 元数据。此适配器只接受这个权重文件，载入时使用 weights_only=True 和严格键检查。

~~~bash
set -euo pipefail
: "${TASK:?set a persistent job root}"
export CAMI2V_REPO="$TASK/external/CamI2V"
export CAMI2V_CKPT="$TASK/models/256_cami2v.pt"
mkdir -p "$TASK"/{external,models,logs,cache,tmp}
export TMPDIR="$TASK/tmp" HF_HOME="$TASK/cache/hf" TORCH_HOME="$TASK/cache/torch"
export XDG_CACHE_HOME="$TASK/cache" PIP_CACHE_DIR="$TASK/cache/pip"
sha=c5d7b2fcdeb89a1ce9a0ef376909d9539b95639f
rev=62760e03d6e28d9c00b246502b8211eefedb53fd
digest=d2535497c3079465a139264e4f6a099d9603f5df1d8714f0220b59d55bb267a9
if [ ! -e "$CAMI2V_REPO" ]; then
  git clone --no-checkout "${CAM_GIT_URL:?set approved upstream clone URL}" "$CAMI2V_REPO"
  git -C "$CAMI2V_REPO" checkout --detach "$sha"
fi
test "$(git -C "$CAMI2V_REPO" rev-parse HEAD)" = "$sha"
if [ ! -e "$CAMI2V_CKPT" ]; then
  curl --fail --retry 3 --location --continue-at - \
    "${CAM_HF_BASE:?set approved Hugging Face origin}/MuteApo/CamI2V/resolve/$rev/256_cami2v.pt" \
    --output "$CAMI2V_CKPT.part"
  printf '%s  %s\n' "$digest" "$CAMI2V_CKPT.part" | sha256sum -c -
  mv -n -- "$CAMI2V_CKPT.part" "$CAMI2V_CKPT"
fi
printf '%s  %s\n' "$digest" "$CAMI2V_CKPT" | sha256sum -c -
~~~

若使用上游源码压缩包，应从可信渠道先验证压缩包的完整性与提交。适配器对没有 Git 元数据的目录会核对四个核心文件的内容摘要，无法证明整个源码包都未被更改。使用 Git 检出时还检查提交和受跟踪文件的修改。

## 服务器环境和预检

建议独立 Python 3.10 环境。先核实驱动和显存，PyTorch 使用能运行 SM 7.0 的构建。以下版本组合依据上游依赖和 xFormers 的 torch 约束拟定，仍需在实际机器做算子与整段推理验证。下段假定已为 pip 配置获准的软件源，TORCH_WHEELS 指向支持 cu121 的 PyTorch wheel 索引。使用离线 wheelhouse 时可改用 --no-index 和 --find-links。若已有不冲突环境，可以直接从预检开始。在 sparse-3dgs 根目录运行。

~~~bash
python -m pip install --index-url "${TORCH_WHEELS:?set approved cu121 index}" \
  torch==2.4.1 torchvision==0.19.1 xformers==0.0.28.post1
python -m pip install 'numpy>=1.24,<2' 'opencv-python-headless>=4.8,<4.12' \
  Pillow einops tqdm omegaconf open_clip_torch==2.22.0 'transformers>=4.38,<4.47' \
  'diffusers>=0.29,<0.32' 'pytorch-lightning>=2.2,<2.5' kornia
python -m pip check
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m e1.preflight --expect-gpus 4 --gpu-smoke \
  --checkpoint "$CAMI2V_CKPT" --verify-sha | tee "$TASK/logs/cami-preflight.json"
~~~

预检从 PyTorch 的逻辑编号检查设备，同时另列 nvidia-smi 可见的物理卡。检查包括 FP16 矩阵乘法、带掩码的 SDPA 与 xFormers 无掩码注意力。若只获分配一张卡，按实际分配改为 --expect-gpus 1。检查点摘要仅适用于上述 .pt 文件。预检不加载模型，不验证峰值显存或完整视频。每个推理进程先用 CUDA_VISIBLE_DEVICES 绑定一张卡，程序只使用进程内的 cuda:0。先用一条查询确认完整生成、实际定姿和后续读出，再并行不同场景或种子。

## 输入和结果

在项目中调用 e1.cami.generate。reference 为已校准且已裁切的 256×256 RGB uint8 图像。K 为裁切后的 OpenCV 针孔内参，首个像素中心是 (0, 0)，不支持非零 skew。w2c 为以参考相机坐标系为世界系的 16 个 4×4 刚体变换，首帧为单位阵，平移单位为米。若原始矩阵是绝对外参，先右乘首帧外参的逆矩阵。model_scale 表示每米对应多少模型平移单位，由开发集冻结。传入的外参不应事先再乘该值。

~~~python
from e1.cami import generate

frames = generate(reference, K, w2c, repo=repo, checkpoint=checkpoint,
                  seed=23, model_scale=scale, output=new_attempt_directory)
~~~

- [上游推理预处理](https://github.com/ZGCTroy/CamI2V/blob/c5d7b2fcdeb89a1ce9a0ef376909d9539b95639f/CameraControl/data/single_image_for_inference.py#L103-L119)按图像尺寸猜测焦距。本适配器直接构造输入批次，记录实际内参、外参和固定提示，不追加演示用的文字。为了统一像素中心，[射线编码](https://github.com/ZGCTroy/CamI2V/blob/c5d7b2fcdeb89a1ce9a0ef376909d9539b95639f/CameraControl/base/base.py#L119-L150)使用加 0.5 像素的主点，[极线掩码](https://github.com/ZGCTroy/CamI2V/blob/c5d7b2fcdeb89a1ce9a0ef376909d9539b95639f/CameraControl/CamI2V/epipolar.py#L31-L34)保留 OpenCV 的 K。这项更改只作用于本次模型实例的输入坐标，不改写上游文件。零平移时保留上游的极线微扰，不把微扰当作可观测的物理基线。
- 每次提供全新或空的目录。generation.json 先保存运行状态，再记录耗时、CUDA 内存峰值、环境和输出摘要。frames/000.png 至 015.png 保存由模型结果裁切、量化到 uint8 的无损 PNG。失败时记录异常和 error.txt 并抛出，不会回退到理想渲染。中断或失败后应使用新目录重试，并将前次开销计入总预算。
- sample_seconds 是同步后的整段模型调用及搬回 CPU 所需的墙钟时间，load_seconds 单列模型构建和加载。total_seconds 包括输入检查、权重校验、推理和写盘。它们不能相加。独立运行时固定请求顺序、设备和种子，但不承诺跨硬件逐像素等价。

## 四卡批处理

从项目根目录启动。先给调度器申请四张 GPU。若已设置 CUDA_VISIBLE_DEVICES，脚本使用其中前四个可见设备，不会自行扩展配额。显式空列表、重复编号和不足四卡都会直接失败。未设置时按 0、1、2、3 预检。服务器环境未就绪时不自动联网或安装依赖。

~~~bash
bash scripts/run_four.sh --preflight "$TASK/batch01"

export SEED=23 BASELINE=0.38
# 服务器准备阶段按相机尺度校准并导出 MODEL_SCALE
: "${MODEL_SCALE:?set model units per metre}"
bash scripts/run_four.sh "$TASK/batch01" \
  "$TASK/inputs/A/scene.npz" "$TASK/inputs/B/scene.npz" \
  "$TASK/inputs/C/scene.npz" "$TASK/inputs/D/scene.npz"
~~~

四个参数分别是四个独立案例的在线输入，文件名相同也可运行，重复指向同一个文件会被拒绝。每张卡各运行一次三策略实验。若是普通 DTU 标定数据，先按实际场景长度选定基线，示例 0.38 米仅用于匹配该尺度的案例。预检模式不启动模型。已设置 CAMI2V_CKPT 时同步核对摘要。完整模式要求同时设置 CAMI2V_REPO、CAMI2V_CKPT 和 MODEL_SCALE。

每次启动在根目录下新建 logs.随机串，内含 jobs.tsv、preflight.json、preflight.stderr 及各 slot 的独立日志。slot-0 至 slot-3 在批次根目录保存实验结果。脚本等待所有子进程退出，任一失败则整体以非零码结束。请在可持续运行的调度会话里以前台方式启动，避免 SSH 断线使进程退出。重跑时保持四个路径和顺序不变，在脚本名后加 --resume。进程中止留下 .running 锁时，先用 jobs.tsv 和服务器进程表核查旧进程已停止，再移除失效的空锁目录。不要并发写同一批次根目录。
