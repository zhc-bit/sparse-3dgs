# E1 的实拍初始化和模型输入

运行时只需一份固定的三视图输入。弱观测区和隐藏搜索体积在查询前确定，不使用扫描、保留相机图像或目标真值生成掩膜。控制实验用已知对应和相对深度，真实路线从同样三张照片重新提取特征。这两条路线分开报告。

## 服务器准备

代码、模型和数据都在服务器的持久化工作区内分开存放。本项目不自动下载权重。先检查服务器上已有的副本，按官方来源和获准渠道补齐缺失项，固定版本并验证文件摘要，再运行下列命令。只加载可信的原版模型，MASt3R 上游的本地加载器会反序列化 Python 对象并解析检查点中的模型描述。

| 环境变量 | 对应内容和核对版本 |
|---|---|
| MA_REPO | [MASt3R 源码](https://github.com/naver/mast3r/tree/f5209afc300cec36239a7ac992263f36847bbba0)，包含递归的 dust3r 和 croco 子模块 |
| MA_WEIGHTS | [官方 MASt3R 权重说明](https://github.com/naver/mast3r#checkpoints)中的 `MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth`。不需要检索模型或码本 |
| DA_REPO | [Depth Anything V2 相对深度源码](https://github.com/DepthAnything/Depth-Anything-V2/tree/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf)，指向仓库根目录 |
| DA_WEIGHTS | [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small) 的 `depth_anything_v2_vits.pth`，固定使用相对深度 ViT-S |
| E1_BASE | 已预处理的实拍输入 NPZ 文件路径 |
| E1_DIR | 本次运行的独立持久化目录，预先创建 logs 子目录 |

特征提取建议用独立环境。先按 GPU 驱动选含 SM 7.0 的 PyTorch 和匹配的 torchvision，按上游说明安装 MASt3R 与 dust3r 的 requirements，安装 OpenCV、NumPy 和 Depth Anything V2 所需依赖。只做两对稠密匹配，不需要执行图像检索和全局 SfM。取件与实验须遵循上游代码、权重和训练数据使用条款。核对脚本使用的模块来自指定仓库，避免在同一解释器中混用多版 MASt3R 或 DUSt3R。

```bash
set -euo pipefail
mkdir -p "$E1_DIR/logs" "$E1_DIR/input"
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 python -u -m e1.features \
  "$E1_BASE" "$E1_DIR/input/scene.npz" \
  --mast-repo "$MA_REPO" --mast-weights "$MA_WEIGHTS" \
  --da-repo "$DA_REPO" --da-weights "$DA_WEIGHTS" --device cuda \
  2>&1 | tee "$E1_DIR/logs/features.log"
```

检查 `input/scene.features.json` 中的状态为 `complete`、输入与权重 SHA-256、上游提交号和匹配数量。源码来自无 Git 元数据的归档时，提交号可能是 null，应在取件日志记录归档校验值。提取耗时从加载模型开始计算，不含前面的权重摘要检查。中断或状态为 failed 时保留旧目录，换新目录重试。程序拒绝覆盖已有输出。三个策略共享同一份输入，正式比较要分摊或分别计入首次提取开销。

## 阶段边界和数组约定

只读取 `images, K, w2c, labels, weak, hidden_box` 六个数组。前者是三张 256×256 RGB uint8 图。K 包含三套已同步裁切的像素内参，像素中心从 (0,0) 起算。外参采用世界到相机变换，参考相机为单位阵，平移以米为单位。其他数组见输入准备说明。标签 0 无效，正整数表示允许相连的同层区域。真实数据的标签质量会影响切边结果，应在实验记录中说明来源。

模型入口只附加以下两个数组。

- `matches` 每行是来源相机索引、参考像素 u 和 v、来源像素 u 和 v。来源为 1 或 2。MASt3R 依次匹配第 0 与第 1、2 张图。输入方图整体放大到 512×512，避免默认非方形裁切。互惠近邻匹配去掉边缘后按半像素缩放逆变换回工作坐标。方形输入与上游部分训练分辨率有差异，需在服务器验证实际匹配覆盖和重投影。
- `mono` 是第 0 张图的 256×256 相对逆深度。ViT-S 单独加载，RGB 归一化与 518 方形预处理对应官方输入。这个数组不携带米制绝对尺度。

## 几何求解和输出

`e1.initialize.initialize` 接受三视图、相机、匹配、单目输出和标签，核心仅需 NumPy。它对两条射线做最小二乘三角化，检查正深度和来源图重投影。首轮阈值为 0.5° 最小三角角与 1.5 像素重投影上限。相同参考像素的重复匹配只留重投影最小的一项。若候选最大深度比最小深度高出 5% 以上，保留两端深度供后续分析，排除这组定位锚。阈值是开发起点，并未完成跨场景校准。

在可靠锚处稳健拟合逆深度与单目值之间的正斜率仿射映射。每块四连通同层区域初始化为中位偏移，固定锚点，做 64 次带阻尼的局部调和迭代，约束逆深度梯度接近对齐后的单目梯度。跨区域不交换梯度。不能估计正尺度时，锚支撑区域仅靠锚插值，其余区域保留未定。

| 输出 | 语义 |
|---|---|
| `depth`、`support` | 参考相机的 Z 深度，米制。0 代表未定且深度 NaN，1 代表仅来自全局对齐先验，2 代表本连通域有锚。2 不代表其中每个像素都由实拍直接测量 |
| `anchor_uv`、`anchor_xyz` | 有效实拍锚的亚像素坐标和参考相机系三维位置。另保存来源相机与重投影误差 |
| `ambiguous_uv`、`ambiguous_depth` | 同一参考像素的冲突匹配及其深度两端，单位米。不会用于定姿或直接写成真实表面 |
| `mono_affine` | 正斜率和截距，无法拟合时均为 NaN |
| `surfel_xyz`、`surfel_uv`、`surfel_label` | 初始表面点位置、参考像素与来源层 |
| `surfel_normal`、`surfel_tangent`、`surfel_scale` | 朝向参考相机的法向、两条右手正交切轴、以米为单位的二维高斯标准差 |
| `surfel_rgb`、`surfel_alpha` | 参考实拍中的 RGB 值缩放至 0–1，初始不透明度为 0.5 |

默认每 4 像素取一个点。只在同层有效邻域上拟合导数，拒绝跨越大于 10% 的相邻深度突变。切向雅可比乘采样步距再做薄 SVD，奇异值乘 0.6 给出足迹尺度。局部无两条有效切向时不创建该点。这里实现的是参考视图分片离散曲面与切向高斯的初始化，未实现全视图 B 样条接缝优化、可微光栅化训练或完整原版 MAtCha。单元测试覆盖构造相机几何、分层、退化、冲突与模拟的离线文件接口。真实权重加载、V100 显存和 DTU 结果须在服务器另验。
