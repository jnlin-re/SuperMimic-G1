# SuperMimic-G1

宇树 G1（29 自由度）的全身运动跟踪策略微调、ONNX 导出和 SpacemiT K3 板端评测。

[观看仿真演示](https://norin.top/embodied-chip-bench/g1-wbc-bench.html) · [逐项结果与线程扫描](results.json) · [MIT 许可](LICENSE)

这套代码基于 [SuperMimic-Reproduced](https://github.com/Mr-Zqr/SuperMimic-Reproduced/tree/01cadfef8cfbb3bff5662a8e3b8b050b6fd0e749) 的社区实现。训练沿用上游解析奖励，加入腰部和踝关节电枢惯量随机化、回放数据异常截断与模型回滚。部署时把运动编码器与动作解码器导出为静态 FP32 图，在目标设备上比较执行后端、线程数和跟踪误差。

## 实验结果

| 实验 | 历史记录 | 计算方式 |
| --- | --- | --- |
| 策略微调 | 4 张 A100 并行 60.88 分钟，约 4.06 GPU 小时 | 共 9,100 轮、3,580 次更新，评测使用第 9,000 轮策略 |
| MuJoCo 运动跟踪 | 18 / 19 项通过，MPJPE 为 66.0 mm | 各帧对齐骨盆后计算 14 个刚体的位置误差，逐任务等权平均，包含失败项 |
| K3 策略推理 | 8 线程 P50 为 2.1017 ms，P99 为 2.1823 ms | SpaceMIT 执行后端，预热 30 次后测量 240 次推理 |
| K3 闭环仿真 | 6 / 6 项通过，策略 P50 的中位数为 2.14 ms | 50 Hz 策略，200 Hz 物理仿真，单独计时 |

仿真通过率衡量片段末段的姿态稳定性。历史 19 项中，12 项常规动作和 1 项扰动测试要求末 20 帧中至少 80% 通过，6 项 CMU 动作要求末 15 帧中至少 75% 通过。未通过的动作为 `cmu_88_09_stretch_cartwheel`。板端评测沿用独立的六项协议，按参考高度和朝向检查最后 25 帧是否全部通过，短片段取全部帧。这里的 K3 实测指开发板上运行推理和 MuJoCo，没有在实体 G1 上执行动作。

## 先跑 CPU 测试

使用 Python 3.12。下面的测试包含历史结果复算、MPJPE 平移不变性、后端回退检测和一个小型 MuJoCo 闭环，无需下载权重。

```bash
python -m pip install numpy onnxruntime "mujoco>=3.5,<4"
python -m unittest -v
```

## 导出已有策略

导出只需要 PyTorch、NumPy、ONNX 和 ONNX Runtime。使用可信的、包含 `policy` 字段的 G1 训练存档或策略文件。输出路径应为新目录。

```bash
python -m pip install "torch>=2.8" onnx onnxruntime numpy
python export_policy.py --checkpoint checkpoints/policy.pt --out bundle
python benchmark.py --bundle bundle --out runs/cpu
```

导出器对应上游默认的五层运动编码器和五层解码器，使用 10 帧历史、10 帧目标和 `anchor_obs=False`。输出为 ONNX opset 17。输入 `obs_hist` 的形状是 `[1,930]`，按观测类型排列历史。输入 `goal` 的形状是 `[1,680]`，从当前帧开始取连续 10 帧，尾部重复末帧。输出 `action` 为 `[1,29]`。

不提供动作片段时，导出器使用 32 组固定种子的随机输入检查 PyTorch 与 ONNX Runtime CPU 的最大绝对误差是否小于等于 `1e-4`。这些输入仅供数值检查和推理计时，不能验证跟踪效果。

## 微调

使用 Linux、支持上游 CUDA 环境的 NVIDIA GPU 和 uv。以下命令从本仓库根目录执行，将训练依赖放在相邻目录。训练环境由上游的 `uv.lock` 固定。

```bash
git clone https://github.com/Mr-Zqr/SuperMimic-Reproduced.git ../SuperMimic-Reproduced
UP="$(cd ../SuperMimic-Reproduced && pwd)"
git -C "$UP" checkout --detach 01cadfef8cfbb3bff5662a8e3b8b050b6fd0e749
uv sync --project "$UP" --frozen
```

1. 从 [RayZhao/supermimic_getup](https://huggingface.co/RayZhao/supermimic_getup/tree/4e7a558a4a08bcf8f700bff0fa408c0ebe82f5d6) 获取完整的 `training_state_ckpt_0260000.pt`，放入 `checkpoints/`。微调需要世界模型、策略和价值网络的完整状态。
2. 准备有使用权限、已重定向到 G1 的 CSV。下例假设原始采样率为 30 Hz，请按数据实际帧率设置。上游转换器输出 50 Hz NPZ，每个动作一个文件。
3. 根据显存调整并行环境数和批量大小。时间预算按每 100 轮检查一次，启动编译时间单独记录。

```bash
uv run --project "$UP" --frozen python "$UP/scripts/data/csv_to_npz_batch.py" \
  --input-dir data/csv --output-dir data/npz --input-fps 30 --output-fps 50
uv run --project "$UP" --frozen torchrun --standalone --nproc-per-node=4 finetune.py \
  --npz-dir data/npz --warmstart checkpoints/training_state_ckpt_0260000.pt \
  --num-envs 4096 --batch-size 4096 --max-minutes 60.5 --out-ckpt checkpoints/policy.pt
```

`checkpoints/policy.pt` 存放结束时的策略。`runs/g1/` 包含训练记录与每 1,500 轮保存的完整检查点。要比较同一轮次，可将导出参数指向该轮的文件，例如 `runs/g1/ckpt_0009000.pt`。单卡可用 `--nproc-per-node=1`，并行环境总数和学习率会随进程数改变。

## 导出闭环评测包并在 K3 上运行

在训练环境中选择一个或多个 50 Hz NPZ 文件。每个文件的主文件名应唯一。导出器会生成 MuJoCo XML、所需网格、参考动作、PyTorch 闭环结果和取自真实仿真输入的校验向量。

```bash
uv run --project "$UP" --frozen --with onnx --with onnxruntime python export_policy.py \
  --checkpoint checkpoints/policy.pt --out sim-bundle --clips data/npz/*.npz
python benchmark.py --bundle sim-bundle --out runs/cpu-sim
```

将 `sim-bundle/` 和 `benchmark.py` 一起复制到开发板。板端需要 NumPy、可导入的 MuJoCo Python 绑定、厂商提供的 ONNX Runtime 和 `spacemit_ort`。历史环境为 MuJoCo 3.5.0 的 K3 绑定和 ONNX Runtime 1.24.2+spacemit.a1。请保留厂商运行库。

```bash
python benchmark.py --bundle sim-bundle --spacemit --out runs/k3
```

脚本对 SpaceMIT 扫描 1、2、4、8 线程，对 CPU 扫描 1、4、8 线程。若所选后端没有成功注册，程序会停止。每组测量同时报告时延和相对 PyTorch 输出的误差。闭环使用目标后端 P50 最低的线程配置，结果写入 `summary.json` 和 `rollouts.npz`。

## 来源与范围

训练循环和策略结构改编自 Yuxi Liu 的 MIT 许可实现。原作者声明保留在 [LICENSE](LICENSE)。本项目使用社区预训练权重，与官方实现无隶属关系。

仓库提供脚本和脱敏统计。使用者需自行取得权重、动作数据、机器人资产和板端运行库，并遵循各自的许可。原始训练集和完整的 19 项评测片段未随仓库分发。使用自己的片段时，脚本按板端协议评测，结果不能直接替代上表的历史记录。
