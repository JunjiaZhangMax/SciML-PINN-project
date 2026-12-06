# 完整实验配置

基线按问题和实验用途命名：`forward_baseline`、`inverse_baseline`。JSON 文件名、`name` 和默认运行目录名一致。做对照实验时，按研究问题建目录，再用观测数、噪声和种子区分各组，例如 `runs/inverse_noise/n100_noise0.05_seed0/`。

- forward_baseline.json：已完成的正问题基线，结果见同名 runs 子目录。
- inverse_baseline.json：5,000 个无噪声观测、seed 0、50,000 步 Adam。训练完成后结果位于 `runs/inverse_baseline/`。
- [inverse_adam5k_lbfgs50k_seed0.json](inverse_adam5k_lbfgs50k_seed0.json)：密集无噪声反问题。先做 5,000 步 Adam（学习率从 0.001 降至 0.0001），再做最多 45,000 次 L-BFGS 迭代。文件名沿用早期的 50k 标记。
- [inverse_n100_noise05_seed0.json](inverse_n100_noise05_seed0.json)：100 个观测点、5% 噪声的反问题对照。
- [inverse_factorial/](inverse_factorial/)：报告中两种观测数量、两档噪声、五个配对种子的完整配置。同一组先跑 `_lb2000`，再跑 `_lb5000`。后者读取前者的检查点，继续 3,000 次 L-BFGS 迭代。两次运行要用同一个运行目录根路径。
- 正问题窗口实验从 [第一窗](forward_window_0_4_adam10k_lbfgs5k_seed0.json) 开始，再运行 [第二窗](forward_window_2_6_adam10k_lbfgs5k_seed0.json) 和 [第三窗](forward_window_4_8_adam10k_lbfgs5k_seed0.json)，共享运行目录根路径，以便后窗加载前窗检查点。[0 到 8 的单窗控制组](forward_single_0_8_seed0.json) 可以独立运行。

自己设计反问题对照时，只需选一份基础配置并列出要变化的值。例如固定 100 条速度观测，比较三档噪声，每档重复三个种子：

```powershell
python scripts/run_inverse.py --observations 100 --noise 0 0.01 0.05 --seeds 0 1 2 --steps 2000 --runs runs/noise_pilot
```

默认仅预览，末尾加 `--run` 才逐组训练。列表取所有组合；每个种子在不同条件下配对抽样。脚本使用固定额外 PDE 点，数量、测试集、网络和学习率来自同一份基础配置（用 `--base` 指定）。2,000 步用于初筛。每组完整配置和指标随训练保存，全组结束后 `summary.csv` 汇总本次选中的各组。重复同一条命令会跳过已完成组、从已有检查点续训。不同预算请换一个 `--runs` 目录。
