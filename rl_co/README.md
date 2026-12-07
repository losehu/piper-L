# X1W 取放外卖袋：RL-Co 第二阶段（仿真在线 RL + 真机 SFT）

X1W 轮腿机器狗 + Piper-L 机械臂，外卖袋在地面与后筐之间取放（forward：地面 → 后筐；reverse：后筐 → 地面）。
按 RL-Co（arXiv 2602.12628）实现第二阶段：`L_total = L_RL + β · L_SFT(θ; D_real)`，RL 在 MuJoCo 仿真里做
（只用刚体袋，12 个场景、16 种袋子颜色随机），SFT 项只用真机示范。基于作者的 RLinf（PyTorch）。

> **状态（2026-12-07）：未完成，已停止。** 正式训练跑到 5/200 个迭代后卡死（原因见下文“已知问题”），
> 已手动停掉。本目录是代码备份，没有训练出的 RL 权重。

## 目录

| 路径 | 内容 |
| --- | --- |
| `rlinf/envs/sim/x1w/x1w_env.py` | X1W 环境：每个 worker 进程 N 个 MuJoCo 模拟器，`reset / step / chunk_step`、自动重置、稀疏奖励、物理发散保护、EGL context 共享 |
| `rlinf/models/embodiment/openpi/policies/x1w_policy.py` | 第一阶段 JAX transform 的移植：三路相机槽位、6 关节 delta + 夹爪绝对（mask 长度 7） |
| `rlinf/models/embodiment/openpi/dataconfig/x1w_dataconfig.py` | openpi dataconfig，挂上真机数据 reader（不需要转 LeRobot） |
| `examples/embodiment/config/env/x1w_bag.yaml` | 环境配置（刚体袋、forward+reverse、900 步 = 30 s） |
| `examples/embodiment/config/x1w_ppo_co_training_openpi_pi05.yaml` | 实验配置（PPO + flow_noise，β=0.2，32 env，chunk 20，5 步去噪） |
| `patches/rlinf_registration.patch` | 对 RLinf 已有文件的改动：注册 `env_type: x1w`、action 分支、dataconfig 注册、安装脚本 |
| `scripts/` | 启动脚本 `run_rl.sh` / `smoke_rl.sh`，测试 `test_x1w_env.py` / `test_x1w_reward.py` / `test_sft_loader.py`，诊断 `denoise_steps.py` / `egl_cost.py` / `stress_resets.py` / `repro_hang.py` |
| `stage1_code/` | 第一阶段（E1–E4 SFT、CRB 选择、JAX→PyTorch 转换）代码快照；RL-Co 依赖其中的 `x1w_data.py`、`prompts.py` |
| `PLAN.md` | 完整实施记录（繁体）：设计、踩过的坑、崩溃排查 |
| `CRB_RESULT.md`、`crb_selection.png`、`selection.json` | 第一阶段 checkpoint 选择（arXiv 2611.01565）结果：选 E4 复跑的第 5000 步 |

## 复现

上游 RLinf：`https://github.com/RLinf/RLinf`，基线 commit `c554a1a7e8616b5070a3133a5823ea1713d607d9`。

```bash
git clone https://github.com/RLinf/RLinf && cd RLinf
git checkout c554a1a7e8616b5070a3133a5823ea1713d607d9
git apply /path/to/rl_co/patches/rlinf_registration.patch
cp -r /path/to/rl_co/rlinf /path/to/rl_co/examples .
# 按 RLinf 文档装好 .venv（openpi 依赖），然后：
bash /path/to/rl_co/scripts/run_rl.sh      # 脚本里的路径是 h100 上的实际路径，换机器要改
```

外部依赖（不在本仓库）：
- 仿真器 `x1w_collect`（losehu/data-collect 仓库的 `x1w/`），配置项 `sim_path`；
- 第一阶段运行目录 `X1W_RUN_ROOT`（数据集 JPEG blob + `lowdim.npz`、`code/`），即 `stage1_code/` 所在位置；
- 初始化权重：E4 复跑第 5000 步转成 PyTorch（`export/pt_e4ck_5000`，含 `assets/shared_sim_real` 归一化），由 `stage1_code/to_pytorch.py` 生成。

## 已验证的部分

- JAX → PyTorch 转换：同一批观测和噪声，归一化动作空间平均差 0.00107（模型自身误差的 4%）。
- 真机 SFT loader：batch `(16, 50, 32)`，三路相机 `(16, 3, 224, 224)`，用权重自带的 norm stats。
- 奖励（`test_x1w_reward.py`）：两个任务原地空转 3 s 都是 0；脚本化抓取 +0.20；完整脚本 +1.00 且 success。
- 训练前 5 个迭代：每迭代 311–386 s（actor 训练 67%，rollout 30%），`grad_norm` 90 → 4–10，
  `critic/explained_variance` −185 → 0.17，`r` 0–0.025，`success_once` 0。

## 已知问题：渲染在 NVIDIA EGL 驱动里活锁

第 6 个迭代的 rollout 里，8 个 env worker 全部卡在 `Renderer.render → renderGeom → libnvidia-eglcore.so`，
CPU 100%、GPU 0%，持续 2.5 小时不前进。同一时刻另起新进程在同一张卡上建 EGL context 渲染一切正常，
所以是长期存活的 worker 进程内部状态出了问题。

这和此前的 SIGABRT（每张卡多个 EGL context 与 PyTorch 训练进程共存时驱动直接 abort）是同一类问题：
`_share_one_gl_context()` 把“崩溃”变成了“卡死”，没有根治。最可能的原因是每次 `reset()` 换场景都要
销毁并重建 `mujoco.Renderer`（新的 `MjModel`），几千次重建全压在同一个永不释放的 context 上。

下一步（未做）：
1. 按场景缓存/复用渲染器，或让 Episode 复用同一个 `MjModel`，使每个进程整个 run 只建有限几个 mjrContext；
2. 不行就换 OSMesa 纯 CPU 渲染，把 GL 驱动移出链路；
3. 先用 `scripts/repro_hang.py`（8 进程 × 4 模拟器 + 模拟训练负载，只渲染不训练）跑满一小时确认不再卡，再正式训练。
