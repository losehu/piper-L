# X1W π0.5 仿真→真机对比（E1–E4b）

X1W 移动机器人 Piper-L 单臂"把外卖袋放进 / 取出后筐"任务上，**大规模仿真预训练到底帮不帮得上真机**的一组对照实验。五个实验共用同一份初始权重、同一套归一化统计和同一个验证集，只改变训练数据的来源与配比，因此验证指标可以直接横向比较。

训练框架是 JAX 版 [openpi](https://github.com/Physical-Intelligence/openpi) 的 `pi05`，8×H100 FSDP。本目录只包含实验代码、配置与结果；数据集与 checkpoint 体积过大未入库，路径见 `code/common.py`。

## 结论

| 实验 | 训练数据 | step | real 关节° | real 前10步° | real 夹爪 mm | sim 关节° | combined° |
|---|---|---|---|---|---|---|---|
| pi05_base（未训练） | — | 0 | 33.17 | 28.62 | 37.47 | 28.45 | 30.81 |
| **E1** 只用仿真 | sim | 12000 | 20.00 | 4.98 | 16.51 | **2.10** | 11.05 |
| **E2** 仿真预训练→真机微调 | sim 然后 real | 6500 | 6.44 | 2.04 | **3.74** | 3.71 | 5.08 |
| **E3** 只用真机 | real | 5500 | **5.99** | **1.88** | 3.86 | 7.71 | 6.85 |
| **E4** 协同训练 1:1 | sim+real，强制各半 | 5500 | 6.19 | 1.99 | 3.99 | 2.87 | **4.53** |
| **E4b** 协同训练按数据比 | sim+real，天然 93.2/6.8 | 7500 | 6.97 | 2.44 | 4.94 | 2.28 | 4.62 |

误差＝采样出的 50 步动作块与示教轨迹的平均绝对误差，关节为 j1..j6 的度数，夹爪为开口宽度毫米；"前 10 步"是机器人通常在重规划前真正执行的那一段。完整表格见 [`results/summary.md`](results/summary.md)，逐次验证见 [`results/all_steps.md`](results/all_steps.md)，曲线见 [`results/curves.png`](results/curves.png)。

**就这批真机数据量（336 段 / 22.7 万帧）而言：**

1. **仿真预训练没有在真机上胜过只用真机。** E3（5.99°）略优于 E2（6.44°）和 E4（6.19°）。仿真数据量是真机的 13.6 倍，但两者的视觉与动力学差距足以抵消这个优势。
2. **协同训练是保住仿真能力的办法。** E3 在仿真上退化到 7.71°，而 E4 只有 2.87°、真机仅比 E3 差 0.2°，`combined` 最好。要一个"两边都能用"的权重就选 E4。
3. **按真实数据比例采样（E4b）反而更差。** 每批 128 个样本里只有约 8.7 帧真机（E4 有 64 帧），真机监督信号少 7 倍多，真机误差退到 6.97°，仿真侧则是全场最佳（2.28°）。
4. **一个值得注意的副作用：** E4 把真机重复采样 13.6 倍，其真机验证 loss 从第 3000 步起就开始回升（过拟合）；E4b 的 loss 一路降到约 8000 步才拐头。E4b 在优化上更"干净"，但干净不等于在真机上更好——真机数据量才是瓶颈。

## 数据

`dataset/` 由两部分合并而成（`code/build.py`，真机在前、仿真在后，`lowdim.npz` + `episodes.json`）：

| 域 | 来源 | 训练 | 验证 |
|---|---|---|---|
| sim | MuJoCo 采集，12 个室内外场景 × 刚性/柔性袋、无导航 | 3840 段 / 3,099,146 帧 | 160 段 |
| real | X1W 真机遥操作 | 336 段 / 227,334 帧 | 60 段 |

- **状态/动作 7 维**：link1..6 关节弧度 + 夹爪开口（米）。关节 0–5 训练成**相对当前状态的增量**，夹爪保持绝对值（`transforms.DeltaActions`）。无导航仿真段的底盘列已丢弃——那几列并不是 0，机械臂反作用力会让位置保持控制器发出约 0.02~0.07 m/s 的修正。
- **相机**三路，预处理后均为正立 224×224 JPEG(q95)，`resize_with_pad` 与部署一致：

  | π0.5 槽位 | 内容 |
  |---|---|
  | `base_0_rgb` | head：仿真 `rot90 k=1`，真机 cam2 `rot90 k=-1` |
  | `left_wrist_0_rgb` | wrist：仿真 wrist，真机 cam0 |
  | `right_wrist_0_rgb` | lower：仿真 lower，真机 cam1 top_left |

- **提示词**（`code/prompts.py`）仿真与真机共用，forward/reverse 两条，确保仿真预训练可迁移。
- **归一化统计所有实验共享**（asset id `shared_sim_real`，`run.py stats`）：取全部真机训练帧 + 等量随机抽取的仿真训练帧。共享是横向可比的前提。

## 训练与终止条件

全部配置集中在 [`EXPERIMENTS.json`](EXPERIMENTS.json)：

| 实验 | 初始权重 | 训练集 | batch | peak LR | 预设步数 |
|---|---|---|---|---|---|
| e1_sim_only | pi05_base | `train_sim` | 128 | 5e-5 | 30000 |
| e2_sim_then_real | **E1 最佳 checkpoint** | `train_real` | 64 | 2.5e-5 | 20000 |
| e3_real_only | pi05_base | `train_real` | 64 | 2.5e-5 | 20000 |
| e4_cotrain | pi05_base | `train_mix`（强制 50/50） | 128 | 5e-5 | 30000 |
| e4b_cotrain_prop | pi05_base | `train_all`（天然比例） | 128 | 5e-5 | 20000 |

两种配比的实现（`code/x1w_data.py`）：`train_all` 把两个域拼进同一个索引空间，均匀采样自然得到 93.2% : 6.8%；`MixDataset`（`train_mix`）给真机分配 `n_sim` 个槽位并取模复用，等价于把真机上采样约 13.6 倍换取每批各半。

### 终止条件

学习率按**预设步数**做 cosine 衰减到 `peak_lr × 0.1`，但实际训练几乎都提前停止——判据写在 `code/validation.py` 的 `save_and_validate` 里，每 `save_interval` 步（E2/E3/E4/E4b 为 500）存盘并验证一次：

```
step >= min_step  且  最近 window 次评估的最好值  >  此前所有评估的最好值 × (1 - rel)
```

即**最近一个窗口没能把指标再压低 `rel`** 就判定平台期 → 等 checkpoint 落盘 → 只保留最佳的那个 → 写 `results/<exp>_STOPPED.json` → `os._exit(0)`。supervisor（`train.sh`）把退出码 0 当作正常结束，不再重启。

- `stop_metric`：选最佳 checkpoint 用的指标。E1 用 `sim/action_mae`（它没有真机数据），其余都用 `real/action_mae`。
- `stop_metrics`（可选，列表）：**平台期判定要求列表里每一个指标都停滞**，任何一个还在下降就继续训。E4b 用 `["real/action_mae", "real/flow_loss"]`，即同时看验证集 loss 和关节误差；未设置时退化为只看 `stop_metric`，E1–E4 的历史行为不变。最佳 checkpoint 始终按 `stop_metric` 选，所以与 E1–E4 仍然可比。
- `max_step` + `keep_all`：跳过平台期判定、跑到固定步数并保留每个 checkpoint 的 EMA 权重（`e4_cotrain_ckpts` 为 RL-Co 的 checkpoint 选择而用）。

各实验的实际参数与触发结果：

| 实验 | min_step | window | rel | 实际停在 | 最佳 | 触发原因 |
|---|---|---|---|---|---|---|
| e1_sim_only | 6000 | 3 | 3% | 12000 | 12000 | sim/action_mae 0.02545 vs 0.02573 |
| e2_sim_then_real | 3000 | 4 | 2% | 7000 | 6500 | real/action_mae 0.08604 vs 0.08688 |
| e3_real_only | 3000 | 4 | 2% | 5500 | 5500 | real/action_mae 0.08102 vs 0.08258 |
| e4_cotrain | 3000 | 4 | 2% | 5500 | 5500 | real/action_mae 0.08361 vs 0.08492 |
| e4b_cotrain_prop | 3000 | 4 | 2% | 9000 | 7500 | real/action_mae 0.09572 vs 0.09755 **且** real/flow_loss 0.00711 vs 0.00713 |

E4b 的真机误差在 7500 步触底后回升（6.97 → 7.00 → 7.05 → 7.05），验证 loss 也在 8000 步后抬头，所以预设的 20000 步并不需要跑满。

### 验证集与指标

固定 1240 帧：每个仿真验证段等间隔取 4 帧、每个真机验证段取 10 帧（160×4 + 60×10）。每次评估用 **EMA 权重**、固定帧、每个 batch 固定噪声，10 步 flow 去噪采样 50 步动作块，按 `domain/task/bag` 分组统计；`combined` 是 sim 与 real 两个域均值的均值。

> **单位坑（曾经标错过一次）**：经过 `data_loader.transform_dataset` 的 batch 与 `model.sample_actions` 的输出都在**归一化动作空间**（分位数归一化，关节还是相对当前状态的增量）。直接拿这两者的误差**不能叫"度"或"毫米"**。分位数归一化逐维是仿射且不截断的，所以 `物理误差 = 归一化误差 × (q99 − q01) / 2`，必须**先逐维换算再求平均**。带 `_norm` / `action_mae` 的键是归一化空间，`joint_mae_deg` / `gripper_mae_mm` 才是物理单位。

## 运行

```bash
source env.sh                      # X1W_RUN_ROOT / X1W_NAME / $PY

# 数据准备（一次性）
$PY code/prepare_sim.py frames --workers 96   # 仿真帧编码
$PY code/prepare_sim.py lowdim                # 仿真低维 + 划分验证集
$PY code/build.py                             # 与真机数据合并
X1W_EXP=e1_sim_only JAX_PLATFORMS=cpu $PY code/run.py stats    # 共享归一化统计

# 单个实验
X1W_EXP=<exp> JAX_PLATFORMS=cpu $PY code/run.py check   # 数据管线断言（含采样比例校验）
X1W_EXP=<exp> $PY code/run.py smoke --steps 20          # 冒烟：几步训练 + 一次验证，不存盘
bash train.sh <exp> 0,1,2,3,4,5,6,7                     # 带崩溃自动续跑的 supervisor

# 整条流水线（后台，ssh 立刻返回）
setsid nohup bash pipeline.sh     > /dev/null 2>&1 < /dev/null &   # E1 → E2 ∥ E3
setsid nohup bash pipeline_e4.sh  > /dev/null 2>&1 < /dev/null &   # E4
setsid nohup bash pipeline_e4b.sh > /dev/null 2>&1 < /dev/null &   # E4b

# 结果
$PY code/reeval.py <exp>@<step> <ckpt>/params   # 物理单位复评保留下来的 checkpoint
$PY code/summarize.py                           # results/summary.md + curves.png
$PY code/steps_table.py                         # results/all_steps.md
$PY code/cmp_e4.py                              # E4 vs E4b 同步数对照
```

**冒烟自检的一个好习惯**：`run.py smoke` 在 step 0 的验证结果应当与 `results/summary.md` 里 `pi05_base` 那一行完全一致；接着上一个实验权重继续训练时（如 E2），step 0 的结果应当与上个实验最佳 checkpoint 的结果一致。对不上就说明验证集、归一化或初始权重加载错了。

一个 checkpoint 约 42 GB（含优化器与 EMA），所以验证钩子只保留 best 和 latest。部署只需要 `params`（EMA 权重，约 12 GB）、`assets`（归一化统计）和 `_CHECKPOINT_METADATA`，不要拷 `train_state`。

## 目录

| 路径 | 内容 |
|---|---|
| `EXPERIMENTS.json` | 全部实验的超参与终止条件 |
| `code/prepare_sim.py`、`build.py`、`prompts.py`、`common.py` | 数据准备、合并、提示词与路径常量 |
| `code/x1w_config.py`、`x1w_data.py` | openpi TrainConfig、相机映射、增量动作、各训练集与配比实现 |
| `code/run.py` | `stats` / `check` / `smoke` / `train` 四个入口 |
| `code/validation.py` | 共享验证、物理单位换算、checkpoint 裁剪与早停 |
| `code/reeval.py`、`summarize.py`、`steps_table.py`、`cmp_e4.py` | 复评与报表 |
| `code/export_bf16.py`、`export_s2r.sh`、`deploy_check.py` | 机械臂部署用 bf16 权重导出与核对 |
| `code/to_pytorch.py`、`dump_val_batch.py`、`check_pt_vs_jax.py` | JAX→PyTorch 转换（RL 后训练用）与逐位核对 |
| `code/crb_select.py`、`crb_driver.sh` | coverage-reliability checkpoint 选择（供 `rl-co-x1w` 分支的 RL-Co 阶段二使用） |
| `results/` | 汇总表、曲线、各实验的 best/STOPPED/管线校验记录与逐次验证日志 |

导出 bf16 权重时注意：`export_s2r.sh` 遇到同名目录会直接跳过且不报错，而不同实验的最佳步数可能相同（E3 与 E4 都是 5500），冲突时要换一个不重复的名字和 id，否则机械臂上会悄悄用到另一个实验的权重。
