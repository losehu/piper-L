# RL-Co（仿真在線 RL + 真機 SFT）在 X1W 上的實施計劃

參考：
- RL-Co：arXiv 2602.12628 "Beyond Imitation: Reinforcement Learning-Based Sim-Real Co-Training for VLA Models"（作者代碼 RLinf）
- checkpoint 選擇：arXiv 2611.01565 "Beyond Validation Loss: Coverage and Reliability Dynamics in Robot Policy Pretraining"

## 第一階段：SFT 初始化（= 我們的 E4，仿真 + 真機 50/50）

論文第一階段就是仿真和真機混合的 SFT，和 E4 的做法一致，所以直接複用，不重訓新配方。

問題：原來的 E4 為了省磁碟，只留了最好的那個 checkpoint（第 5500 步），選不了別的。
做法：用完全相同的設定重跑一次（`e4_cotrain_ckpts`），固定跑 10000 步，每 500 步的 EMA 權重全部保留（20 個，約 271 GB）。
已核對前 1500 步的驗證結果和原來的 E4 一致（小數點後第 4 位的差別來自 GPU 歸約的非確定性）。

## 選第幾步作為 RL 的起點

不用驗證 loss，也不用最低的動作誤差。按 2611.01565：監督預訓練後期，**可靠性**（pass@1，平均動作誤差）還在變好，但**覆蓋度**（large-k pass@k，「k 次裡至少有一次能做對」）已經開始下降。RL 需要覆蓋度：採樣不到的動作無法被強化。

離線判據（論文 Eq. 4.2–4.5，不需要任何閉環 rollout）：

1. 固定一批留出狀態和噪聲，所有 checkpoint 共用（matched noise）。
   我們的 bank：880 個狀態（仿真剛體 320、仿真軟袋 320、真機 240），每個狀態 64 個固定噪聲。
2. 每個 checkpoint 用部署時的採樣器（10 步 flow）採 64 條動作塊，記錄**物理單位**下整塊 50×7 個元素的均方誤差。
3. 逐狀態取 19 個分位數（0.05~0.95），對狀態求平均得 Q̄(u)。
4. 每個分位數在 log 空間跨 checkpoint 做 min-max 歸一化。
5. R_cov = u<0.5 的平均（覆蓋度），R_rel = u≥0.5 的平均（可靠性）。
6. 選 argmin max(R_cov, R_rel)，平手取更早的。

沒有可調的權重：minimax 本身保證不會選出「只有一邊好」的 checkpoint。
程式：`code/crb_select.py`（bank / errors / select 三個子命令）。
按論文，選出來的步數通常**早於**驗證誤差最低的那一步。

## 第二階段：仿真在線 RL + 真機 SFT

總損失（論文 Eq. 2）：`L_total = L_RL + β · L_SFT(θ; D_real)`，SFT 項**只用真機示範**。論文 pi05 的 β 在 0.1~1.0 之間，RLinf 例子默認 0.2。

- 算法：PPO（actor-critic、GAE、ratio 裁剪、value 裁剪、熵獎勵），flow 動作頭用 ReinFlow 的 learnable noise（RLinf 的 `flow_noise`，`joint_logprob: True`）。
- 實現：用作者的 RLinf（PyTorch）。我們的權重是 JAX openpi 訓練的，用 openpi 自帶的 `convert_jax_model_to_pytorch.py` 轉換，轉完要逐幀核對和 JAX 推理一致。
- 環境：我們自己的 MuJoCo 仿真，**只用剛體袋**，12 個場景和 16 種袋子顏色保持隨機，forward 和 reverse 兩個任務一起訓。接到 RLinf 的 `SubprocVectorEnv`（CPU 多進程）。
- 獎勵：按論文 pi05 的稀疏設計 —— 夾起成功 +0.2，放到位 +1.0，放好之後袋子又掉出來 −0.4，其餘為 0。
- 吞吐實測（h100，單進程，chunk 25）：物理 95 步/秒（3.2 倍實時），三路 224×224 渲染只佔 2%。192 核可以開幾十個並行環境。

## 已完成的第二階段準備（2026-12-07）

- RLinf 裝好在 h100 `/data/nvme0/lingfang/rlco_x1w_20261206/RLinf/.venv`（torch 2.11+cu130、transformers 4.53.2、jax 0.5.3 都在）。
- 第 5000 步權重已轉成 PyTorch：`x1w_sim2real_pi05_20261203/export/pt_e4ck_5000`。
- **轉換已核對**：用 transform 之後的同一批 observation、同一組固定噪聲，RLinf 自己的 pi0 和 JAX 的輸出在歸一化動作空間平均差 0.00107，是模型自身誤差 0.0263 的 4%（約 0.075°）。屬於數值差異，不是轉換錯誤。
  - 腳本：`code/dump_val_batch.py`（JAX 端）、`code/check_pt_vs_jax.py`（RLinf 端）。

## 第二階段的實現（2026-12-07，已接通）

程式都在 h100 的 RLinf clone 裡：`/data/nvme0/lingfang/rlco_x1w_20261206/RLinf`

| 檔案 | 作用 |
|---|---|
| `rlinf/envs/sim/x1w/x1w_env.py` | X1W 環境：每個 worker 進程裡放 N 個獨立 MuJoCo 模擬器，`reset / step / chunk_step / 自動重置 / 稀疏獎勵` |
| `rlinf/envs/__init__.py` | 註冊 `env_type: x1w` |
| `rlinf/envs/action_utils.py` | `prepare_actions` 的 x1w 分支（7 維絕對關節目標 + 夾爪寬度，原樣下發） |
| `rlinf/models/embodiment/openpi/policies/x1w_policy.py` | 把 JAX 訓練的 transform 原樣移植：三路相機槽位、6 個關節走 delta、夾爪絕對 |
| `rlinf/models/embodiment/openpi/dataconfig/x1w_dataconfig.py` | dataconfig，順便掛上真機數據的 reader |
| `examples/embodiment/config/env/x1w_bag.yaml` | 環境配置（剛體袋、forward+reverse、900 步 = 30 秒） |
| `examples/embodiment/config/x1w_ppo_co_training_openpi_pi05.yaml` | 第二階段的實驗配置 |

幾個容易出錯、已經踩過的點：

- **真機數據不用轉 LeRobot**。RLinf 的 SFT data loader 最後調用的是 openpi 的 `create_torch_dataset`，而第一階段的 `x1w_data.install()` 正好 patch 的就是這個函數（`repo_id` 以 `local/x1w_` 開頭時走我們自己的 JPEG blob + lowdim.npz reader）。所以 `sft_data_path: local/x1w_train_real` 直接讀到第一階段用的同一批真機示範、同一個 train/val 劃分。
- **歸一化必須鎖在權重自帶的 assets 上**。`get_openpi_config` 在 `repo_id` 被覆蓋時會把 `asset_id` 改寫成配置裡的 repo_id，於是找不到 norm_stats；要在 `actor.model.openpi_data.norm_stats_path` 指到 `pt_e4ck_5000/assets/shared_sim_real`。
- **delta mask 的長度要和第一階段一致（7，不是 32）**。`DeltaActions` 用 mask 的長度去索引 state，寫成 32 會直接 broadcast 報錯（幸好報錯了，否則就是靜默的動作錯位）。
- **相機槽位**。RL 這邊的 observation 走 RLinf 的通用鍵 `main_images / wrist_images / extra_view_images`（其他鍵會被 `PolicyObsSpec` 丟掉），`X1wInputs` 再把它們放回 `base_0_rgb ← head`、`left_wrist_0_rgb ← wrist`、`right_wrist_0_rgb ← lower`。
- **prompt 用第一階段的長 prompt**（`code/prompts.py` 的 `PROMPTS`），不是 `x1w.episode.TASKS` 的採集短句，否則條件變了、策略會悄悄退化。
- **只渲染每個 chunk 的最後一幀**。策略只看那一幀，全渲染要多花約 4 倍物理時間；錄影時關掉這個開關。

### 獎勵的定義（踩過的坑）

稀疏獎勵本身只有三個數字，但「什麼算抓到了」很容易寫錯，而且錯了不會報錯，只會讓 RL 學到奇怪的東西。

第一版寫成「兩根手指都碰到袋子」就給 +0.2。結果 2 秒的 smoke run 裡就刷出了獎勵 —— 手爪張開著從袋子上掃過去也算。
第二版加了「而且袋子離地」，forward 又拿不到了 —— forward 的袋子在地上，夾住的那一刻還沒抬起來，reverse 的袋子在筐裡，從來不碰地，兩個方向的判據變得不一樣。

最後的定義：**兩根手指都接觸袋子 + 手爪處於 squeeze 狀態 + 開口寬度 > 8 mm**。squeeze 這個條件就足以排除「張著手掃過去」，不需要再要求離地。

為了不讓這種錯誤再悄悄溜過去，寫了 `test_x1w_reward.py`：
- 保持起始姿態空轉 3 秒，兩個任務都必須得 0 分；
- 腳本化的抓取必須剛好 +0.20，完整腳本跑完必須 +1.00 且 success。

四種組合現在全過。另外 `terminate_on_success` 改成放好之後再等 1 秒才結束，否則 −0.4 的「放好又掉出來」永遠觸發不了。

### 採樣步數

rollout 的時間幾乎全花在 flow 的去噪循環上。用同一批 observation 和同一組噪聲比較：5 步相對 10 步，關節平均差 0.39°（p95 1.16°），而策略自身相對示範的誤差是 6° 量級。所以 RL 用 5 步（也正好是 RLinf pi05 的默認值），rollout 快一倍。

### 一個進程只放一個模擬器

滿配第一次跑（每個 env 進程 4 個模擬器）在三分鐘後死掉：MuJoCo 在 `render()` 裡直接 SIGABRT，沒有任何錯誤訊息，整個 job 連帶結束。縮小版（每進程 1 個模擬器）跑完一整個迭代沒事。

查的過程：
1. 先懷疑 EGL 把所有 context 都開在 GPU 0 —— 確實如此（EGL 不看 CUDA_VISIBLE_DEVICES），於是按 worker 綁到自己的 GPU（`MUJOCO_EGL_DEVICE_ID`），每個 context 實測 220 MiB。綁了之後還是崩。
2. 再懷疑 `Renderer.close()` 的釋放順序（先放 GL context、後放 mjrContext），因為每換一個場景就要重建渲染器。寫了壓力測試（4 個模擬器、200 個 chunk、約 264 次換場景）—— **沒復現**。順序還是改成安全的先 mjr 後 GL，但它不是主因。

最後的做法不是繼續查，而是繞開：把 env 的進程數從 8 提到 32（`component_placement` 寫成 `env: 0-7:0-31`，每張卡 4 個進程），**每個進程只放一個模擬器**。這正好是沒出過問題的配置，而且物理是單線程的 —— 一個進程裡 4 個模擬器一共只有 75 步/秒，各自獨佔一個核則是各 95 步/秒，192 核還遠沒用滿。

### 崩潰的真正原因：每張卡上的 GL context 數量

查了五輪才定位。決定性的證據是最後一次：**rank 17 和 rank 19 在同一個 0.5 秒裡一起 abort，而它們正是共用 GPU 4 的兩個進程**。所以不是某個 episode 的物理發散（加的發散檢查一次都沒觸發），也不是每個進程裡放幾個模擬器（改成一進程一個照崩），而是**一張卡上同時存在多個 MuJoCo context、旁邊還有一個吃顯存的訓練進程**。能跑通的那次 smoke run 每張卡只有 1–2 個 context。

修法兩條：
1. **一個進程只開一個 EGL context，所有渲染器共用**（`_share_one_gl_context()`）。我們的渲染尺寸都是 224×224，MuJoCo 把每個 model 的 GL 物件上傳到當前 context，所以一個 context 可以服務所有場景。順帶也消滅了「每換一個場景就建一個、毀一個 context」的churn。驗證過：4 個模擬器 1 個 context，畫面各不相同，40 次換場景後仍正常。
2. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` —— PyTorch 的分配器從不還顯存，而 GL 驅動遇到顯存不足沒有優雅路徑，直接 abort 進程。

另外保留了物理發散的檢查（qpos/qvel 非有限或速度超界就記日誌、截斷 episode、絕不送去渲染）—— 它不是這次的原因，但是個該有的防護。

### 第一個迭代的真實耗時（32 環境、900 步 episode、每次推理執行 20 步）

| | 秒 | 佔比 |
|---|---|---|
| actor 訓練 | 258 | 67% |
| rollout + 環境 | 114 | 30% |
| 權重同步 | 12 | 3% |
| **合計** | **386** | 6.4 分鐘 |

200 個迭代約 21 小時。要再快可以把 `update_epoch` 從 2 降到 1（訓練減半，迭代約 4.3 分鐘），代價是每批數據只更新一次。

## 狀態

- [完成] 第一階段重跑 `e4_cotrain_ckpts`，10000 步，20 個 checkpoint 全保留。
- [完成] CRB 選擇：**選第 5000 步**。見 `CRB_RESULT.md`。
- [完成] RLinf 環境安裝、第 5000 步權重轉 PyTorch 並核對數值。
- [完成] X1W 環境適配、dataconfig、真機 SFT 數據接通（不需要轉 LeRobot）、獎勵判據與測試、YAML 配置。
- [進行中] 第二階段正式訓練，2026-12-07 12:46 開跑，200 個迭代約 21 小時。
  - 日誌 `rlco_x1w_20261206/rl_run.log`，TensorBoard 在 `RLinf/logs/<時間戳>-x1w_ppo_co_training_openpi_pi05/`。
  - 每 20 個迭代存一次權重（約 16 GB）並錄 32 段評估視頻。
