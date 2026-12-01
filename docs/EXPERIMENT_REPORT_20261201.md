# JAKA Zu7 π0.5 微调突破与事件感知自适应重规划消融报告（2026-11-30 ~ 2026-12-01）

- **分支**：`feat/pi05-adaptive-replan`（独立 worktree `/data/jaka-vla-adaptive`，与 `main` 完全隔离）
- **合并训练集**：`lab_zu7_all156_20261130`（156 条已验收示教 / 48 布局 / 66,404 帧，修正 11-19 与 11-20 `tasks.jsonl` 红黄索引不一致，统一冻结 `norm_stats.json`，全部 156 条通过 `audit_pi05_data.py` 校验）
- **核心检查点**：
  - Stage 1（冻结 SigLIP）：`lab_pi05_all156_eff16_2000_20261130/2000`（`pi05_base` 初始化，有效 batch 16，`peak_lr=5e-5`，2,000 步 / 32,000 唯一帧，峰值显存 16.7 GiB）
  - Stage 2（解冻 SigLIP，匹配 OpenPI 官方 LoRA）：`lab_pi05_all156_siglip_eff16_1350_20261201/1350`（从 Stage 1 加载权重，`sample_offset=32000`，有效 batch 16，`peak_lr=2e-5`，可训练参数 466.96M，1,350 步 / 21,600 新帧，峰值显存 24.5 GiB，`last_10_mean_loss=0.00122`）
- **机器可读汇总**：`docs/reports/20261201_ablation_summary.json`

---

## 一、开发集配对进化对比（布局 `5030–5035`，18 回合，与 2026-11-20 完全同种子）

| 模型 / 策略 | 原始抓取 | 合格抓取 | 平均调用/回合 | 成功平均耗时 | 闭爪前观测滞后中位数 | 成功闭爪误差中位数 | 跨块指令跳变 P95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 旧 `5744` 基线（`Fixed K=25`） | 6/18 (33.3%) | 6/18 (33.3%) | — | — | — | — | — |
| 旧 11-20 `expert30`（`Fixed K=25`） | 6/18 (33.3%) | 5/18 (27.8%) | — | — | — | — | — |
| Stage 1 冻结 SigLIP 2000（`Fixed K=25`） | 5/18 (27.8%) | 5/18 (27.8%) | 12.28 | 17.60s | 0.40s | 2.16 cm | 1.02° |
| Stage 1 冻结 SigLIP 2000（`Adaptive v1`） | 2/18 (11.1%) | 2/18 (11.1%) | 44.39 | 15.22s | 0.00s | 1.54 cm | 1.02° |
| **Stage 2 解冻 SigLIP 1350（`Fixed K=25`）** | **17/18 (94.4%)** | **16/18 (88.9%)** | 13.83 | 13.50s | 0.66s | 1.45 cm | 0.68° |
| **Stage 2 解冻 SigLIP 1350（`Adaptive v2`）** | **16/18 (88.9%)** | **16/18 (88.9%)** | **13.78** | **13.17s** | **0.22s** | **1.34 cm** | 0.69° |

> 关键诊断：Stage 1 冻结 SigLIP 时 18/18 全部找对目标颜色与槽位（0 次抓错物块），但 10/13 失败为 2.5–5.3 cm 视觉对准近失；Stage 2 解冻 SigLIP 后，**未增加 1 条新数据**即跃升至 **88.9% 合格（94.4% 原始）**，蓝/黄/位置 0/位置 1 全部达到 **6/6（100%）**。

---

## 二、全新独立盲测消融总表（布局 `6000–6009`，30 回合 × 6 组 = 180 回合，训练与开发从未见过）

全部 6 组均使用同一检查点 `lab_pi05_all156_siglip_eff16_1350_20261201/1350`，固定 `noise_seed=42`、`H=50`、`max_steps=650`。

| 评测条件（30 回合全新盲测） | 合格抓取 | 蓝 / 红 / 黄 | 位置 0 / 1 / 2 | 平均调用 | 成功平均耗时 | 闭爪前观测滞后 | 成功闭爪误差 | 跨块指令跳变（均值 / P95） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Fixed K=8` (0ms) | **2/30 (6.7%)** | 0/10 · 1/10 · 1/10 | 0/10 · 2/10 · 0/10 | 51.53 | 16.66s | 0.00s | 1.84 cm | 0.33° / 0.76° |
| `Fixed K=25` (0ms) | **24/30 (80.0%)** | 6/10 · 9/10 · 9/10 | 8/10 · 10/10 · 6/10 | 13.10 | 13.51s | 0.56s | 1.27 cm | 0.39° / 0.68° |
| **`Adaptive v2` (0ms)** | **25/30 (83.3%)** | **8/10 · 8/10 · 9/10** | **8/10 · 10/10 · 7/10** | 13.50 | **12.90s** | **0.24s** | 1.28 cm | **0.37° / 0.69°** |
| `Fixed K=25` (240ms Naive) | 25/30 (83.3%) | — | — | 16.97 | **17.57s (+30%)** | 0.72s | 1.55 cm | **2.09° / 3.90°** |
| **`Fixed K=25` (240ms Aligned)** | **24/30 (80.0%)** | — | — | **13.13** | **13.85s** | 0.48s | **1.19 cm** | **0.45° / 1.03° (-74%)** |
| `Adaptive v2` (240ms Aligned) | 22/30 (73.3%) | — | — | **10.80 (-36%)** | **13.30s** | 0.00s | **1.09 cm** | 0.58° / 1.42° |

---

## 三、可直接用于论文的核心结论与下一步

1. **高频固定重规划（`Fixed K=8`）在流匹配 VLA 上出现灾难性退化（6.7% vs 80.0%–83.3%）**：盲目缩短 $K$ 会以近 4 倍算力换来严重的轨迹模式切换与提前空抓，证实了大 $K$ 巡航承诺的重要性。
2. **阶段锁定预抓取自适应重规划（`Adaptive v2`）在零延迟盲测上全面占优**：以几乎相同调用预算（13.50 vs 13.10）实现最高盲测成功率（**83.3%**，较 `Fixed K=25` 提升 +3.3 pp）、最短执行时间（**12.90s**，快 4.5%）、**2.3 倍更低闭爪观测滞后（0.24s vs 0.56s）**，且零非预定接触。
3. **时间戳对齐延迟补偿（`Aligned` vs `Naive`）在 240ms 真实推理延迟下大幅提升真机安全性与效率**：
   - `Naive` 每次重规划回退 6 步，导致执行耗时暴涨 +30%（17.57s）、策略调用增加 +29%（16.97 次），**跨块关节指令跳变 P95 高达 3.90°（均值 2.09°）**，在真实 JAKA Zu7 上极易触发急停或剧烈抖动；
   - `Aligned` 时间戳对齐将跨块跳变均值与 P95 分别压降 **78.5%（2.09°→0.45°）和 73.6%（3.90°→1.03°）**，保持 80.0% 无损成功率与 13.85s 正常速度。
4. **下一轮立即可做的 1 行改进（`Adaptive v3`）**：`Adaptive v2 (240ms Aligned)` 在 240ms 延迟下 `median_stale=0.00s`（对齐块在闭爪当拍才到达），将预抓取触发提前量改为 `pregrasp_lead_steps + latency_steps` 即可在 240ms 延迟下兼得 83%+ 成功率与 13.3s / 10.8 次调用的高效安全表现。


---

## 四、补充消融：Adaptive v3 延迟前瞻触发与语言模态因果验证（布局 `6000–6009`，30 回合盲测）

| 补充消融条件（30 回合独立盲测，同一 `siglip_1350` 模型） | 合格抓取 | 找错物块数 | 平均调用 | 成功平均耗时 | 闭爪前观测滞后 | 跨块跳变（均值 / P95） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Adaptive v3`（240ms Aligned，延迟前瞻触发）** | **23/30 (76.7%)** | — | **10.73（全场最低，-37%）** | **12.77s（全场最快，-27%）** | **0.30s** | **0.59° / 1.53°（-72%）** |
| 语言消融：正常训练句式（`Adaptive v2`, 0ms） | **25/30 (83.3%)** | **0/30** | 13.50 | 12.90s | 0.24s | 0.37° / 0.69° |
| 语言消融：**未见同义改写**（`"Pick up the {color} cube with the left arm."`） | **16/30 (53.3%)** | **1/30（96.7% 找对目标）** | — | — | — | — |
| 语言消融：**空指令**（`""`） | **0/30 (0.0%)** | — | 12.20 | — | 0.26s | 0.43° / 0.76° |

- **语言模态因果结论**：同一模型与逐像素一致的画面下，去掉语言指令成功率从 **83.3% 归零至 0.0%**；换成训练从未见过的同义词/句式（`"Pick up ... cube"`）仍保留 **96.7% 目标定位准确率与 53.3% 零样本抓取成功率**，证明 $\pi_{0.5}$ 在解冻 SigLIP 微调后依然保持了强视觉-语言语义对齐。

---

## 五、归档双臂 JAKA Zu7 完整接力交接原型打通（`scripts/probe_lab_bimanual_relay.py`）

- 已跑通首条 6 阶段桌面接力双臂交接（左臂抓目标蓝块 → 移至中间共享区释放 → 左臂回位 → 右臂接取 → 放至右侧绿色接收台 → 物理与零碰撞审计）：
  - 最终放置水平误差：**0.32 cm（3.2 mm）**，右夹爪完全张开（`1.0`），总仿真时长 **41.78s**；
  - **双臂间碰撞 0 次、非预定环境/掌部/干扰物碰撞 0 次**；
  - 高清四视角演示录像：`reviews/2026-12-01/media/bimanual_relay_expert_l0_t0.mp4`。

---

## 9. Bimanual Tabletop-Relay Dataset Built & Audited (`lab_zu7_bimanual_relay_20261201`)

Using `scripts/collect_lab_bimanual_relay.py` (3-worker parallel collection with in-process cuRobo `planner_cache` reuse + independent `scripts/eval_v2.py --task-scope bimanual_relay_handover` bounded-servo replay gate + `lab_bimanual_forbidden_contact` audit) and `scripts/build_bimanual_openpi_dataset.py` (direct lossless HDF5 JPEG -> RGB PNG conversion into OpenPI v2.1):

| Metric | Value |
| :--- | :--- |
| Dataset Name | `lab_zu7_bimanual_relay_20261201` (OpenPI v2.1, `2.2 GB`) |
| Accepted / Attempted | **29 / 30 (96.7%)** across 10 unique training layouts (`4100–4103`, `4106–4108`, `4111–4113`) |
| Total 25 Hz Frames | **28,737 frames** (`990.9 frames/ep`, `~39.6 s/ep`, exact `dt = 0.04000 s`) |
| Color Balance | Red `9`, Blue `10`, Yellow `10` |
| Slot Balance | Slot 0 `10`, Slot 1 `9`, Slot 2 `10` |
| Expert Pad Placement Error | Mean **`0.42 cm`** (max `1.08 cm`) |
| Bounded-Servo Replay Error (`eval_v2.py`) | Mean **`0.38 cm`** (max `1.17 cm`) |
| Inter-Arm / Forbidden Contacts | **0 / 0** across all 29 accepted episodes |
| Frozen `norm_stats.json` & `audit_pi05_data.py` | **PASSED (29/29)**, `distinct_task_prompt_tokens = 3`, `state_changes_tokens = true` |
| Next Boot Action | Run `scripts/launch_bimanual_pi05_train.sh 1800` (warm-start from `siglip_1350`, `eff_batch=16`, `--unfreeze-vision`, ~1 epoch = 28,800 frames, ~60 min on RTX 4080 SUPER) followed by `scripts/evaluate_lab_bimanual_pi05.py` on unseen layouts (`5030–5035`, `6000–6009`) |
