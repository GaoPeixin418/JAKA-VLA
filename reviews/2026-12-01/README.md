# JAKA Zu7 π0.5 未见布局可视化成果（2026-12-01）

模型：`lab_pi05_all156_siglip_eff16_1350_20261201/1350`（解冻 SigLIP + 有效 batch 16 + 全量 156 条统一数据）
策略：`Adaptive v2`（阶段锁定预抓取自适应重规划）

- **未见开发布局（5030–5035，18 回合四视角高清录像）**：合格抓取 **16/18（88.9%）**，蓝/黄/位置0/位置1 均为 6/6（100%）。
- **全新盲测布局（6000–6009，30 回合头部视角，此处精选前 3 个布局 9 段）**：30 回合总合格抓取 **25/30（83.3%）**。

下载本目录后直接双击 `index.html` 即可在浏览器里一页观看全部视频。

## 未见布局 5030–5035（四视角高清录像：全局 + 俯视 + 头部 + 左腕）

| 布局 | 槽位 | 颜色 | 结果 | 视频 |
|---:|---:|---|---|---|
| 5030 | 位置 0 | yellow | ✅ 成功 | [观看录像](media/dev_adaptive_v2/layout_5030_target_0_yellow_seed_75090.mp4) |
| 5030 | 位置 1 | red | ✅ 成功 | [观看录像](media/dev_adaptive_v2/layout_5030_target_1_red_seed_75091.mp4) |
| 5030 | 位置 2 | blue | ✅ 成功 | [观看录像](media/dev_adaptive_v2/layout_5030_target_2_blue_seed_75092.mp4) |
| 5031 | 位置 0 | red | ✅ 成功 | [观看录像](media/dev_adaptive_v2/layout_5031_target_0_red_seed_75093.mp4) |
| 5031 | 位置 1 | yellow | ✅ 成功 | [观看录像](media/dev_adaptive_v2/layout_5031_target_1_yellow_seed_75094.mp4) |
| 5031 | 位置 2 | blue | ✅ 成功 | [观看录像](media/dev_adaptive_v2/layout_5031_target_2_blue_seed_75095.mp4) |
| 5032 | 位置 0 | yellow | ✅ 成功 | [观看录像](media/dev_adaptive_v2/layout_5032_target_0_yellow_seed_75096.mp4) |
| 5032 | 位置 1 | blue | ✅ 成功 | [观看录像](media/dev_adaptive_v2/layout_5032_target_1_blue_seed_75097.mp4) |
| 5032 | 位置 2 | red | ❌ 空抓 | [观看录像](media/dev_adaptive_v2/layout_5032_target_2_red_seed_75098.mp4) |
| 5033 | 位置 0 | blue | ✅ 成功 | [观看录像](media/dev_adaptive_v2/layout_5033_target_0_blue_seed_75099.mp4) |
| 5033 | 位置 1 | yellow | ✅ 成功 | [观看录像](media/dev_adaptive_v2/layout_5033_target_1_yellow_seed_75100.mp4) |
| 5033 | 位置 2 | red | ❌ 空抓 | [观看录像](media/dev_adaptive_v2/layout_5033_target_2_red_seed_75101.mp4) |
| 5034 | 位置 0 | red | ✅ 成功 | [观看录像](media/dev_adaptive_v2/layout_5034_target_0_red_seed_75102.mp4) |
| 5034 | 位置 1 | yellow | ✅ 成功 | [观看录像](media/dev_adaptive_v2/layout_5034_target_1_yellow_seed_75103.mp4) |
| 5034 | 位置 2 | blue | ✅ 成功 | [观看录像](media/dev_adaptive_v2/layout_5034_target_2_blue_seed_75104.mp4) |
| 5035 | 位置 0 | yellow | ✅ 成功 | [观看录像](media/dev_adaptive_v2/layout_5035_target_0_yellow_seed_75105.mp4) |
| 5035 | 位置 1 | blue | ✅ 成功 | [观看录像](media/dev_adaptive_v2/layout_5035_target_1_blue_seed_75106.mp4) |
| 5035 | 位置 2 | red | ✅ 成功 | [观看录像](media/dev_adaptive_v2/layout_5035_target_2_red_seed_75107.mp4) |

## 全新盲测布局 6000–6002（头部相机视角，精选 9 段）

| 布局 | 槽位 | 颜色 | 结果 | 视频 |
|---:|---:|---|---|---|
| 6000 | 位置 0 | blue | ❌ 空抓 | [观看录像](media/blind_adaptive_v2/layout_6000_target_0_blue_seed_78000.mp4) |
| 6000 | 位置 1 | red | ✅ 成功 | [观看录像](media/blind_adaptive_v2/layout_6000_target_1_red_seed_78001.mp4) |
| 6000 | 位置 2 | yellow | ✅ 成功 | [观看录像](media/blind_adaptive_v2/layout_6000_target_2_yellow_seed_78002.mp4) |
| 6001 | 位置 0 | red | ❌ 空抓 | [观看录像](media/blind_adaptive_v2/layout_6001_target_0_red_seed_78003.mp4) |
| 6001 | 位置 1 | yellow | ✅ 成功 | [观看录像](media/blind_adaptive_v2/layout_6001_target_1_yellow_seed_78004.mp4) |
| 6001 | 位置 2 | blue | ✅ 成功 | [观看录像](media/blind_adaptive_v2/layout_6001_target_2_blue_seed_78005.mp4) |
| 6002 | 位置 0 | blue | ✅ 成功 | [观看录像](media/blind_adaptive_v2/layout_6002_target_0_blue_seed_78006.mp4) |
| 6002 | 位置 1 | yellow | ✅ 成功 | [观看录像](media/blind_adaptive_v2/layout_6002_target_1_yellow_seed_78007.mp4) |
| 6002 | 位置 2 | red | ✅ 成功 | [观看录像](media/blind_adaptive_v2/layout_6002_target_2_red_seed_78008.mp4) |
