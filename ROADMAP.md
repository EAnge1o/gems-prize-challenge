# GEMS Prize Challenge 参赛路线图

> DrivenData #306 · DOE Geologic Enhanced Mapping System (GEMS) Prize
> 截止：**2026-12-03 23:59 UTC**（约 5 周） · 总奖金 $300,000 · 目前 805 队

## 1. 比赛是什么

在美国内华达州西部 **GeoDAWN 区域**（大盆地西北部）预测**隐伏地质断裂带**——
新发现的断裂往往对应未知的商业级地热资源。训练标签来自 USGS 第四纪断层图 +
INGENIOUS 项目，但**测试集是专家新标定的、USGS 数据库里没有的断层**。

- **训练特征** `numeric_features.tif`：多波段 GeoTIFF，EPSG:32611（UTM 11N），100 m 分辨率。
  包含：地表电导率/导电基底埋深、去趋势高程及其坡度、应变率（膨胀、剪切应变、第二不变量）、
  布格重力异常及坡度、磁法数据（化极异常、TMI 及其垂/水平导、磁性源顶界深度）、地震密度。
- **高分辨率 DEM**：`1m_DEM_links.csv` 提供各图幅 1 m DEM 下载链接（官方明示鼓励外用）。
- **标签** `labels.tif`：二值断层栅格（矢量版一并提供）。
- **提交**：单波段 float32 GeoTIFF，与训练数据同 CRS/分辨率/范围，取值 [0,1] 的断层概率。

## 2. 两轮赛制（关键！）

| 轮次 | 评分集 | 奖金 |
|---|---|---|
| 初赛 | 私有专家标签测试集 | Top5 各 $10k |
| 终赛 | **同一份提交**，在专家复核所有提交、把"核实为新发现"的断层并入标签后的扩展标签集上重评 | $100k/$70k/$40k/$25k/$15k |

→ 你的**唯一一次提交**要在两个评分集上都强。终赛标签里会包含"大家普遍预测到、后来被专家核实"的断层，
因此**适度超预测（recall 倾向）在终赛是自我实现的预言**。

## 3. 评测指标解析（本地已实现，见 `gems/scorer.py`）

距离加权 Tversky：`k(d)=max(1-d/300m,0)`，α=0.2（FP 权重），β=0.8（FN 权重）。

**核心化简**（因为 FN_w = N_gt − TP_w）：

```
DTI = TP_w / (0.2·(TP_w + FP_w) + 0.8·N_gt + ε)
```

由此得到的战术结论：

1. **每个真实断层像素 300 m（3 像素）内必须有一个高置信预测**，否则该像素白送 0.8·1 的分母。
   TP_w 按"每个 GT 像素取邻域内 max(p·k)"计——一条 p≈1 的预测带能同时覆盖整条 GT 带。
2. **错报非常便宜**：远离 GT 的预测像素只贡献 `0.2·p` 进分母。全图铺 0.1 的低置信背景
   大约只把满分从 1.0 拉到 ~0.91。终赛标签还会扩展，探索性预测近乎"免费期权"。
3. **预测形态**：沿断层迹线核心 p→1，两侧呈 2–3 像素线性衰减（与核形状匹配），
   再往外叠加构造有利区的低置信勘探层（0.05–0.2）。
4. **概率是连续计分的**（不二值化），后处理直接优化连续 DTI，不能只看 AUC/IoU。

### 3.1 官方确认的评分遮蔽规则（论坛 chrisk-dd，2026-09-21，关键！）

- **已知断层（USGS/INGENIOUS）像素按像素级精确遮蔽**：既不算 GT 也不产生 FP——
  在已知迹线上的预测分数中性，**保留 p≈1 是免费保险**。
- **评分 GT 只含新断层**：已知迹线旁边 1–3 像素的预测若未命中新 GT，**全额计 FP**，无缓冲。
- **新断层 GT 可出现在已知迹线 300 m 内**（对已有迹线的"修正/补充"是比赛明确目标）——
  所以沿已知迹线走廊保持适度置信是合理赌注，但两侧铺宽带要克制。
- 本地 `scorer.py` 已实现 `known_mask` 参数精确复刻此规则；CV 里的"新断层"
  由 `train.py` 的 `holdout_traces()`（整条迹线隐藏）模拟。

## 4. 官方 baseline（已克隆到 `gems-prize-reference-solution/`）

U-Net(resnet18, imagenet 预训练) + 5 次 Monte Carlo 交叉验证，Tversky 损失(α=0.2, β=0.8)，
128×128 patch，仅 5 个 epoch，对 test 部分图像的预测取平均得到全图。**官方明说它只是基准。**

可确认的短板（=我们的得分空间）：
- 只训 5 epoch，明显欠拟合；MC 只有 5 折且每折只预测 50% 区域，覆盖权重不均
- 无 TTA、无多尺度/多架构融合、无模型集成
- min-max 归一化对重尾地物特征不稳健；未做通道筛选
- 后处理只有一句"thresholding 可能有益"——没有对 DTI 做直接优化
- 完全没用 1 m DEM、没用任何外部数据

## 5. 提升路线（按性价比排序）

### 阶段 A：跑通 baseline + 本地 CV 体系（第 1 周）
- [ ] 用户注册 DrivenData、报名比赛，下载 `numeric_features.tif` / `labels.tif` / `1m_DEM_links.csv` 放入 `gems-prize-reference-solution/data/`
- [ ] 跑通参考 notebook，产出第一份合规提交（先锁定"有提交"）
- [x] 本地 DTI 打分器 + 暴力验证（`gems/scorer.py`，已通过测试）
- [ ] 建立与私有测试集分布一致的**本地验证**：按空间分块留出已知断层的一部分作为伪私有集
  （注意：测试断层与训练数据有空间重叠，且是"新断层"——验证 split 要模拟"整条迹线缺席"）

### 阶段 B：把 U-Net 训练做扎实（第 2 周）
- [ ] epoch 拉满 + cosine LR + 早停；MC 折数 5→8，重叠滑动窗推理 + 加权融合（边缘降权）
- [ ] 更强编码器（efficientnet-b3/b4、convnext-tiny；6GB 显存注意 batch 和 AMP）
- [ ] TTA（翻转×4 + 旋转）与 2–3 模型快照集成
- [ ] 类不平衡：先按含断层 patch 采样，或 focal/Tversky 复合损失
- [ ] 归一化改 per-channel 分位数裁剪（1%–99%）；检查 15 个波段各自与标签的相关性，砍掉噪声通道

### 阶段 C：指标感知后处理（第 2–3 周，性价比最高）
- [ ] 写坐标上升/网格搜索：全局阈值 t、距离衰减函数（把预测 p 沿距已知迹线的距离重新标定）、
  高斯平滑 σ，直接最大化本地 DTI
- [ ] 构造"勘探层"：用模型输出 + 构造有利性（应变率、重力/磁梯度线性体）合成低置信度背景带
- [ ] 对提交栅格做 NaN/边界合规检查（同 bounds、float32、[0,1]）

### 阶段 D：外部数据（第 3–4 周，冲奖关键）
- [ ] **1 m DEM**（官方给链接）：算坡向/坡度/地形位置指数，断崖线性提取；上采样特征或做第二分支
- [ ] 公开地质图（Nevada Bureau of Mines & Geology）、Lidar 衍生线性体、历史地震目录（USGS ComCat）
- [ ] 文献线性体数字化：GeoDAWN 已发表断裂解释图作为额外监督/先验
- [ ] 注意规则：外部数据需持有许可并可供主办方核验

### 阶段 E：终局提交策略（截止前 1 周）
- [ ] 在本地 CV 上同时看初赛型指标（对已知标签）与终赛型指标（人为"藏"起一部分迹线模拟新断层）
- [ ] 敏感性分析：勘探层置信度设 0.05/0.1/0.2 各评一次，选初赛指标损失最小、终赛期望最大的
- [ ] 提交前用官方 sample submission 核对格式；每天 1 次提交额度是滚动窗口刷新

## 6. 你现在需要做的（只有你本人能做）

1. 注册/登录 [DrivenData](https://www.drivendata.org/) 并加入
   [GEMS Prize Challenge](https://www.drivendata.org/competitions/306/competition-doe-gems/)
   （参赛需同意 HeroX 官方规则与联邦预登记声明——涉及奖金资格，必须本人操作）。
2. 到 Data 页下载三个文件放进 `gems-prize-reference-solution/data/`：
   `numeric_features.tif`、`labels.tif`、`1m_DEM_links.csv`。
3. 告诉我数据已就位，我立刻跑 baseline 并开始阶段 B/C。

## 7. 本仓库结构与环境

```
├─ gems-prize-reference-solution/   # 官方 baseline
│  └─ .venv                         # torch 2.12+cu126（已验证 GPU 可用，RTX 3060）
└─ gems/
   ├─ scorer.py                     # DTI 指标（快速版+暴力对照版+官方遮蔽语义），已验证
   ├─ test_scorer.py                # 打分器测试（全部通过）
   ├─ postprocess.py                # 指标感知后处理 + 坐标上升调参，已冒烟测试
   ├─ train.py                      # 改进版 U-Net 训练管线（块级留出、迹线隐藏模拟、
   │                                #   AMP、重叠滑窗推理、TTA），CPU 冒烟通过
   ├─ submit.py                     # 提交生成 + 官方格式校验，已端到端测试
   ├─ inspect_data.py               # 数据体检（下载后先跑这个）
   └─ outputs/                      # 模型权重 / CV 预测 / 提交文件
```

环境备忘：
- 参考方案环境：在 `gems-prize-reference-solution/` 下用
  `uv run --extra cu126 python ...` 或 `uv run --extra cu126 jupyter lab`。
  **不要裸跑 `uv run`**——它会把 torch 重新同步回 CPU 版。
- gems 工具环境：`gems/.venv`（CPU torch，跑 scorer/submit/inspect）；
  训练在参考方案环境跑：`cd gems && ../gems-prize-reference-solution/.venv/Scripts/python.exe train.py`
- 预训练权重下载需 `HF_ENDPOINT=https://hf-mirror.com`（huggingface.co 直连被墙）。

### 评分聚合方式（论坛确认）
公开/私有榜都是**把 TP/FP/FN 在全部测试像素上池化后算单个 Tversky 指数**（非分块平均）；
终赛重评覆盖**整个 GeoDAWN 区域**。`scorer.py` 的全图计算方式与官方一致。
