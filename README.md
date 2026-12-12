# GEMS Prize Challenge — 断层预测实验

这是我在 DrivenData **GEMS Prize Challenge** 里的一次实验记录。比赛任务是在美国内华达 GeoDAWN 区域，根据多波段地球物理特征预测隐伏断层。评测不是普通的 IoU，而是距离加权的 Tversky/DTI：漏掉一条断层，通常比多报一条更贵。

这个仓库分享代码、指标实现和实验思路，不包含比赛数据、训练权重和完整提交栅格。

![final overview](assets/final_overview.png)

## 做了什么

整体思路是把断层预测当作稀疏线状目标分割，并围绕比赛指标做后处理：

- **100 m 主模型**：`segmentation-models-pytorch` 的 U-Net，默认 `efficientnet-b3` 编码器；Tversky loss（`alpha=0.2, beta=0.8`）偏向召回。
- **20 m DEM 分支**：从官方 1 m/10 m DEM 派生坡度、TPI、坡向、山体阴影等通道，再用 `resnet34` U-Net 在 20 m 网格上训练，最后池化回 100 m。
- **更接近真实测试的验证**：空间分块留出，加上整条断层迹线隐藏，模拟私有测试集里的“新断层”。
- **指标感知后处理**：高斯平滑、阈值/重标定、围绕高置信核心的勘探带，参数直接用本地 DTI 做坐标上升。
- **双模型集成**：`run5` corridor 模型覆盖已知断层走廊及附近修正，`run3` generalization 模型负责远离走廊的新断层，再叠加沿走向的短延伸段。

## 仓库结构

```text
gems/
├─ scorer.py              # DTI 指标 + 官方 known_mask 语义
├─ test_scorer.py         # 指标测试
├─ train.py               # 100 m U-Net 训练、滑窗推理、TTA
├─ train20m.py            # 20 m DEM 分支训练
├─ dem_channels.py        # DEM 派生通道
├─ dem20m_stream.py       # 分块生成 20 m DEM 通道
├─ dem_select.py          # DEM 通道筛选
├─ dem10m_20m.py          # DEM 分辨率实验
├─ postprocess.py         # 指标感知后处理
├─ compose_submission.py  # corridor + generalization + along-strike 集成
├─ submit.py              # 提交格式检查
├─ band_auc.py            # 单波段/梯度 AUC 分析
├─ inspect_data.py        # 数据体检
├─ pdfgrep.py             # 规则/论坛文本检索
└─ test_scorer.py
```

## 本地指标

`scorer.py` 实现了比赛的距离加权 Tversky 指标，并保留了官方“已知断层像素遮蔽”的语义：已知断层上预测不计 FP，也不算 TP；真正计分的是新断层。

```bash
python gems/test_scorer.py
python gems/inspect_data.py
```

## 复现

比赛数据不随仓库分发。先把官方 baseline 克隆到同级目录，再从 DrivenData 下载数据：

```bash
git clone https://github.com/drivendataorg/gems-prize-reference-solution.git
# 把 numeric_features.tif / labels.tif / 1m_DEM_links.csv 放进
# gems-prize-reference-solution/data/
```

依赖大致包括 `numpy`、`scipy`、`rasterio`、`torch`、`segmentation-models-pytorch`。GPU 环境按自己的 CUDA 版本安装 PyTorch。

训练与集成：

```bash
python gems/train.py --data-dir ../gems-prize-reference-solution/data --epochs 60 --encoder efficientnet-b3
python gems/train20m.py --epochs 30 --encoder resnet34
python gems/compose_submission.py --out gems/outputs/final_submission.tif
```

更完整的比赛笔记、指标推导和实验路线见 `ROADMAP.md`。

## 说明

这不是一份获奖方案，也没有把本地 CV 分数包装成榜单名次。它更像一份可复现的实验骨架：指标实现、验证设计、DEM 特征和指标感知后处理，是我认为最值得分享的部分。

如果你也在做地质填图、断层预测或稀疏线状目标分割，欢迎开 issue 交流。比赛数据请从官方渠道获取，不要在本仓库分发。

## License

代码以 [Apache License 2.0](LICENSE) 发布。比赛数据不包含在本仓库，仍遵循 DrivenData / 主办方条款。
