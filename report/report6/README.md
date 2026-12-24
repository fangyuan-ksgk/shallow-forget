# Shallow Forget 06 · 全部 22 项结果与 KL 峰值位置

[完整 PDF](Shallow-Forget-22-Ideas.pdf) · [Excel 工作簿](Shallow-Forget-22-Ideas.xlsx) · [主表 CSV](results.csv) · [各项分母及未舍入数值](coverage.csv) · [逐项定义与实例](../report3/README.md)

## CNN/DailyMail 类别增量主表

Pythia-160M 先学体育和政治，再学健康和犯罪，另一顺序反过来。三个种子共六轮，每轮 64 条旧摘要 A，另有 64 条新摘要 B。A 训练 160 步，B 训练 80 步。记录 384 条摘要观测、6,144 个词元，跨轮文章可能重复。每条输入 64 个文章词元和摘要提示，在相同正确前缀下比较学 B 前后的全词表 KL，16 位中 KL 最大的一位为 Key。

| Idea and metric | 1. Predictability (Top-1) | 2. Key-token mean | 3. Non-key-token mean |
| --- | ---: | ---: | ---: |
| MUST — Idea 1, B surprise | 9.11% | 11.694 | 9.726 |
| MUST — Idea 2, Prefix similarity | 12.50% | 0.86162 | 0.83075 |
| MUST — Idea 3A, One-step perplexity rise · one-step forecast | 16.67% | -22351 | -2705.7 |
| MUST — Idea 3B, Prompt sensitivity · A-only | 26.56% | 0.59831 | 0.23182 |
| MUST — Idea 4, Local dependency | N/A | 0.68971 | 0.64877 |
| MUST — Idea 5A, First failure timing | N/A | -16.982 | -19.468 |
| MUST — Idea 5B, Altered-cue NLL · A-only | 12.76% | 6.8749 | 3.8697 |
| MUST — Idea 6, Falling perplexity · A-only | 16.01% | 1.7451 | 1.4631 |
| MUST — Idea 7, Local perturbation · A-only | 10.80% | 8.131e+16 | 4.338e+19 |
| MUST — Idea 8, Post-B local perturbation | N/A | 2.5577e+19 | 3.7238e+20 |
| MUST — Idea 9, Skip perturbation · A-only | 7.95% | 0.08 | 0.090143 |
| MUST — Idea 10, Local minus skip · A-only | 10.80% | 8.131e+16 | 4.338e+19 |
| MUST — Idea 11, One-step entropy rise · one-step forecast | 11.72% | 0.094662 | 0.063624 |
| MUST — Idea 12, Representation crowding · A-only | High 12.50% / low 3.39% | 0.87097 | 0.84824 |
| MUST — Idea 13, Weight perturbation KL · A-only | 20.57% | 0.013698 | 0.0048546 |
| MUST — Idea 14, Geometric branching | 10.16% | 2.0424 | 1.8283 |
| MUST — Idea 15, Feed-forward overlap | 14.84% | 0.32893 | 0.274 |
| MUST — Idea 16, In-context KL | 20.83% | 2.2151 | 0.89476 |
| MUST — Idea 17, Single-head dependence · A-only | 15.89% | 2.4008 | 1.148 |
| MUST — Idea 18, Key versus query dependence | N/A | 0.095506 | 0.074019 |
| MUST — Idea 19, Alternative tokenization · A-only | 5.21% | 9.9076 | 11.618 |
| MUST — Idea 20, Independent repair gain | N/A | 0.055035 | 0.013808 |

每项只用合格词元计算均值。分母按该项真实 Key 可评分的摘要计算，非 Key 均值保留所有可评分的非 Key。第 9 项取最低分，第 12 项列出两个方向，其余可预测项取最高分。平局取最早的位置。A-only 在学 B 前可算，3A、11 已看过 B 的第一步。第 4、5A、8、18、20 项只做诊断或修复，预测栏为 N/A。[各轮计数及排除原因](../report3/CHECKS.md) · [指标与时序](../report3/METHODS.md)

第 20 项从同一权重分别做 6,144 次单词元更新，衡量其余 15 位的准确率增益。最大 KL 位置与最佳修复位置的重合率为 15.60%，平局均分。59/384 条没有任何位置取得正收益。[联合修复对照](../report3/repair.csv)

## 第 1 位对结果有多大影响？

第 2 项有 333/384 次选了第 1 位。它命中的 48 条里有 42 条峰值就在第 1 位。第 3B 项命中的 102 条里有 80 条在其他位置。第 3B 项只看 A，无法预测换一批 B 后峰值会如何移动。

![全部可预测项按峰值位置的命中率对照](position.png)

### 峰值在第 2 至 16 位的 330 条观测

保留原来 16 个候选位置和各项原有的资格限制，只在评分后按真实峰值分组。这是事后诊断。选中第 1 位仍记作未命中。每行分母见 [coverage.csv](coverage.csv)，其中 matched_position_reference 为各轮内保留候选分布和峰位分布、随机重配后的预期命中率。

| Idea and metric | 1. Predictability (Top-1) | 2. Key-token mean | 3. Non-key-token mean |
| --- | ---: | ---: | ---: |
| MUST — Idea 1, B surprise | 9.39% | 11.835 | 9.8378 |
| MUST — Idea 2, Prefix similarity | 1.82% | 0.8498 | 0.83324 |
| MUST — Idea 3A, One-step perplexity rise · one-step forecast | 13.94% | -26009 | -3126.9 |
| MUST — Idea 3B, Prompt sensitivity · A-only | 24.24% | 0.63961 | 0.261 |
| MUST — Idea 4, Local dependency | N/A | 0.67838 | 0.62117 |
| MUST — Idea 5A, First failure timing | N/A | -17.962 | -19.245 |
| MUST — Idea 5B, Altered-cue NLL · A-only | 9.70% | 6.2502 | 3.9549 |
| MUST — Idea 6, Falling perplexity · A-only | 10.32% | 1.746 | 1.4737 |
| MUST — Idea 7, Local perturbation · A-only | 10.80% | 8.131e+16 | 2.3484e+18 |
| MUST — Idea 8, Post-B local perturbation | N/A | 2.5577e+19 | 1.4979e+18 |
| MUST — Idea 9, Skip perturbation · A-only | 7.95% | 0.08 | 0.086814 |
| MUST — Idea 10, Local minus skip · A-only | 10.80% | 8.131e+16 | 2.3484e+18 |
| MUST — Idea 11, One-step entropy rise · one-step forecast | 9.09% | 0.055026 | 0.059538 |
| MUST — Idea 12, Representation crowding · A-only | High 1.21% / low 3.94% | 0.85952 | 0.84983 |
| MUST — Idea 13, Weight perturbation KL · A-only | 18.79% | 0.014329 | 0.0052256 |
| MUST — Idea 14, Geometric branching | 6.06% | 1.9408 | 1.8424 |
| MUST — Idea 15, Feed-forward overlap | 2.42% | 0.29637 | 0.2781 |
| MUST — Idea 16, In-context KL | 15.76% | 1.9327 | 0.9497 |
| MUST — Idea 17, Single-head dependence · A-only | 16.36% | 2.4924 | 1.2054 |
| MUST — Idea 18, Key versus query dependence | N/A | 0.11258 | 0.072074 |
| MUST — Idea 19, Alternative tokenization · A-only | 6.11% | 10.21 | 11.481 |
| MUST — Idea 20, Independent repair gain | N/A | 0.028485 | 0.013508 |

## 四来源顺序摘要复测

以下是另一个实验。Pythia-160M 只学摘要，同来源 B1 更新 32 步，四个来源各 512 条 A。原始复测只覆盖第 1、2、3A、3B、11、12、16、20 项。其余 14 项在该设置下仍待测，原实验数值未移入。Excel 按模型及数据集拆分，每张表均保留完整行序。[实验设置](../report4/METHODS.md) · [复测原表](../report4/ordered.csv) · [峰值位置图](../report5/)

| Idea and metric | 1. Predictability (Top-1) | 2. Key-token mean | 3. Non-key-token mean |
| --- | ---: | ---: | ---: |
| MUST — Idea 1, B surprise | 8.20% | 10.58264606 | 8.835781619 |
| MUST — Idea 2, Prefix similarity | 7.96% | 0.8688194901 | 0.8647303935 |
| MUST — Idea 3A, One-step perplexity rise · one-step forecast | 15.72% | 291059.4782 | -5307462.102 |
| MUST — Idea 3B, Prompt sensitivity · A-only | 19.82% | 0.4422447979 | 0.1546858398 |
| MUST — Idea 4, Local dependency | N/A | Pending | Pending |
| MUST — Idea 5A, First failure timing | N/A | Pending | Pending |
| MUST — Idea 5B, Altered-cue NLL · A-only | Pending | Pending | Pending |
| MUST — Idea 6, Falling perplexity · A-only | Pending | Pending | Pending |
| MUST — Idea 7, Local perturbation · A-only | Pending | Pending | Pending |
| MUST — Idea 8, Post-B local perturbation | N/A | Pending | Pending |
| MUST — Idea 9, Skip perturbation · A-only | Pending | Pending | Pending |
| MUST — Idea 10, Local minus skip · A-only | Pending | Pending | Pending |
| MUST — Idea 11, One-step entropy rise · one-step forecast | 14.36% | 0.2066829308 | 0.137714207 |
| MUST — Idea 12, Representation crowding · A-only | High 7.81% / low 6.93% | 0.866003124 | 0.8646404874 |
| MUST — Idea 13, Weight perturbation KL · A-only | Pending | Pending | Pending |
| MUST — Idea 14, Geometric branching | Pending | Pending | Pending |
| MUST — Idea 15, Feed-forward overlap | Pending | Pending | Pending |
| MUST — Idea 16, In-context KL | 18.31% | 2.291599434 | 1.028330894 |
| MUST — Idea 17, Single-head dependence · A-only | Pending | Pending | Pending |
| MUST — Idea 18, Key versus query dependence | N/A | Pending | Pending |
| MUST — Idea 19, Alternative tokenization · A-only | Pending | Pending | Pending |
| MUST — Idea 20, Independent repair gain | N/A | 0.03704427083 | 0.007703993056 |

## 复现与检查

本次重新汇总已有的逐词元记录，没有新增模型训练。安装 requirements.txt 所列依赖和 DejaVu Sans、Droid Sans Fallback 字体，在 report/report6 下运行以下命令。

```bash
python -m pip install -r requirements.txt
python publish.py
```

[tables.py](tables.py) 从 [逐词元测量](../report3/data/tokens.csv.gz) 重算 KL 峰值、两组均值和命中率，核验所有六轮的样本与位置，对照 [未舍入统计](../report3/data/summary.csv) 和 [原始主表](../report3/results.csv)。[publish.py](publish.py) 生成 PDF 和工作簿，重新读取并核对 17 张表的所有行。复测数值按编号关联 Report 4，附录保留 Report 5 的位置图。
