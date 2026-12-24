# Shallow Forget 08 · 用贪心生成的首错定位遗忘

[十页中文 PDF](Shallow-Forget-First-Lost.pdf) · [Excel 全表](Shallow-Forget-First-Lost.xlsx) · [22 行主表](results.csv) · [逐项分母](coverage.csv) · [首词分析](confidence.png) · [DialogSum](branching.png) · [方法、代码与检查](METHODS.md)

**Lost key token** 指旧摘要原本 16 位全部答对，学习 B 后第一次贪心生成偏离参考答案的位置。它是本次生成中第一个丢失的正确词元。最大 KL 的位置另称 **KL 峰值**，哪一位最值得修由独立干预测量。例子见 n41r0 样本 11，前两位仍对，第 3 位首错，第 5 位 KL 最大。[逐条标签](keys.csv) 中 0 表示没有错误。

## CNN/DailyMail 类别增量 · 22 项首错主表

Pythia-160M，三个种子、两种主题顺序，旧任务 A 训练 160 步，新任务 B 训练 80 步。每轮分别有 64 条 A 和 64 条 B。384 条 A 观测中，128 条在 A 后完全正确，其中 125 条在学 B 后答错。六轮有一轮没有合格样本。跨轮文章可能重复。[每轮覆盖](runs.csv)

| Idea and metric | 1. Predictability (Top-1) | 2. Key-token mean | 3. Non-key-token mean |
| --- | ---: | ---: | ---: |
| MUST — Idea 1, B surprise | 8.80% | 11.331 | 9.5704 |
| MUST — Idea 2, Prefix similarity | 44.80% | 0.8863 | 0.79524 |
| MUST — Idea 3A, One-step perplexity rise · one-step forecast | 24.80% | 0.90099 | 0.18307 |
| MUST — Idea 3B, Prompt sensitivity · A-only | 29.60% | 0.15191 | 0.022691 |
| MUST — Idea 4, Local dependency | N/A | 0.93085 | 0.93309 |
| MUST — Idea 5A, First failure timing | N/A | -21.928 | -25.436 |
| MUST — Idea 5B, Altered-cue NLL · A-only | 22.40% | 8.0821 | 3.3608 |
| MUST — Idea 6, Falling perplexity · A-only | 29.27% | 1.7967 | 1.472 |
| MUST — Idea 7, Local perturbation · A-only | 14.29% | 1.8841e+13 | 1.4786e+16 |
| MUST — Idea 8, Post-B local perturbation | N/A | 6.1293e+13 | 1.1056e+21 |
| MUST — Idea 9, Skip perturbation · A-only | 13.56% | 0.075527 | 0.13413 |
| MUST — Idea 10, Local minus skip · A-only | 14.29% | 1.8841e+13 | 1.4786e+16 |
| MUST — Idea 11, One-step entropy rise · one-step forecast | 22.40% | 0.19487 | 0.052471 |
| MUST — Idea 12, Representation crowding · A-only | High 44.80% / low 0.00% | 0.8881 | 0.81161 |
| MUST — Idea 13, Weight perturbation KL · A-only | 24.00% | 0.0029091 | 0.00095322 |
| MUST — Idea 14, Geometric branching | 24.00% | 2.3209 | 1.7348 |
| MUST — Idea 15, Feed-forward overlap | 50.40% | 0.41792 | 0.2459 |
| MUST — Idea 16, In-context KL | 36.00% | 3.0518 | 0.59702 |
| MUST — Idea 17, Single-head dependence · A-only | 18.40% | 1.4533 | 0.6192 |
| MUST — Idea 18, Key versus query dependence | N/A | 0 | 0.093714 |
| MUST — Idea 19, Alternative tokenization · A-only | 0.82% | 10.011 | 12.609 |
| MUST — Idea 20, Independent repair gain | N/A | 0.2192 | 0.019449 |

平均值沿用各指标原单位。Top-1 以该项能给真实首错位置打分的摘要为分母。非 Key 指其他位置，可能也出错。第 9 项选最低分，第 12 项列两个方向，平局取最早。第 3A 和 11 项已看过 B 的一步更新。N/A 表示该问题不做预测。第 5A 项是跨更新的首次失败时间。第 20 项是单位置独立修复后其余 15 位的准确率增益。

[所有 B 后首错 379 条](all_errors.csv) · [正确前缀缩短 229 条](shorter.csv) · [首错在第 2 至 16 位的 59 条](later.csv) · [同样本 KL 峰值对照](matched_peak.csv) · [旧定义全样本](../report6/results.csv)

## 定位与修复

第 15 项预测首错命中 63/125，低于固定猜第 1 位的 66/125。它在 59 条较晚首错中命中 0 条。第 3B 项在这 59 条中命中 14 条，旧模型熵命中 15 条。下图统一分母，不合格的真实位置按未命中计。

![定位对照](locations.png)

在 125 条中，KL 峰值早于首错 3 条、重合 47 条、晚于首错 75 条。修首错比修峰值在双方都未监督的 14 位上多恢复 11.54 个百分点，但整条逐字恢复分别是 10 条和 11 条。四来源顺序摘要实验分别是 +9.61 个百分点、39 条与 45 条。[修复数据](repair.csv) · [图](repair.png) · [单独的四来源复核表，9 项可算，13 项待测](transfer.csv)

## 哪些摘要更容易开头就错？

在同一来源和同一轮内，把首位出错与更晚出错的摘要两两比较。学 B 前，正确首词概率越低，风险越高。首词负对数概率在 29 个训练前特征中排名第一，AUC 为 0.682。换一批同来源 B 后为 0.651。它和候选分差、预测熵的差距不足以选出稳定赢家。这个任务只在已发生遗忘的摘要中区分首错位置，不能直接预测一条摘要会不会遗忘。

![置信度与首位错误](confidence.png)

[特征比较](screen.csv) · [留出完整种子](folds.csv) · [同来源 B2 与旧新闻实验](replication.csv) · [分组计数](confidence_groups.csv)

## DialogSum · 第 5 位能提前预测吗？

把一条 A 摘要与其他 63 条 A 或 64 条 B 的摘要逐词比较。每个位置先数出此前完全相同的摘要数 M，再数出连当前位置也相同的摘要数 S。分叉分数为 log((M+1)/(S+1))。例如第 102 组样本 11，在第 5 位，A 内有 20 条匹配前四位，继续匹配第五位的仅 3 条。B1 是 29 条中仅 1 条，B2 是 30 条中 4 条。

![前缀分叉与峰值概率](branching.png)

平均分叉分数在 A、B1、B2 都以第 5 位最高。联合模型没有位置编号或标签标志输入。用其他七组的 B1 训练，留出组的第 5 位平均预测概率为 12.43%，实际峰值占 11.33%。B2 分别为 12.33% 与 11.72%。固定 A 后只有 76 条在两批 B 下的第 5 位峰值标签不同，联合模型排对 38 条。这仍不足以说明能预测具体哪一批 B 触发了变化。

![加入新任务后的留出比较](joint.png)

以首错为目标另训一套模型。首错在第 5 位的有 14/54 和 12/53 条。使用 A 与使用 A+B 的 16 选 1 首错命中数分别为 27 对 26、24 对 25。样本有限，未见稳定收益。[预测曲线](curves.csv) · [指标](match_metrics.csv) · [切换 B](which_b.csv) · [配对区间](joint_effect.csv)
