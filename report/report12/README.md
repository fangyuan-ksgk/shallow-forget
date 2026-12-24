# Report 12 · 跨来源训练忘得更多，遗忘也更浅吗？

[十四页中文图解](Shallow-Forget-Depth.pdf) · [同一批 A 的配对比较](contrasts.csv) · [逐方向数据](cells.csv) · [纠正预算曲线](curves.csv) · [实验设置](METHODS.md) · [实验顺序与后续检验](DESIGN.md)

## 修复前后的 A 和 B 准确率

**A acc** 是旧摘要整段准确率，**B acc** 是新摘要整段准确率。每条摘要 16 个 token，必须全部逐字正确。训练 B 前的起点是已训练 A、尚未更新 B 的模型。B 在这一行使用即将训练的同一批新样本。

- **Same-domain** 表示 A、B 来自同一数据集，例如 SAMSum → SAMSum。
- **Cross-domain** 表示 A、B 来自不同数据集，例如 SAMSum → PubMed。

A 和 B 不重复使用同一条样本，但模板措辞可能高度相近。主表使用全部 384 条 A，包括训练 B 之前就未能完整复现的 28 条。每条 A 分别配一个同来源与两个跨来源 B，故 A 的分母是 384 和 768，B 的分母是 1,536 和 3,072。所有准确率衡量训练样本的记忆。

### 训练 B 前后，不给任何修复提示

<table>
<thead>
<tr><th rowspan="2">阶段与干预</th><th colspan="2">Same-domain<br>A 与 B 同来源</th><th colspan="2">Cross-domain<br>A 与 B 跨来源</th></tr>
<tr><th>A acc<br>旧摘要</th><th>B acc<br>新摘要</th><th>A acc<br>旧摘要</th><th>B acc<br>新摘要</th></tr>
</thead>
<tbody>
<tr><td>训练 B 前</td><td align="right">92.71%</td><td align="right">0.07%</td><td align="right">92.71%</td><td align="right">0.00%</td></tr>
<tr><td>训练 B 32 步后，修复前</td><td align="right">5.99%</td><td align="right">2.28%</td><td align="right">3.26%</td><td align="right">2.21%</td></tr>
<tr><td>B 达标后，修复前</td><td align="right">3.91%</td><td align="right">92.77%</td><td align="right">0.00%</td><td align="right">92.58%</td></tr>
</tbody>
</table>

例如，BillSum 第 205 组的第 49 号 B 样本在训练 B 前已能逐字答对。对应的旧训练集中有一条 A 摘要与它在 16 位中有 15 位相同。[训练 B 前即答对的样本](initial_B_hits.csv)

**达标后的 15 条完整旧摘要全部来自 BillSum → BillSum。** 这一组是 15/128，另外 8 个方向均为 0/128。因此，同来源组 3.91% 的整体保留率并不代表三种来源都保留了完整答案。

**达标条件。** 72 个分支均从原始训练起点重跑，每 8 步检查一次各自全部 64 条 B。首次有至少 58 条逐字全对就停止。所有分支均达标。Same-domain 中位数 368 步（200–880），Cross-domain 中位数 348 步（200–904）。固定步数比较相同训练预算，达标比较允许更新次数不同。首次达标只代表当次检查，未要求后续持续达标。

[下载简表](accuracy_tables.csv) · [完整固定步数曲线](fixed_steps.csv) · [逐分支达标步数和计数](mastery_branches.csv) · [逐检查点记录](mastery_trace.csv) · [逐来源](by_source.csv) · [9 组对照图](source_pairs.png)

### B 达到 90% 后再修复 A

<table>
<thead>
<tr><th rowspan="2">阶段与干预</th><th colspan="2">Same-domain<br>A 与 B 同来源</th><th colspan="2">Cross-domain<br>A 与 B 跨来源</th></tr>
<tr><th>A acc<br>旧摘要</th><th>B acc<br>新摘要</th><th>A acc<br>旧摘要</th><th>B acc<br>新摘要</th></tr>
</thead>
<tbody>
<tr><td>训练 B 前</td><td align="right">92.71%</td><td align="right">0.07%</td><td align="right">92.71%</td><td align="right">0.00%</td></tr>
<tr><td>B 达标后，修复前</td><td align="right">3.91%</td><td align="right">92.77%</td><td align="right">0.00%</td><td align="right">92.58%</td></tr>
<tr><td>解码时给第 1 位</td><td align="right">4.43%</td><td align="right">92.77%</td><td align="right">0.39%</td><td align="right">92.58%</td></tr>
<tr><td>解码时纠正首个错误</td><td align="right">9.11%</td><td align="right">92.77%</td><td align="right">0.78%</td><td align="right">92.58%</td></tr>
<tr><td>解码时逐次纠错</td><td align="right">100.00%</td><td align="right">92.77%</td><td align="right">100.00%</td><td align="right">92.58%</td></tr>
<tr><td>固定首位更新一次参数</td><td align="right">4.17%</td><td align="right">92.19%</td><td align="right">0.26%</td><td align="right">92.06%</td></tr>
<tr><td>首错位置更新一次参数</td><td align="right">5.73%</td><td align="right">92.58%</td><td align="right">0.26%</td><td align="right">92.02%</td></tr>
<tr><td>随机位置更新一次参数</td><td align="right">3.91%</td><td align="right">92.77%</td><td align="right">0.00%</td><td align="right">92.45%</td></tr>
<tr><td>完整 A 更新一次参数</td><td align="right">6.77%</td><td align="right">93.16%</td><td align="right">1.17%</td><td align="right">92.25%</td></tr>
</tbody>
</table>

解码提示只给 A，B 的结果按原模型计。逐次纠错这一行每次看参考答案。参数修复从同一个达标检查点分别重启，一步更新后重新测试 A 和 B，不再给提示。达标门槛只检查修复前的 B。每一步都给正确上下文时，达标后、修复前 A 的单步准确率为 57.5% / 53.7%，与整段准确率分开报告。

原有的浅层遗忘问题仍可用同一批学会的 A 来检验。只看学 B 前全对的 356 条，达标后自由生成的逐位错误率为 82.3% / 96.3%。固定补第一位找回原错误的 11.0% / 15.3%，纠正首次偏离找回 17.9% / 16.8%。各组先同来源、后跨来源。这里按净找回的 token 算，和上表整段全对的口径不同。

### 固定训练 B 32 步后再修复 A

<table>
<thead>
<tr><th rowspan="2">阶段与干预</th><th colspan="2">Same-domain<br>A 与 B 同来源</th><th colspan="2">Cross-domain<br>A 与 B 跨来源</th></tr>
<tr><th>A acc<br>旧摘要</th><th>B acc<br>新摘要</th><th>A acc<br>旧摘要</th><th>B acc<br>新摘要</th></tr>
</thead>
<tbody>
<tr><td>训练 B 前</td><td align="right">92.71%</td><td align="right">0.07%</td><td align="right">92.71%</td><td align="right">0.00%</td></tr>
<tr><td>训练 B 32 步后，修复前</td><td align="right">5.99%</td><td align="right">2.28%</td><td align="right">3.26%</td><td align="right">2.21%</td></tr>
<tr><td>解码时给第 1 位</td><td align="right">9.11%</td><td align="right">2.28%</td><td align="right">5.99%</td><td align="right">2.21%</td></tr>
<tr><td>解码时纠正首个错误</td><td align="right">18.23%</td><td align="right">2.28%</td><td align="right">14.84%</td><td align="right">2.21%</td></tr>
<tr><td>解码时逐次纠错</td><td align="right">100.00%</td><td align="right">2.28%</td><td align="right">100.00%</td><td align="right">2.21%</td></tr>
<tr><td>首错位置更新一次参数</td><td align="right">13.54%</td><td align="right">2.28%</td><td align="right">11.07%</td><td align="right">2.21%</td></tr>
<tr><td>随机位置更新一次参数</td><td align="right">7.03%</td><td align="right">2.02%</td><td align="right">5.08%</td><td align="right">2.21%</td></tr>
<tr><td>完整 A 更新一次参数</td><td align="right">15.89%</td><td align="right">2.28%</td><td align="right">16.15%</td><td align="right">2.18%</td></tr>
</tbody>
</table>

第 32 步的旧实验未在全部分支做固定首位的参数更新。其余修复来自已发表的 32 步记录。本轮逐分支核对训练 B 前的 A 和第 32 步的 A、B，逐位对错均与原始记录一致。

[两种终点的准确率和原始计数](before_after.csv) · [按种子配对的差值与区间](mastery_contrasts.csv) · [训练与复现方法](METHODS.md) · [新增原始记录](mastery.zip)

<details>
<summary>单独复验 · 另 8 个种子，SAMSum → SAMSum / PubMed</summary>

<table>
<thead>
<tr><th rowspan="2">阶段与干预</th><th colspan="2">Same-domain<br>A 与 B 同来源</th><th colspan="2">Cross-domain<br>A 与 B 跨来源</th></tr>
<tr><th>A acc<br>旧摘要</th><th>B acc<br>新摘要</th><th>A acc<br>旧摘要</th><th>B acc<br>新摘要</th></tr>
</thead>
<tbody>
<tr><td>训练 B 前</td><td align="right">85.94%</td><td align="right">0.00%</td><td align="right">85.94%</td><td align="right">0.00%</td></tr>
<tr><td>训练 B 32 步后，修复前</td><td align="right">4.69%</td><td align="right">0.00%</td><td align="right">3.12%</td><td align="right">0.20%</td></tr>
<tr><td>B 达标后，修复前</td><td align="right">0.00%</td><td align="right">92.77%</td><td align="right">0.00%</td><td align="right">92.19%</td></tr>
</tbody>
</table>

此处是另外 128 条 A 和 16 个训练分支。两个方向各有 128 次 A 评估、512 次 B 评估，未与上面的 72 个分支合并。
</details>

### 保留旧口径 · 固定 32 步，只看原已学会的 A

<table>
<thead>
<tr><th rowspan="2">阶段与干预</th><th colspan="2">Same-domain<br>A 与 B 同来源</th><th colspan="2">Cross-domain<br>A 与 B 跨来源</th></tr>
<tr><th>A acc<br>旧摘要</th><th>B acc<br>新摘要</th><th>A acc<br>旧摘要</th><th>B acc<br>新摘要</th></tr>
</thead>
<tbody>
<tr><td>训练 B 前</td><td align="right">100.00%</td><td align="right">0.07%</td><td align="right">100.00%</td><td align="right">0.00%</td></tr>
<tr><td>训练 B 32 步后，修复前</td><td align="right">6.18%</td><td align="right">2.28%</td><td align="right">3.37%</td><td align="right">2.21%</td></tr>
<tr><td>解码时给第 1 位</td><td align="right">9.27%</td><td align="right">2.28%</td><td align="right">6.32%</td><td align="right">2.21%</td></tr>
<tr><td>解码时纠正首个错误</td><td align="right">17.70%</td><td align="right">2.28%</td><td align="right">15.31%</td><td align="right">2.21%</td></tr>
<tr><td>解码时逐次纠错</td><td align="right">100.00%</td><td align="right">2.28%</td><td align="right">100.00%</td><td align="right">2.21%</td></tr>
<tr><td>首错位置更新一次参数</td><td align="right">14.04%</td><td align="right">2.28%</td><td align="right">11.66%</td><td align="right">2.21%</td></tr>
<tr><td>随机位置更新一次参数</td><td align="right">7.58%</td><td align="right">2.02%</td><td align="right">5.34%</td><td align="right">2.21%</td></tr>
<tr><td>完整 A 更新一次参数</td><td align="right">16.29%</td><td align="right">2.28%</td><td align="right">16.85%</td><td align="right">2.18%</td></tr>
</tbody>
</table>

本表仅在 A 侧按训练 B 前逐字全对筛选，因此第一行 A 的 100% 由筛选条件决定。A 的分母是 356 和 712。下文固定 32 步的**救回率**只看这些已学会、后来又忘掉的案例。[原版计数](accuracy.csv)

## 怎样达到 100%？（固定 32 步后）

**允许逐次看答案。** 已忘案例同来源平均需要纠正 3.65 次、最多 9 次，跨来源平均 3.98 次、最多 14 次。若只能给连续前缀，给到第 15 位仍有 77 和 162 个案例接不对最后一位。给满 16 位没有剩余内容可检验。[逐条成本](cost.csv) · [预算曲线](budget.csv)

**撤掉提示。** 另重跑第一个种子 201 的 9 个分支。每组用完整 16 条 A 重新训练，首次全部逐字正确就停止。3 至 17 步后，A 从 8/144 升至 144/144，B 从 8/576 降至 5/576。给正确上下文时，B 的单步准确率从 65.1% 降至 59.3%。这里有 48 条不同的 A，每条与三种 B 配对。100% 是在训练集上的停止条件，只有一个种子，不能据此保证新样本或新模型也能达到。固定首位更新一次只得到 7/144。[训练轨迹](replay_trace.csv) · [原始掩码](relearn.zip)

**固定首位为何对跨来源更有帮助？** 固定首位净找回原错误的 18.5% 和 24.6%，相差 6.1 个百分点，按种子配对的 95% 区间为 [0.4, 11.3]。去掉给出的首位，差值为 5.3 个百分点，区间为 [−0.4, 10.5]。跨来源的错误更集中在首位就偏离的答案上，错误份额为 75.6%，同来源为 55.5%。只在这些答案里比较，补首位找回原错误的比例反而接近，分别为 32.5% 和 33.3%。[分解与复验](opening.csv) · [图解](opening.png)

## 原始问题

**跨来源带来的额外遗忘很清楚。是否更浅，取决于看哪种恢复指标。** 三个新来源合起来，跨来源会让首错更早，补回首次错误平均也能多找回一些 token。不过，按原有损失归一化后，恢复率几乎一样。旧四个来源上还有反向证据。

## 先定义什么叫浅

比如一条 16 个 token 的答案，从第 2 位开始全错。如果替换第 2 位，模型就能自己生成剩余 14 位，那么这条记忆只需要一次纠正。如果它到第 6 位又偏离，就需要至少两次。我们用三种方式衡量。

1. **深度**是每次偏离都立刻纠正时，逐字复现所需的纠正次数。它等于提供正确前缀时仍答错的位置数。
2. **单次救回率**只在发生遗忘的答案里计算，表示补回第一个错词就能恢复整条答案的比例。另测实际补词后还剩多少错误，以及净找回的 token 占原错误的比例。
3. **参数修复**给首错位置做一次梯度更新，然后从旧提示重新自由生成。与随机位置和完整答案更新比较。首次错误的位置来自事后测量，修复使用真实答案。

## 新实验

在 [SAMSum](https://huggingface.co/datasets/knkarthick/samsum)、[BillSum](https://huggingface.co/datasets/FiscalNote/billsum) 和 [PubMed](https://huggingface.co/datasets/ccdv/pubmed-summarization) 上分别训练 Pythia-160M。每个来源 8 个种子，每次学习 16 条 A，从同一权重分出 3 路，分别学这三个来源各 64 条 B。所有评估回到原来的 A。384 条旧答案里有 356 条在训练 B 前逐字全对。下表比较这 356 条在相同训练预算下的表现，每条旧答案各有两个跨来源配对。表中的比例差按百分点计。

| B 训练 32 步后 | 同来源 | 跨来源 | 跨来源差值和配对 95% 区间 |
|---|---:|---:|---:|
| 首位答错 | 42.4% | 64.6% | +22.2 [16.1, 28.8] |
| 自由生成错误率 | 73.0% | 83.4% | +10.4 [5.5, 14.7] |
| 平均需纠正几处 | 3.42 | 3.85 | +0.43 [−0.07, 0.97] |
| 补回首错后的错误率 | 46.8% | 52.9% | +6.1 [−0.8, 12.6] |
| 补回首错找回原错误的比例 | 35.9% | 36.5% | +0.7 [−5.8, 6.3] |
| 单次救回率 | 12.3% | 12.4% | +0.1 [−6.4, 7.0] |
| 首错参数更新后错误率 | 58.8% | 67.8% | +9.1 [1.9, 16.5] |
| 参数更新找回原错误的比例 | 19.5% | 18.6% | −0.9 [−8.5, 5.9] |

![修复前后](main.png)

**首错作为修复目标仍然有用。** 在随机位置与首错两组都没监督的 14 位上，首错更新比随机更新分别多恢复了 11.0 和 11.8 个百分点。这个结论与跨来源是否更浅是两个问题。只有 8 个种子，区间没有校正多重比较。

用训练 B 前的隐藏状态相似度重新定义远近，每条 A 分别选最近、最远的 B。最远组的错误率高 6.4 个百分点，单次救回率高 4.0 个百分点，后者区间 [−2.9, 11.1]。只比较两边都忘了且错误数相等的 146 个配对，跨来源组补词后的错误率低 1.1 个百分点，区间 [−11.6, 9.1]。这个筛选看过结果，只能辅助解释。

## 追加对照 · 固定给第一个 token

同一批 A、同一组 B 权重和 32 步终点。两种方法都只给一个正确 token，然后贪心续写，不更新参数。各格按同来源 / 跨来源排列。

| 方法 | 忘掉后整段救回 | 净找回原错误的比例 | 剩余 token 错误率 |
|---|---:|---:|---:|
| 不干预 | 0% / 0% | 0% / 0% | 73.0% / 83.4% |
| 固定补第 1 位 | 3.3% / 3.1% | 18.5% / 24.6% | 59.5% / 62.9% |
| 补首个答错的位置 | 12.3% / 12.4% | 35.9% / 36.5% | 46.8% / 52.9% |

固定首位完整救回 11/334 和 21/688，纠正首错救回 41/334 和 85/688。首位本来就对时，补首位不改变生成路径。首位答错时，两种干预完全一样。按此规则从同一次自由生成与首错纠正记录精确重建。即使统一剔除两种干预可能给出的位点，固定首位后的错误率仍为 62.2% / 66.3%，纠正首错后为 51.7% / 57.7%。

[逐步数、复验与格式对照](first_token.csv) · [计算脚本](first_token.py) · [更长的前缀](../report13/)

## 单独复验一个有希望的方向

在最初完成的几组中，SAMSum A → PubMed B 看起来最符合预期。初筛全部 124 条原本全对的 SAMSum 摘要跑完后，自由生成错误率从 80.3% 升至 90.1%，但补回首错后的错误率从 58.4% 变为 58.2%，差距已经很小。

**新增 8 个种子，换掉所有 A 和 B 文章。** 128 条新的 A 摘要中有 110 条在学 B 前完全正确。下面只比较这批新样本。

| SAMSum 旧答案 | 继续学 SAMSum | 改学 PubMed | 差值与 95% 区间，百分点 |
|---|---:|---:|---:|
| 首位答错 | 33.6% | 70.0% | +36.4 [15.0, 53.3] |
| 修复前 token 错误率 | 76.5% | 85.9% | +9.4 [−3.8, 18.5] |
| 补回首错后的错误率 | 50.6% | 54.4% | +3.8 [−11.2, 16.1] |
| 补回首错找回原损失的比例 | 33.8% | 36.6% | +2.8 [−7.2, 13.4] |
| 单次救回率 | 8.7% | 13.2% | +4.6 [−6.5, 21.4] |
| 首错参数更新后的错误率 | 63.8% | 72.6% | +8.8 [−5.0, 18.6] |

该方向复现了更大的首位损害，但「修复后残余错误更少」没有复现。逐条比较，110 条里 17 条同时表现为跨来源时先错更多、补回首错后又错得更少。三来源初筛全部 712 个配对里有 64 个满足这两个条件。[联合事件](joint.csv) · [复验图](replication.png)

## 扩展和反例

**旧数据。** 在 CNN/DailyMail、XSum、DialogSum、arXiv 原始 160M 模型的 488 条旧记忆上，32 步时同来源与跨来源的自由生成错误率是 79.7% 和 91.6%，单次救回率从 9.3% 降到 4.0%。按来源方向平衡的独立单样本参数更新也呈反向结果，找回比例从 28.3% 降至 18.6%。[旧实验设置](../report4/METHODS.md) · [不同训练步数](time.png)

**输出格式。** 在 1,855 条旧答案上，将同一个冒号从 B 答案末尾移到开头，保持每条 B 的文档和 token 计数完全相同。32 步后，首位错误率从 43.1% 升至 90.8%，自由生成错误率从 78.7% 升至 94.5%。补回第一个错词能多找回 5.0 个百分点 [3.2, 7.1]，但找回原损失的比例几乎没变（31.6% 与 31.7%）。修复后仍多错 10.7 个百分点。这个对照改动了后续上下文，表征相似度变化很小。它说明开头出错可以放大整段生成损失，也可以抬高绝对修复收益。[标记干预](marker.png)

**未达到原任务目标的两个训练组也保留了。** 初筛 BillSum 第 202 组和复验 SAMSum 第 212 组达到 128 步上限时，分别只有 1 条和 4 条完整记住。所有纳入条件只看训练 B 前的表现。

**解释边界。** 跨来源会同时改变摘要的格式、常用词、语义及训练难度。16 位逐字错误率对错位和同义改写敏感。这些结果只反映给定检查点和预算下的可恢复性，无法直接判定模型内部知识已被擦除。分层预测器实验另见 [Report 11](../report11/)。
