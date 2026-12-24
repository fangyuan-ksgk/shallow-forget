"""Render the accuracy tables from pooled counts for the README and PDF."""

from pathlib import Path
import pandas as pd
import numpy as np

D = Path(__file__).resolve().parent
groups = ["own", "cross"]
titles = ["Same-domain", "Cross-domain"]
cols = ["A", "B"]
rows = [
    ("pre", "none", "训练 B 前"),
    ("step32", "none", "训练 B 32 步后，修复前"),
    ("mastery", "none", "B 达标后，修复前"),
]
methods = [
    ("slot1", "解码时给第 1 位"),
    ("error", "解码时纠正首个错误"),
    ("every", "解码时逐次纠错"),
    ("first", "固定首位更新一次参数"),
    ("key", "首错位置更新一次参数"),
    ("random", "随机位置更新一次参数"),
    ("dense", "完整 A 更新一次参数"),
]


class Data:
    def __init__(self):
        self.values = pd.read_csv(D / "before_after.csv").set_index(
            ["study", "cohort", "endpoint", "method", "arm"]
        )
        self.grid = pd.read_csv(D / "mastery_branches.csv").query("study=='grid'")
        self.effect = pd.read_csv(D / "mastery_contrasts.csv").set_index(["study", "endpoint", "metric"])
        self.path = pd.read_csv(D / "fixed_steps.csv").query("study=='grid'")
        self.steps = [self.grid.loc[self.grid.arm == a, "steps"] for a in groups]
        self.max_shared = int(self.path.groupby("arm").step.max().min())
        self.axis = [i for i in [0, 8, 16, 32, 64, 96, 128, 160, 192, 224, 256] if i <= self.max_shared]

    def metrics(self, endpoint, method="none", group="all", study="grid", prefix="acc_"):
        return [
            self.values.loc[(study, group, endpoint, method, a), prefix + k]
            for a in groups
            for k in cols
        ]

    def formatted(self, *args):
        return [f"{x:.2%}" for x in self.metrics(*args)]

    def table(self, entries, group="all", study="grid"):
        return [[name] + self.formatted(e, m, group, study) for e, m, name in entries]

    def stop_text(self):
        return "，".join(
            f"{title} 中位数 {x.median():.0f} 步（{x.min()}–{x.max()}）"
            for title, x in zip(titles, self.steps)
        )

    def cost(self):
        return [[arm, len(x), x.min(), x.median(), x.max()] for arm, x in zip(titles, self.steps)]

    def render(self, entries, group="all", study="grid"):
        lines = [
            "<table>",
            "<thead>",
            '<tr><th rowspan="2">阶段与干预</th><th colspan="2">Same-domain<br>A 与 B 同来源</th><th colspan="2">Cross-domain<br>A 与 B 跨来源</th></tr>',
            "<tr><th>A acc<br>旧摘要</th><th>B acc<br>新摘要</th><th>A acc<br>旧摘要</th><th>B acc<br>新摘要</th></tr>",
            "</thead>",
            "<tbody>",
        ]
        for name, *cells in self.table(entries, group, study):
            lines.append(
                "<tr><td>"
                + name
                + "</td>"
                + "".join('<td align="right">' + c + "</td>" for c in cells)
                + "</tr>"
            )
        return "\n".join(lines + ["</tbody>", "</table>"])


def variants(endpoint):
    return [rows[0], rows[1 if endpoint == "step32" else 2]] + [
        (endpoint, key, label) for key, label in methods if key != "first" or endpoint != "step32"
    ]


def publish():
    t = Data()
    assert len(t.grid) == 72 and t.grid.B_end.min() >= 58
    span = t.stop_text()
    export = []
    for key, defs in [
        ("Unassisted", rows),
        ("B>=90%", variants("mastery")),
        ("B step 32", variants("step32")),
    ]:
        for e, m, stage in defs:
            export.append([key, stage] + t.metrics(e, m))
    pd.DataFrame(
        export,
        columns=[
            "Comparison",
            "阶段与干预",
            "Same-domain (A acc)",
            "Same-domain (B acc)",
            "Cross-domain (A acc)",
            "Cross-domain (B acc)",
        ],
    ).to_csv(D / "accuracy_tables.csv", index=False, float_format="%.10g", encoding="utf-8-sig")

    def estimate(metric, endpoint):
        row = t.effect.loc[("grid", endpoint, metric)]
        return f'{row["same"]:.1%} / {row["cross"]:.1%}'

    pair = t.metrics("mastery", "none", "all", "grid", "tf_")
    file = D / "README.md"
    orig = file.read_text()
    start = orig.index("## 修复前后的 A 和 B 准确率")
    end = orig.index("## 怎样达到 100%")
    section = f"""## 修复前后的 A 和 B 准确率

**A acc** 是旧摘要整段准确率，**B acc** 是新摘要整段准确率。每条摘要 16 个 token，必须全部逐字正确。训练 B 前的起点是已训练 A、尚未更新 B 的模型。B 在这一行使用即将训练的同一批新样本。

- **Same-domain** 表示 A、B 来自同一数据集，例如 SAMSum → SAMSum。
- **Cross-domain** 表示 A、B 来自不同数据集，例如 SAMSum → PubMed。

A 和 B 不重复使用同一条样本，但模板措辞可能高度相近。主表使用全部 384 条 A，包括训练 B 之前就未能完整复现的 28 条。每条 A 分别配一个同来源与两个跨来源 B，故 A 的分母是 384 和 768，B 的分母是 1,536 和 3,072。所有准确率衡量训练样本的记忆。

### 训练 B 前后，不给任何修复提示

{t.render(rows)}

例如，BillSum 第 205 组的第 49 号 B 样本在训练 B 前已能逐字答对。对应的旧训练集中有一条 A 摘要与它在 16 位中有 15 位相同。[训练 B 前即答对的样本](initial_B_hits.csv)

**达标后的 15 条完整旧摘要全部来自 BillSum → BillSum。** 这一组是 15/128，另外 8 个方向均为 0/128。因此，同来源组 3.91% 的整体保留率并不代表三种来源都保留了完整答案。

**达标条件。** 72 个分支均从原始训练起点重跑，每 8 步检查一次各自全部 64 条 B。首次有至少 58 条逐字全对就停止。所有分支均达标。{span}。固定步数比较相同训练预算，达标比较允许更新次数不同。首次达标只代表当次检查，未要求后续持续达标。

[下载简表](accuracy_tables.csv) · [完整固定步数曲线](fixed_steps.csv) · [逐分支达标步数和计数](mastery_branches.csv) · [逐检查点记录](mastery_trace.csv) · [逐来源](by_source.csv) · [9 组对照图](source_pairs.png)

### B 达到 90% 后再修复 A

{t.render(variants('mastery'))}

解码提示只给 A，B 的结果按原模型计。逐次纠错这一行每次看参考答案。参数修复从同一个达标检查点分别重启，一步更新后重新测试 A 和 B，不再给提示。达标门槛只检查修复前的 B。每一步都给正确上下文时，达标后、修复前 A 的单步准确率为 {pair[0]:.1%} / {pair[2]:.1%}，与整段准确率分开报告。

原有的浅层遗忘问题仍可用同一批学会的 A 来检验。只看学 B 前全对的 356 条，达标后自由生成的逐位错误率为 {estimate('free_error','mastery')}。固定补第一位找回原错误的 {estimate('fraction_fixed','mastery')}，纠正首次偏离找回 {estimate('fraction_error','mastery')}。各组先同来源、后跨来源。这里按净找回的 token 算，和上表整段全对的口径不同。

### 固定训练 B 32 步后再修复 A

{t.render(variants('step32'))}

第 32 步的旧实验未在全部分支做固定首位的参数更新。其余修复来自已发表的 32 步记录。本轮逐分支核对训练 B 前的 A 和第 32 步的 A、B，逐位对错均与原始记录一致。

[两种终点的准确率和原始计数](before_after.csv) · [按种子配对的差值与区间](mastery_contrasts.csv) · [训练与复现方法](METHODS.md) · [新增原始记录](mastery.zip)

<details>
<summary>单独复验 · 另 8 个种子，SAMSum → SAMSum / PubMed</summary>

{t.render(rows,study='follow')}

此处是另外 128 条 A 和 16 个训练分支。两个方向各有 128 次 A 评估、512 次 B 评估，未与上面的 72 个分支合并。
</details>

### 保留旧口径 · 固定 32 步，只看原已学会的 A

{t.render(variants('step32'),group='learned')}

本表仅在 A 侧按训练 B 前逐字全对筛选，因此第一行 A 的 100% 由筛选条件决定。A 的分母是 356 和 712。下文固定 32 步的**救回率**只看这些已学会、后来又忘掉的案例。[原版计数](accuracy.csv)

"""
    file.write_text(orig[:start] + section + orig[end:])


if __name__ == "__main__":
    publish()
