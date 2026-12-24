# 前缀分叉如何扩展到百万级

[实现](prefix_fast.py) · [原始测速记录](benchmark.csv) · [与旧实验对照](prefix_check.csv)

每个位置 t 使用完全一样的参考摘要 token 前缀。先数前 t−1 位相同的摘要数 M，再数前 t 位也相同的摘要数 S，分叉得分为 **ln((M+1)/(S+1))**。A 内计算时排除查询自身，重复样本的其他副本仍然参与。B 中的所有记录都参与。没有匹配时 M=S=0，得分为零，因此最好同时保留匹配数。分叉值不能单独区分「没有证据」和「所有匹配都支持」。

旧版同时比较 A×A 和 A×B，时间与中间矩阵的规模随 L(A²+AB) 增长。新版把两批定长序列按字典序一起排序，再从左往右扫描各列。相同前缀排在一起，扫描到第 t 位时，只需把新的分界点加入已有分组。每组的 A 和 B 计数就是当前位置的 S，也会成为下一位置的 M。计数不依赖哈希，无近似检索。

令 N 为两批总条数，L 为长度。按比较排序给出保守上界 O(L N log N)，排序后分叉计数为 O(L N)。逐列计算的计数工作数组为 O(N)，输入及拼接副本占 O(L N)。完整接口还保存 12 个输出矩阵。逐列输出可降低内存。这仍要求合并后的输入能放入内存，超大语料可以按前缀做外部排序和分组计数。

```python
from prefix_fast import iter_slots, prefix

# a, b are integer arrays shaped (number_of_summaries, L)
for slot, scores in iter_slots(a, b, full=False):
    print(slot + 1, scores["a_branch"].mean(), scores["b_branch"].mean())

# Drop-in equivalent of the original 12 prefix features on smaller sets
features = prefix(a, b)
```

| A 和 B 各自的大小 | 耗时 | 进程峰值 RSS |
|---:|---:|---:|
| 1,000 | 0.0035 秒 | 22 MiB |
| 10,000 | 0.0345 秒 | 26 MiB |
| 100,000 | 0.471 秒 | 69 MiB |
| 1,000,000 | 5.626 秒 | 471 MiB |

使用共享 AMD EPYC 7702、单 Python 进程。每条 16 个 int32 合成 token，词表大小 50,000，半数共享四个开头 token。前三档报告三次测试的中位数，最大档仅一次。计时包含排序、A 和 B 分叉计数、逐列汇总校验。内存包含输入，计时不含输入生成、磁盘写出、其他 10 个特征或模型推理。运行 `python bench.py` 可重测，输出将更新 benchmark.csv。

`python test_prefix.py` 用独立的小规模枚举检查重复条目、空 B 和不同批量大小。在含 Report 4 的原始 sets.npz 及 Report 8 匹配记录的环境下，`python test_prefix.py --archive` 可核对 64 组共 768 个数组。两种分叉分数的 131,072 个数值完全相同。完整 12 个特征的最大绝对误差为 2.67×10⁻¹⁵ 以内。

**计算能扩展，统计含义仍取决于 B。** 用实际将训练的 B 批次或训练窗口作参照。改用整个语料库会改变 M 和 S，也会改变分数的含义。长且独特的前缀在大数据里也可能无人匹配。这个实现仅加速精确前缀特征，#2、#12B 与 #15 的高维近邻搜索仍需另行处理。
