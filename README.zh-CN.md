# 单细胞多组学算法研究

[English](README.md) · **简体中文**

只用一个细胞的 DNA 甲基化数据，能把它的 RNA 表达预测得多准？如果两种数据都有，联合建模能否更准确地识别细胞群？

| 研究任务 | 输入 | 输出 | 实验结果 |
| --- | --- | --- | --- |
| [跨模态预测](translation/README.zh-CN.md) | 预测时只用 DNA 甲基化数据 | 每个细胞的 RNA 表达谱 | [6 个残差权重，12 次对照实验](translation/outputs/ablation_alpha.csv) |
| [多组学联合聚类](clustering/README.zh-CN.md) | RNA 表达与 DNA 甲基化数据 | 每个细胞所属的簇 | [3 种表征的聚类指标](clustering/examples/synthetic/metrics.csv) |

两项研究都比较了神经网络和简单基线的表现。下文的结果来自**两套独立的合成数据**，每项实验只使用了一个随机种子。仓库不含课程原始数据。

## 1. 加入残差网络，预测能改善多少？

先估计细胞属于各个类型的概率，再按概率对各类型的平均 RNA 表达谱加权，得到基线预测。接着用神经网络预测需要修正的部分。在 80 个合成测试细胞上，整体 Pearson 相关系数最多从 0.964388 提高到 0.964447，增幅为 **0.000059**。采用默认残差权重 0.4 时，单用基线的得分反而略高。

![两种训练方式下，Pearson 相关系数和均方根误差随残差权重的变化](translation/outputs/ablation_alpha.png)

[复现实验](translation/README.zh-CN.md#3-复现实验) · [模型与评估方法](translation/METHOD.md) · [输入数据格式](translation/DATA.md)

## 2. 分得更开，就更接近已知分组吗？

300 对合成样本中有 **5 个潜在分组，三种方法都只找到了 4 个簇**。把两种模态共有的信息和各自特有的信息分开学习，得到的轮廓系数最高（0.5314）。但按调整兰德指数衡量，直接拼接两组主成分的结果更接近已知分组（0.7156 对 0.7127）。可见，簇之间分隔得更清楚，未必能更准确地还原原有分组。

![三种表征各自的 UMAP 投影，颜色代表各方法得到的簇](clustering/examples/synthetic/umap.png)

三幅图分别投影和着色，颜色与坐标只在各自图内有意义。这次实验只比较表征学习与聚类，跳过了基因组数据预处理和基因筛选。

[复现对照实验](clustering/README.zh-CN.md#复现合成实验) · [方法来源与 DecAlign 引用](clustering/README.zh-CN.md#方法来源与课程材料) · [中文课程演示稿](clustering/METHOD.pdf)

## 如何运行

克隆仓库后，从根目录开始，按[跨模态预测指南](translation/README.zh-CN.md)或[联合聚类指南](clustering/README.zh-CN.md)操作。两份指南的第一步都是进入相应子目录。两个项目各自使用独立的 Python 环境，已记录的实验使用 Python 3.12。

```bash
git clone https://github.com/BiYihan2005/single-cell-multiomics.git
cd single-cell-multiomics
```

两个子项目均保留原有 MIT 许可证和版权声明，详见[跨模态预测](translation/LICENSE)和[联合聚类](clustering/LICENSE)。
