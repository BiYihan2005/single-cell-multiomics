# 单细胞聚类中的共享与模态特异表征

[English](README.md) · **简体中文**　|　[项目首页](../README.zh-CN.md)

把 RNA 表达和 DNA 甲基化（MET）数据用于聚类时，一种做法是直接拼接两组主成分，另一种做法是用自编码器区分两种模态共有和各自特有的信息。哪种方法更能还原已知分组？本项目还加入了只用 RNA 主成分的基线。三种方法采用相同的余弦近邻图参数和 Leiden 聚类分辨率。

## 合成数据上的对照实验

![300 对合成样本在三种表征下的 UMAP 投影。每幅图按该方法得到的四个簇着色。](examples/synthetic/umap.png)

| 聚类所用的表征 | 簇数 | ARI | NMI | 余弦轮廓系数 |
| --- | ---: | ---: | ---: | ---: |
| 仅第一种模态（模拟 RNA 主成分） | 4 | 0.7032 | 0.7963 | 0.3805 |
| 拼接两种模态的主成分 | 4 | **0.7156** | 0.8021 | 0.3924 |
| 共享与模态特异表征 | 4 | 0.7127 | **0.8043** | 0.5314 |

合成数据中有 **5 个潜在分组**，三种方法都只找到了 4 个簇。直接拼接的调整兰德指数（ARI）略高，自编码器学到的表征则在归一化互信息（NMI）和轮廓系数上得分最高。这说明，即使各簇在表征空间中分隔得更清楚，它们与已知分组的一致性也未必更高。三幅图分别投影和着色，颜色和坐标只在各自图内有意义。

[全部 7 项指标](examples/synthetic/metrics.csv) · [每对样本的聚类结果](examples/synthetic/paired_clusters.csv) · [合成数据脚本](src/synthetic_demo.py)

脚本对同一批 300 个样本做两次带噪声的随机投影，得到两个配对视图。每个视图保留 22 个主成分，模型在 CPU 上训练 20 轮。随机种子为 42，近邻数为 18，分辨率为 0.50。训练时不使用分组标签，训练后用标签对同一批样本评分。

以上结果来自一次合成实验，只覆盖表征学习和聚类，跳过了基因组数据预处理和基因筛选。仓库未提供课程原始数据。

## 复现合成实验

从仓库根目录进入 `clustering/`，本页后续命令均在该目录下运行。

```bash
cd clustering
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/synthetic_demo.py
python -m unittest discover -s tests
```

仓库中的结果使用 Python 3.12、NumPy 2.3.5、scikit-learn 1.10.0、PyTorch 2.16.0、Scanpy 1.12.6、leidenalg 0.12.0 和 umap-learn 0.6.1 生成。依赖版本或硬件不同，结果可能略有差异。

## 如何把甲基化区间映射到基因

正链基因的转录起始位点（TSS）取基因区间的起点，负链基因取终点。默认启动子窗口从 TSS 向两侧各延伸 2,000 个碱基，左边界最小取 0。每个甲基化区间（bin）对某一区域的贡献与两者的重叠长度成正比。

下图以正链基因为例，坐标仅作示意。`prom.` 表示启动子，`body` 表示扣除启动子后的基因体。

```text
                 TSS
       80        100       120                 160       200
bin    [========================================)
gene             [========================================)
prom.  [===================)                        40 个碱基
body                       [====================)   40 个碱基
```

图中 bin 与基因重叠 60 个碱基，其中只有 20 个落在启动子内。按默认设置 `body_exclude_promoter`，基因体权重为 60 − 20 = 40。旧版实现误扣了 bin 与启动子重叠的全部 40 个碱基。如果使用过旧版缓存，请先重新生成特征，再比较结果。

程序分别计算各区域的加权均值，再综合 RNA 表达方差、配对样本的跨模态相关性和交叉拟合得到的 LightGBM 特征重要性筛选基因。

## 运行课程项目

所需文件见[输入说明](data/README.md)，算法细节见[方法说明](METHOD.md)。课程项目原配置选取 1,500 个基因，保留 22 个主成分，近邻数为 18，分辨率为 0.50。仓库中没有参数搜索日志，无法据此确认这些取值的由来。原程序在 Leiden 运行**结束后**检查结果是否恰好为 10 个簇。使用其他数据集时，可按下例用 `--expected-clusters 0` 关闭检查。

```bash
python src/shared_private_pipeline.py \
  --rna data/adata_rna.h5ad --met data/adata_met.h5ad \
  --gencode-bed data/gencode.hg38.v29.genes.bed \
  --output-dir outputs/run --expected-clusters 0
python src/evaluate_clustering.py outputs/run --output outputs/comparison
```

主程序按两种模态的样本 ID 并集生成 `submission.csv`，同时保存诊断信息、训练记录、PCA 矩阵和 `unified_embeddings.csv`。[评估脚本](src/evaluate_clustering.py)则**只用两种模态均有记录的样本 ID** 重建三张近邻图。其中，RNA 图使用联合筛选特征后的 RNA 主成分坐标。

如需对照已知分组评分，在评估命令末尾加上 `--labels labels.csv`。标签文件包含 `id,label` 两列，每个配对 ID 恰好对应一行。没有标签时，脚本报告余弦轮廓系数、Calinski–Harabasz 指数和 Davies–Bouldin 指数，这些指标描述各表征空间中的聚类几何结构。

## 方法来源与课程材料

本项目借鉴了 Chengxuan Qian、Shuo Xing、Shawn Li、Yue Zhao 和 Zhengzhong Tu 的论文 [DecAlign: Hierarchical Cross-Modal Alignment for Decoupled Multimodal Representation Learning](https://arxiv.org/abs/2503.11892)（ICLR 2026，arXiv:2503.11892）中的共享与模态特异表征拆分方法，以及最大均值差异（MMD）对齐方法。实现中采用图伪标签、对比损失和重建损失，省去了原论文完整的传输机制和 Transformer 架构。[实现说明](METHOD.md)

[中文课程演示稿《DecAlign-LGBM 算法设计》](METHOD.pdf)共 24 页，记录了当时的实验统计、代码片段和论文框架，第 17 页注明了文献来源。当前实现及区间权重修正见 [METHOD.md](METHOD.md)。演示稿中的课程结果与本页的合成对照实验分开报告。

[MIT 许可证](LICENSE)
