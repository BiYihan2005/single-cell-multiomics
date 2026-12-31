# 单细胞跨模态预测

[English](README.md) · **简体中文**　|　[项目首页](../README.zh-CN.md)

用 DNA 甲基化预测 RNA 表达时，在细胞类型原型的基础上加一个残差网络，能提高预测精度吗？在这组**合成测试数据**上，整体 Pearson 相关系数最多只提高了 0.000059。采用演示脚本的默认残差权重 0.4 时，预测效果还略逊于单用原型。

![合成测试集上的两种原型构建方式对比。样本内预测和五折交叉拟合的 Pearson 相关系数都在权重 0.2 附近达到峰值，随后降至基线以下。](outputs/ablation_alpha.png)

[12 次实验的结果与指标分布](outputs/ablation_alpha.csv) · [复现实验](#3-复现实验) · [方法说明](METHOD.md) · [数据格式](DATA.md)

## 1. 残差网络带来了多大提升？

第一阶段根据甲基化特征估计每个细胞属于各类型的概率，再按这些概率对训练集中各类型的平均 RNA 表达谱加权求和，得到原型预测。第二阶段用同一组甲基化特征预测残差。当 $\alpha=0$ 时，最终预测只取决于原型。

$$
\widehat{Y}_{\mathrm{test}} = \max\left(0, P_{\mathrm{test}} C + \alpha g_{\theta}(Z_{\mathrm{test}})\right).
$$

[消融实验脚本](scripts/run_ablation.py)比较了两种计算训练残差的方式。

- **样本内预测**用同一批训练细胞拟合模型并计算这些细胞的原型预测。
- **五折交叉拟合（折外预测，OOF）**每次留出一折，用其余四折拟合分类器、计算各类型的平均 RNA 表达谱，再预测留出折中的细胞。

预测测试集的原型时，两种方法都使用全部训练细胞，因此在 $\alpha=0$ 时得分相同。

| 残差权重 | 样本内 Pearson ↑ | 样本内 RMSE ↓ | OOF Pearson ↑ | OOF RMSE ↓ |
|---:|---:|---:|---:|---:|
| 0.0 | 0.964388 | 0.395389 | 0.964388 | 0.395389 |
| 0.2 | 0.964447 | 0.395066 | 0.964446 | 0.395074 |
| 0.4 | 0.964344 | 0.395632 | 0.964338 | 0.395667 |
| 0.6 | 0.964079 | 0.397083 | 0.964064 | 0.397163 |
| 0.8 | 0.963653 | 0.399409 | 0.963626 | 0.399552 |
| 1.0 | 0.963066 | 0.402594 | 0.963025 | 0.402815 |

与只用原型相比，权重为 0.2 时，样本内预测和折外预测的均方根误差（RMSE）分别降低了 0.000323 和 0.000315。权重达到 0.4 或更高时，两种方法的两项指标都比基线差。[合成数据生成器](scripts/make_synthetic_h5ad.py)让同一类型的细胞在每个模态下共享一个中心，这或许能解释为什么单用原型就有较好的表现。

本次比较只使用了一个随机种子和一个测试矩阵。指标差异很小，尚不足以说明值得引入残差网络。如果根据这组测试结果选定权重 0.2，还需要用独立数据重新评估。上述结果仅适用于此次合成实验，不能据此得出生物学结论或推断模型在外部基准上的表现。

## 2. 模型可以使用哪些数据？

| `--preprocess_mode` | 用于拟合预处理步骤的数据 |
|---|---|
| `train_only`（默认值，12 次实验均采用） | 只用训练集的甲基化数据拟合缺失值填补、方差筛选、标准化和主成分分析（PCA），再将同一套变换应用于测试细胞。 |
| `transductive` | 合并训练集和测试集的甲基化数据进行拟合。仅当评测规则允许测试输入参与预处理时使用，并在报告中明确说明。 |

两种模式都会按 ID 对齐共有特征。预测程序不读取合成测试集的 RNA 文件。只有在预测结果保存后，评估程序才会读取该文件。

`--prototype_folds` 单独控制有监督的原型预测阶段。即使使用折外预测，各训练折仍共用同一套预处理。神经网络在**生成训练集原型预测之后**才划分早停验证集，因此验证损失仅用于在训练过程中选择模型检查点。详见[方法与局限](METHOD.md)。

## 3. 复现实验

从仓库根目录开始，第一条命令会进入 `translation/`。本页其余命令都在该目录中运行。

完整对照实验使用 CPU，随机种子为 42。数据包括 300 个训练细胞、80 个测试细胞、5 种合成细胞类型、600 个甲基化特征和 120 个 RNA 输出。每次拟合使用 64 个主成分、宽度为 128 的隐藏层和 2 个残差块，每批 32 个样本，最多训练 20 轮。

```bash
cd translation
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
bash scripts/run_ablation.sh
```

脚本在临时目录生成输入数据和模型检查点，并覆盖[结果表](outputs/ablation_alpha.csv)和[对比图](outputs/ablation_alpha.png)。仓库中的结果使用 Python 3.12、NumPy 2.3.5、SciPy 1.18.1、scikit-learn 1.10.0 和 PyTorch 2.16.0 生成。软件版本和硬件差异可能影响结果的末几位小数。

### 评估单个预测文件

```bash
bash scripts/run_demo.sh
python src/evaluate.py outputs/demo_submission.csv data/synthetic/ground_truth.csv \
  --output outputs/demo_metrics.csv
```

演示脚本自动选择可用设备，使用样本内原型预测，残差权重为 $\alpha=0.4$。[评估程序](src/evaluate.py)按细胞和基因 ID 对齐预测矩阵与真实值矩阵，打印并保存整体 Pearson 和 Spearman 相关系数、RMSE、平均绝对误差（MAE），以及逐基因和逐细胞计算的相关系数分布。详见 [CSV 字段说明](DATA.md#evaluation-files)。

### 使用其他本地数据

仓库未包含原始课程数据。[预测程序](src/cross_modal_translation_pipeline.py)需要三个本地 AnnData 文件，具体要求见[数据格式说明](DATA.md)。

```bash
python src/cross_modal_translation_pipeline.py \
  --rna_train data/raw/adata_rna_train.h5ad \
  --met_train data/raw/adata_met_train.h5ad \
  --met_test data/raw/adata_met_test.h5ad \
  --output outputs/submission.csv \
  --model_path models/residual_expression_net.pt \
  --preprocess_mode train_only --prototype_folds 1 --residual_weight 0.4
```

[MIT 许可证](LICENSE)
