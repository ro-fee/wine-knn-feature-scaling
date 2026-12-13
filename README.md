# 葡萄酒品种分类与特征尺度

在 UCI Wine 的 178 份酒样上，比较原始欧氏距离、标准化和主成分投影对五近邻分类的影响。使用相同的五折划分，每一折只在训练行上拟合标准化与 PCA，划分种子为 42。

## 运行

建议使用 Python 3.13 和独立虚拟环境。在仓库目录执行以下命令。

```bash
python -m pip install -r requirements.txt
python verify.py
```

首次运行会从 UCI 下载原始压缩包，只保留 `wine.data` 并核对 SHA-256。离线时可以自行把原文件放在仓库根目录。已有数据时也可用 `python wine.py` 单独运行模型。

## 复核

`wine_predictions.csv` 按原始文件行号列出标签、折号和各配置的预测。`wine_results.json` 保存答对数、宏平均 F1、混淆矩阵、预测变化和第一个纠正样本的邻居。重新运行会覆盖这两个输出文件。

| 设置 | 答对数 / 178 |
| --- | ---: |
| 原始特征 | 121 |
| 仅将脯氨酸一列除以 1000 | 150 |
| 标准化 | 173 |
| 标准化后保留两个主成分 | 172 |

仅改写最后一列的尺度就改变了 63 条原始预测。标准化后，改写前后的预测逐条相同。

## 数据与方法

- Aeberhard S, Forina M. [Wine](https://doi.org/10.24432/C5PC7J). UCI Machine Learning Repository, 1992. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- scikit-learn [特征缩放示例](https://github.com/scikit-learn/scikit-learn/blob/1.7.2/examples/preprocessing/plot_scaling_importance.py)
- Jolliffe IT, Cadima J. [Principal component analysis](https://doi.org/10.1098/rsta.2015.0202), 2016.
