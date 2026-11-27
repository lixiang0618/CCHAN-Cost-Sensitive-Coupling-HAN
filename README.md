# CCHAN 医保欺诈检测复现实验

本仓库记录一次在 Kaggle GPU 上完成的 CCHAN 十折复现实验。实验从 1,830,386 条理赔记录重建异质图，覆盖 20,000 名患者，其中 1,000 名带有欺诈标签。每折只对留出的患者计算指标。

## 十折结果

| 模型 | Precision | Recall | ROC-AUC | Savings |
| --- | ---: | ---: | ---: | ---: |
| LR | 0.7369 | 0.2563 | 0.8412 | -2.4532 |
| 基础图 + BCE | 0.7171 | 0.2398 | 0.7116 | -2.3184 |
| CCHAN + BCE | 0.7291 | 0.2155 | 0.7056 | -2.5999 |
| CCHAN + Cost-BCE | 0.0835 | 0.9158 | 0.8418 | 0.2924 |
| 论文报告的 CCHAN | 0.8607 | 0.9150 | 0.9693 | 0.5836 |

Cost-BCE 的召回率接近论文报告值，Precision、ROC-AUC 和 Savings 均有差距。Savings 以全部检查和全部不检查中成本较低的一项为基准。负值表示模型的决策成本高于该基准。

## 在 Kaggle 复跑

1. 登录有私有数据集访问权限的 Kaggle 账号，在 [实验页面](https://www.kaggle.com/code/callingzeng/cchan-reproduction) 查看或复制实验。
2. 在 GPU Notebook 中挂载 [私有输入数据集](https://www.kaggle.com/datasets/callingzeng/cchan-reproduction-inputs)，运行 [experiment.py](experiment.py)。也可以用已认证的 Kaggle CLI 在仓库根目录执行 `kaggle kernels push -p .`。如需创建自己的 Notebook，先更新 [kernel-metadata.json](kernel-metadata.json) 中的账号和数据集标识。
3. 完成后，在 Kaggle 输出中查看逐折指标、均值和标准差、元路径注意力权重及运行配置。

私有数据集包含患者特征、标签、构图字段和按患者汇总的原始审批金额。持有这些输入的研究者可使用 `python prepare_inputs.py <原始CSV目录> <私有上传暂存目录>` 准备自己的 Kaggle 私有数据集。需要的源文件是 `df_train.csv`、`df_train_id3.csv` 和 `finalfeatures.csv`。该命令只准备文件，训练在 Kaggle 完成。

## 实验口径

- 构图使用理赔中实际观察到的患者、医院和疾病关系。患者配对在每个共享医院或疾病的组内采用稀疏连接。
- 使用转导式评估。理赔结构与患者特征参与全图消息传递，训练损失只使用训练折的标签，标准化参数也只在训练折拟合。
- 十折随机种子为 42，每折训练 50 轮。分类阈值为 0.5，检查成本为 280.9，λ 为 0.8。金额取原始审批金额的患者级总和。
- [论文公开 notebook](https://github.com/xiaofeistart/CCHAN-Cost-Sensitive-Coupling-HAN/blob/main/CCHAN.ipynb) 使用归一化金额和 0.06 的检查成本。其评估函数接收 `test_mask`，计算指标时使用了全体患者的预测和标签。

## 仓库文件

- [experiment.py](experiment.py) 包含构图、训练和评估。
- [prepare_inputs.py](prepare_inputs.py) 准备私有 Kaggle 输入。
- [results/summary.csv](results/summary.csv) 保存十折均值与标准差。
- [results/fold_metrics.csv](results/fold_metrics.csv) 保存四组模型的 40 条逐折结果。
- [results/attention.csv](results/attention.csv) 保存各折的平均元路径注意力权重。
- [results/run_config.json](results/run_config.json) 记录本次运行的参数和节点数量。
