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

### 固定阈值下检查了多少人

根据上一轮逐折指标恢复的混淆矩阵如下。真实欺诈率为 5%，两组模型均使用 0.5 阈值。

| 模型 | 标记为欺诈 | 真阳性 | 误报 | 漏报 | 真阴性 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CCHAN + BCE | 295（1.48%） | 215 | 80 | 785 | 18,920 |
| CCHAN + Cost-BCE | 10,969（54.85%） | 915 | 10,054 | 85 | 8,946 |

Cost-BCE 在这个阈值下使用了约 37 倍的检查名额。上表的召回率差异无法说明同等检查名额下的排序效果。完整实验会让两组模型在同一折分别只检查得分最高的 1%、5%、10%、20% 和 50% 患者，比较 Recall、Precision 和 Savings。

## 完整实验进度

[Kaggle 完整实验](https://www.kaggle.com/code/callingzeng/cchan-full-reproduction) 已启动。以下项目的完整结果待该次十折运行结束。

| 论文项目 | 本次实验 | 状态 |
| --- | --- | --- |
| 表 4 | 重建图的节点与边统计 | 构图已完成 |
| 表 5 | LR、RF、XGB、SVM、GCN、GraphSAGE、GAT、CCHAN | 十折运行中 |
| 表 6 | 基础节点、耦合节点、全部节点 × BCE、Cost-BCE | 十折运行中 |
| 表 7 | 直接识别、群体识别、增强推断、全部元路径 | 十折运行中 |
| 图 6 | 记录完整模型每折 200 轮的元路径权重，绘制分布 | 等待训练结果 |
| 图 7 | 用折外预测在 900 名正常患者与 100 名欺诈患者中做 Top-K 成本曲线 | 等待折外预测 |
| 表 8 | 按审批金额分组检查优先级分数 | 等待折外预测 |
| 同等检查预算 | 各模型用相同名额比较召回率、精确率和 Savings | 等待折外预测 |

完整实验使用已有患者特征、稀疏 PP 配对和稀疏医院共访边。表 8 用金额分组汇总，避免公开单个患者示例。论文附录表 9 的网格搜索尚未运行，当前使用固定参数。

### 用 PowerShell 查看运行进度

在这台 Windows 机器上，以下命令使用工作区里已安装的 Kaggle CLI，以及环境变量中已有的 zzh 凭据。命令只查看远端进度，不启动本地训练。

```powershell
Set-Location 'F:\Research\CCHAN'
$env:PYTHONPATH = (Resolve-Path '.kaggle-tools').Path
$env:KAGGLE_API_TOKEN = $env:zzhkaggletoken
$run = 'callingzeng/cchan-full-reproduction'
$python = 'E:\python\python.exe'

& $python -m kaggle kernels status $run
& $python -m kaggle kernels logs $run --follow
```

日志中的 `Fold n/10` 是当前折，下一折出现时上一折已完成。按 Ctrl+C 停止本地日志跟踪，Kaggle 任务会继续。状态显示 `COMPLETE` 后，在同一个 PowerShell 窗口下载结果：

```powershell
& $python -m kaggle kernels output "$run/2" -p 'cchan-reproduction/results-full'
```

## 在 Kaggle 复跑

1. 登录有私有数据集访问权限的 Kaggle 账号，在 [实验页面](https://www.kaggle.com/code/callingzeng/cchan-reproduction) 查看或复制实验。
2. 在 GPU Notebook 中挂载 [私有输入数据集](https://www.kaggle.com/datasets/callingzeng/cchan-reproduction-inputs)，运行 [experiment.py](experiment.py)。也可以用已认证的 Kaggle CLI 在仓库根目录执行 `kaggle kernels push -p .`。如需创建自己的 Notebook，先更新 [kernel-metadata.json](kernel-metadata.json) 中的账号和数据集标识。
3. 完成后，在 Kaggle 输出中查看逐折指标、均值和标准差、元路径注意力权重及运行配置。

复跑完整实验时，先执行 `python package_full_kernel.py <打包目录>`，再用 `kaggle kernels push -p <打包目录>` 提交。打包只生成 Kaggle 脚本及配置。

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
