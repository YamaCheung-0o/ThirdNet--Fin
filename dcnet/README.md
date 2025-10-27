# DCNet Implementation

基于深度学习的眼部疾病分类模型DCNet的PyTorch实现。

## 模型架构

DCNet模型由三个核心模块构成：

1. **主干网络 (Backbone CNN)**
   - 使用ResNet架构（如ResNet-18, ResNet-34, ResNet-50）
   - 移除最后的全连接层，使用在ImageNet上预训练的权重进行初始化

2. **空间相关模块 (Spatial Correlation Module, SCM)**
   - 模型的核心创新点
   - 计算左右眼之间的相关性并融合特征

3. **分类器 (Classifier)**
   - 对增强后的特征进行全局平均池化
   - 通过小型全连接网络进行分类

## 项目结构

```
dcnet/
├── models/
│   └── dcnet.py          # DCNet模型实现
├── train/
│   └── train.py          # 训练脚本
├── data/
│   └── data_utils.py     # 数据处理工具
├── main.py               # 主程序入口
├── requirements.txt      # 项目依赖
└── README.md             # 说明文档
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

```bash
python main.py --data_dir ./data --epochs 50 --batch_size 16
```

### 参数说明

- `--data_dir`: 数据集目录路径
- `--model_save_dir`: 模型保存目录
- `--label_file`: 标签文件路径（Excel）
- `--backbone`: 主干网络类型 (resnet18, resnet34, resnet50)
- `--epochs`: 训练轮数
- `--batch_size`: 批大小
- `--learning_rate`: 初始学习率
- `--gpu`: 使用的GPU编号 (-1表示使用CPU)

## 数据集
- ODIR-5K(on kaggle can be downloaded from https://www.kaggle.com/datasets/tanjem)ahamed/odir5k-classification

## 训练配置

- **优化器**: SGD
- **学习率策略**: Poly学习率衰减策略 (初始学习率0.007)
- **训练周期**: 50个epoch
- **损失函数**: 多标签软间隔损失

## 评估指标

按照ODIR-2019挑战赛的建议，使用以下四个指标综合评价模型性能:

1. Kappa分数
2. F1分数
3. AUC（曲线下面积）
4. AVG（前三项指标的平均值）

## 复现注意事项

1. 骨干网络选择：实验表明，性能随网络深度增加而提升，但在ResNet-50后会出现平台期。考虑到计算效率，ResNet-50是性能和复杂度的最佳平衡点。
2. 数据预处理：将所有CFP图像调整为统一分辨率（448×448）。
3. 数据增强：在训练时，采用随机裁剪进行数据增强；在测试时，使用中心裁剪。
4. 数据划分：由于数据量相对较小，建议采用5折交叉验证，以确保结果可靠性。

## 引用
```bash
Junjun He, Cheng Li, Jin Ye, Yu Qiao, Lixu Gu,
Multi-label ocular disease classification with a dense correlation deep neural network,
Biomedical Signal Processing and Control,
Volume 63,
2021,
102167,
ISSN 1746-8094,
https://doi.org/10.1016/j.bspc.2020.102167.
(https://www.sciencedirect.com/science/article/pii/S1746809420303062)
Abstract: Early diagnosis and timely treatment of ocular diseases are vital to prevent irreversible vision loss. Color fundus photography is an effective and economic tool for fundus screening. Since few symptoms are visible in the early disease stages, automatic and robust diagnosing algorithms according to color fundus photographs are in urgent need. Existing studies concentrate on image-level diagnoses treating the eyes independently without utilizing the useful correlation information between the left and right eyes. Besides, they commonly target only one or several ocular disease categories at a time. Considering the importance of both patient-level diagnosis correlating bilateral eyes and multi-label disease classification, we propose a patient-level multi-label ocular disease classification model based on convolutional neural networks. Specifically, a dense correlation network (DCNet) is designed to tackle the problem. DCNet consists of three major modules, a backbone CNN for feature extraction, a spatial correlation module for feature correlation, and a classifier for classification score generation. The backbone CNN extracts two sets of features from the left and right color fundus photographs, respectively. Subsequently, the spatial correlation module captures the pixel-wise correlations between the two feature sets. Then, the processed features are fused to get a patient-level representation. The final disease classification is conducted with the patient-level representation. Adopting a multi-label soft margin loss, the effectiveness of the proposed model is evaluated on a publicly available dataset, and the classification performance is improved with a large margin compared with multiple baseline methods.
Keywords: Ocular disease classification; Dense correlation network; Patient-level diagnosis; Multi-label annotation
```