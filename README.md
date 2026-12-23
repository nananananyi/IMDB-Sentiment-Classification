# 基于深度学习的 IMDB 电影评论情感分类系统

## 1. 项目简介

使用 IMDB 电影评论数据集实现英文文本情感二分类，
对比传统机器学习与深度学习方法，并研究 Word2Vec
词向量初始化及模型融合对分类性能的影响。

## 2. 实验方法

- TF-IDF + Logistic Regression 基线模型
- TextCNN
- BiGRU
- Gensim Word2Vec 词向量消融实验
- Weighted Soft Voting 加权软投票融合

## 3. 数据集

来源：Stanford Large Movie Review Dataset

https://ai.stanford.edu/~amaas/data/sentiment/

最终训练集：19828 条
最终验证集：4950 条
官方测试集：25000 条

## 4. 实验环境

主环境：Python 3.13.5、PyTorch 2.11.0+cu128
GPU：NVIDIA GeForce RTX 3060 Laptop GPU

Word2Vec 独立训练环境：
Python 3.11、Gensim 4.3.3、NumPy 1.26.4、SciPy 1.12.0

主环境依赖见 requirements.txt。
Word2Vec 依赖见 requirements_word2vec.txt。

GPU 运行需要安装与本机显卡及驱动兼容的
PyTorch CUDA 版本，具体实验环境见 configs/environment.json。

## 5. 实验运行顺序

1. 数据集准备
2. 文本预处理
3. TF-IDF + LR 基线模型
4. TextCNN 与 BiGRU 模型
5. Word2Vec 独立训练及消融实验
6. 模型融合实验
7. 最终测试与结果分析
8. 系统演示与工程检查

按照对应 Jupyter Notebook 的顺序运行。

在其他计算机上复现实验时，须将 Notebook 中的
ROOT 及绝对文件保存路径修改为实际项目目录。

### 核心代码文件对应说明

| 功能模块 | 对应代码文件 |
|---|---|
| 文本预处理 | src/preprocess.py |
| 数据编码与加载 | src/deep_data.py |
| 深度学习模型定义 | src/deep_models.py |
| 模型训练 | src/train_deep.py |
| 基线模型训练 | 03_TFIDF_LR基线模型.ipynb |
| 模型评估与误差分析 | 07_最终测试与结果分析.ipynb |
| 情感分类预测 | src/predict.py |
| 独立桌面演示 | demo.py |

本项目采用 Python 模块与 Jupyter Notebook 相结合的方式组织代码。
模型评估功能集中在 07 号 Notebook 中实现，因此未单独设置 evaluate.py。

## 6. 最终实验结果

最佳模型：三模型加权软投票融合

融合权重：
LR = 0.50
TextCNN + Word2Vec = 0.25
BiGRU + Word2Vec = 0.25

测试集 Accuracy：90.46%
测试集 Macro-F1：90.46%
测试集 AUC：0.9653

完整实验结果见 results/ 目录。

## 7. 运行情感分类程序

在项目根目录执行：

python src/predict.py "This movie is absolutely amazing."

运行前需要准备 checkpoints/ 中对应的模型权重，
以及 configs/ 中的词汇表和融合配置。

## 8. 可复现性说明

固定随机种子为42，采用统一数据划分。
特征提取、词汇表构建和词向量训练仅使用训练集。
验证集用于模型选择、参数调整及融合权重确定。
官方测试集用于最终性能评估。

单一随机种子的实验结果不代表所有随机初始化条件下
均能获得完全相同的性能。

原始数据及模型权重可通过数据下载、
实验复现或单独提交的模型文件获取。

###9. 桌面交互界面

本项目使用 Tkinter 实现独立的情感分类演示界面。

在项目根目录执行：

```bash
python demo.py
```

系统自动加载已训练的模型，支持自定义英文电影评论输入、
各模型情感概率展示、加权融合预测及推理耗时显示。

运行前需确保 checkpoints/ 和 configs/ 中的相关文件完整，
无需重新训练模型。
