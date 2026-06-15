# MNIST MLP 手写数字识别

本项目使用 PyTorch 搭建多层感知机（MLP）模型，对 MNIST 手写数字数据集中的 0-9 数字进行分类识别。项目包含数据加载、模型训练、验证、测试、模型保存以及训练曲线可视化的完整流程，适合作为《人工智能导论》课程设计或深度学习入门实验。

## 项目简介

- 数据集：MNIST 手写数字数据集
- 模型：多层感知机（MLP）
- 任务：10 分类手写数字识别
- 框架：PyTorch
- 输出：最优模型参数、训练曲线图、测试集评估结果

## 文件说明

- `mnist_mlp_recognize.py`：主训练脚本
- `README.md`：项目说明文档
- `课程设计.md`：课程设计报告文档
- `data/`：MNIST 数据集自动下载保存目录
- `mnist_mlp.pth`：训练得到的最佳模型参数文件
- `training_curve.png`：训练过程生成的损失和准确率曲线图
- `img/`：导出的训练集和测试集图片，按类别分文件夹保存

## 环境依赖

本项目已在名为 `trail` 的 Conda 环境中完成安装与运行验证。主要依赖如下：

- Python 3.12
- torch 2.2.2+cu118
- torchvision 0.17.2+cu118
- matplotlib 3.11.0

如需自行安装，可使用：

```bash
pip install torch torchvision matplotlib
```

如果你的设备支持 GPU，可安装对应 CUDA 版本的 PyTorch，以加快训练速度。

## 运行方式

在项目根目录激活环境后执行：

```bash
conda activate trail
python mnist_mlp_recognize.py
```

程序会自动完成以下步骤：

1. 下载并加载 MNIST 数据集
2. 划分训练集、验证集和测试集
3. 导出训练集与测试集图片到 `img/` 目录，并按类别保存
4. 训练 MLP 模型
5. 保存验证集表现最好的模型参数
6. 绘制训练曲线图
7. 在测试集上评估最终结果

## 运行结果

在 `trail` 环境中实际运行后，训练过程输出如下：

- Epoch 1/5: Train Acc 0.8716, Val Acc 0.9332
- Epoch 2/5: Train Acc 0.9533, Val Acc 0.9525
- Epoch 3/5: Train Acc 0.9672, Val Acc 0.9627
- Epoch 4/5: Train Acc 0.9777, Val Acc 0.9713
- Epoch 5/5: Train Acc 0.9812, Val Acc 0.9712
- Test Acc: 0.9717

这说明模型在 MNIST 数据集上取得了较好的分类效果。

## 模型结构

本项目采用的 MLP 网络结构如下：

- 输入层：28 × 28 图像展平后输入
- 隐藏层 1：256 个神经元 + ReLU
- 隐藏层 2：128 个神经元 + ReLU
- 输出层：10 个神经元，对应数字 0-9

## 配置说明

脚本中的参数统一写在 `Config` 类中，可根据需要调整：

- `batch_size`：批大小
- `epochs`：训练轮数
- `lr`：学习率
- `momentum`：SGD 动量
- `val_ratio`：验证集比例
- `model_path`：模型保存路径
- `data_dir`：数据存储路径

## 实验结果文件

训练完成后，程序会生成以下文件：

- `mnist_mlp.pth`：最佳模型文件
- `training_curve.png`：训练曲线图
- `data/MNIST/`：下载并解压后的 MNIST 数据集

## 注意事项

- 首次运行会自动下载 MNIST 数据集，请确保网络可用。
- 运行前请先激活 `trail` 环境，避免依赖缺失。
- 当前脚本默认使用 `cuda`（如果可用），否则自动切换到 `cpu`。
- 若需复现实验，请保持随机种子设置不变。

## 可扩展方向

- 将 MLP 替换为 CNN，以提升分类精度
- 添加混淆矩阵和错误样本分析
- 增加早停、学习率调度和数据增强策略
- 将项目扩展为完整的手写数字识别小系统
