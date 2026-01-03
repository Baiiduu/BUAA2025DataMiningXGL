# 图像异常检测训练系统

## 项目结构

```
task2/
├── Image_Anomaly_Detection/
│   ├── hazelnut/
│   │   ├── train/
│   │   │   ├── good/      # 正常图像（标签：0）
│   │   │   └── bad/       # 异常图像（标签：1）
│   │   └── test/          # 测试图像（标签在JSON中）
│   ├── zipper/
│   │   ├── train/
│   │   │   ├── good/      # 正常图像（标签：0）
│   │   │   └── bad/       # 异常图像（标签：1）
│   │   └── test/          # 测试图像（标签在JSON中）
│   └── image_anomaly_labels.json  # 测试集标签文件
├── dataset.py              # 数据集加载器
├── model.py                # 模型定义
├── train.py                # 训练脚本
└── requirements.txt        # 依赖包

```

## 数据流程

### 训练数据
- **来源**: `Image_Anomaly_Detection/{category}/train/good/` 和 `Image_Anomaly_Detection/{category}/train/bad/`
- **标签**: 
  - `good/` 文件夹中的图像 → 标签 `0` (正常)
  - `bad/` 文件夹中的图像 → 标签 `1` (异常)

### 测试数据
- **来源**: `Image_Anomaly_Detection/{category}/test/`
- **标签**: 从 `image_anomaly_labels.json` 文件中读取
- **JSON格式**: 
  ```json
  {
    "hazelnut/test/001.png": {
      "original_category": "hazelnut",
      "label": "good"  // 或 "bad"
    }
  }
  ```

## 使用方法

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 训练模型
  
#### 训练hazelnut类别：
```bash
python train.py --category hazelnut --model_name resnet50 --epochs 50 --batch_size 32
```

#### 训练zipper类别：
```bash
python train.py --category zipper --model_name resnet50 --epochs 50 --batch_size 32
```

#### 完整参数说明：
```bash
python train.py \
    --data_root Image_Anomaly_Detection \
    --labels_json Image_Anomaly_Detection/image_anomaly_labels.json \
    --category hazelnut \
    --model_name resnet50 \
    --batch_size 32 \
    --epochs 50 \
    --lr 0.001 \
    --image_size 224 \
    --device cuda
```

### 3. 参数说明

- `--data_root`: 数据根目录（默认：`Image_Anomaly_Detection`）
- `--labels_json`: JSON标签文件路径（默认：`Image_Anomaly_Detection/image_anomaly_labels.json`）
- `--category`: 类别名称，`hazelnut` 或 `zipper`（默认：`hazelnut`）
- `--model_name`: 模型名称，可选：`resnet18`, `resnet34`, `resnet50`, `resnet101`（默认：`resnet50`）
- `--batch_size`: 批次大小（默认：32）
- `--epochs`: 训练轮数（默认：50）
- `--lr`: 学习率（默认：0.001）
- `--image_size`: 图像尺寸（默认：224）
- `--device`: 设备，`cuda` 或 `cpu`（默认：`cuda`）
- `--save_dir`: 模型保存目录（默认：`checkpoints`）
- `--log_dir`: 日志保存目录（默认：`logs`）

## 输出文件

训练完成后会生成：

1. **模型文件**: `checkpoints/best_model_{category}_{model_name}.pth`
   - 保存最佳测试准确率对应的模型

2. **训练历史**: `logs/training_history_{category}_{model_name}_{timestamp}.json`
   - 包含训练损失、准确率、混淆矩阵、分类报告等

3. **TensorBoard日志**: `logs/{category}_{model_name}_{timestamp}/`
   - 使用 `tensorboard --logdir logs` 查看训练曲线

## 代码逻辑确认

✅ **训练数据加载** (`AnomalyDataset`):
- 从 `train/good/` 加载正常图像（标签0）
- 从 `train/bad/` 加载异常图像（标签1）
- 自动应用数据增强（随机翻转、旋转、颜色抖动等）

✅ **测试数据加载** (`TestDataset`):
- 从 `test/` 文件夹加载所有图像
- 通过构建JSON键 `{category}/test/{filename}` 从JSON文件读取标签
- 将JSON中的 `"good"` 转换为标签 `0`，`"bad"` 转换为标签 `1`

✅ **训练流程** (`train.py`):
- 使用训练数据训练模型
- 每个epoch在测试集上评估
- 保存最佳模型（基于测试准确率）
- 输出详细的分类报告和混淆矩阵

## 模型架构

- **Backbone**: 预训练的ResNet（ResNet18/34/50/101）
- **分类头**: 两层全连接网络 + Dropout
- **损失函数**: CrossEntropyLoss
- **优化器**: Adam
- **学习率调度**: CosineAnnealingLR

