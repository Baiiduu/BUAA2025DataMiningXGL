"""
图像异常检测训练脚本
"""
import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm
import json
from datetime import datetime
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt
import seaborn as sns

from model import create_model
from dataset import get_data_loaders


def train_epoch(model, train_loader, criterion, optimizer, device):
    """训练一个epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc='Training')
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        # 前向传播
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        # 统计
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # 更新进度条
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100 * correct / total:.2f}%'
        })
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc


def evaluate(model, test_loader, criterion, device):
    """评估模型"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        pbar = tqdm(test_loader, desc='Evaluating')
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)
            
            # 前向传播
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # 统计
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # 更新进度条
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100 * correct / total:.2f}%'
            })
    
    epoch_loss = running_loss / len(test_loader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc, all_preds, all_labels


def calculate_metrics(all_preds, all_labels):
    """计算详细指标"""
    from sklearn.metrics import confusion_matrix, classification_report
    
    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, 
                                  target_names=['good', 'bad'],
                                  output_dict=True)
    
    return cm, report


def main():
    parser = argparse.ArgumentParser(description='图像异常检测训练')
    parser.add_argument('--data_root', type=str, 
                       default='Image_Anomaly_Detection',
                       help='数据根目录')
    parser.add_argument('--labels_json', type=str,
                       default='Image_Anomaly_Detection/image_anomaly_labels.json',
                       help='标签JSON文件路径')
    parser.add_argument('--category', type=str, default='hazelnut',
                       choices=['hazelnut', 'zipper'],
                       help='类别名称')
    parser.add_argument('--model_name', type=str, default='resnet50',
                       choices=['resnet18', 'resnet34', 'resnet50', 'resnet101'],
                       help='模型名称')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='批次大小')
    parser.add_argument('--epochs', type=int, default=50,
                       help='训练轮数')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='学习率')
    parser.add_argument('--image_size', type=int, default=224,
                       help='图像尺寸')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='数据加载器工作进程数')
    parser.add_argument('--save_dir', type=str, default='checkpoints',
                       help='模型保存目录')
    parser.add_argument('--log_dir', type=str, default='logs',
                       help='日志保存目录')
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'],
                       help='设备')
    
    args = parser.parse_args()
    
    # 设置设备 - 添加详细的CUDA检测信息
    print('=' * 60)
    print('设备检测信息:')
    print(f'  PyTorch版本: {torch.__version__}')
    print(f'  CUDA可用: {torch.cuda.is_available()}')
    if torch.cuda.is_available():
        print(f'  CUDA版本: {torch.version.cuda}')
        print(f'  GPU数量: {torch.cuda.device_count()}')
        for i in range(torch.cuda.device_count()):
            print(f'  GPU {i}: {torch.cuda.get_device_name(i)}')
    else:
        print('  警告: CUDA不可用，将使用CPU')
        print('  可能的原因:')
        print('    1. 未安装支持CUDA的PyTorch版本')
        print('    2. CUDA驱动版本不匹配')
        print('    3. GPU驱动未正确安装')
        print('  解决: 请从 https://pytorch.org 安装支持CUDA的PyTorch版本')
    print('=' * 60)
    
    # 设置设备
    if args.device == 'cuda' and not torch.cuda.is_available():
        print('警告: 指定使用CUDA但CUDA不可用，将使用CPU')
        device = torch.device('cpu')
    else:
        device = torch.device(args.device)
    
    print(f'\n使用设备: {device}')
    
    # 创建保存目录 - 检查并处理可能的文件冲突
    def ensure_dir(path):
        """确保路径是目录，如果存在同名文件则删除或重命名"""
        if os.path.exists(path):
            if os.path.isfile(path):
                # 如果存在同名文件，删除它
                try:
                    os.remove(path)
                    print(f'警告: {path} 是文件而不是目录，已删除')
                except PermissionError:
                    # 如果无法删除（权限问题），重命名它
                    backup_path = path + '.backup'
                    try:
                        os.rename(path, backup_path)
                        print(f'警告: {path} 是文件而不是目录，将其重命名为 {backup_path}')
                    except Exception as e:
                        print(f'错误: 无法处理 {path}，请手动删除: {e}')
                        raise
        try:
            os.makedirs(path, exist_ok=True)
        except PermissionError as e:
            print(f'错误: 无法创建目录 {path}，权限不足: {e}')
            print(f'请尝试以管理员身份运行，或手动创建目录')
            raise
    
    ensure_dir(args.save_dir)
    ensure_dir(args.log_dir)
    
    # TensorBoard writer
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_path = os.path.join(args.log_dir, f'{args.category}_{args.model_name}_{timestamp}')
    writer = SummaryWriter(log_path)
    
    # 加载数据
    print('加载数据...')
    train_loader, test_loader = get_data_loaders(
        data_root=args.data_root,
        category=args.category,
        labels_json=args.labels_json,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size
    )
    
    print(f'训练集大小: {len(train_loader.dataset)}')
    print(f'测试集大小: {len(test_loader.dataset)}')
    
    # 创建模型
    print(f'创建模型: {args.model_name}...')
    model = create_model(
        model_name=args.model_name,
        num_classes=2,
        pretrained=True,
        device=device
    )
    
    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    
    # 训练循环
    print('开始训练...')
    best_test_acc = 0.0
    best_test_loss = float('inf')
    
    train_losses = []
    train_accs = []
    test_losses = []
    test_accs = []
    
    for epoch in range(1, args.epochs + 1):
        print(f'\nEpoch {epoch}/{args.epochs}')
        print('-' * 50)
        
        # 训练
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # 评估
        test_loss, test_acc, test_preds, test_labels = evaluate(model, test_loader, criterion, device)
        
        # 学习率调度
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        # 记录
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        test_losses.append(test_loss)
        test_accs.append(test_acc)
        
        writer.add_scalar('Loss/Train', train_loss, epoch)
        writer.add_scalar('Loss/Test', test_loss, epoch)
        writer.add_scalar('Accuracy/Train', train_acc, epoch)
        writer.add_scalar('Accuracy/Test', test_acc, epoch)
        writer.add_scalar('Learning_Rate', current_lr, epoch)
        
        print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        print(f'Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%')
        print(f'Learning Rate: {current_lr:.6f}')
        
        # 保存最佳模型
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_test_loss = test_loss
            best_model_path = os.path.join(args.save_dir, 
                                         f'best_model_{args.category}_{args.model_name}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_acc': test_acc,
                'test_loss': test_loss,
                'model_name': args.model_name,
                'category': args.category
            }, best_model_path)
            print(f'保存最佳模型: {best_model_path} (Test Acc: {test_acc:.2f}%)')
        
        # 每10个epoch保存一次检查点
        if epoch % 10 == 0:
            checkpoint_path = os.path.join(args.save_dir,
                                         f'checkpoint_{args.category}_{args.model_name}_epoch{epoch}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_acc': test_acc,
                'test_loss': test_loss,
            }, checkpoint_path)
    
    # 最终评估 - 使用最佳模型
    print('\n' + '=' * 50)
    print('加载最佳模型进行最终评估...')
    checkpoint = torch.load(best_model_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    final_test_loss, final_test_acc, final_preds, final_labels = evaluate(
        model, test_loader, criterion, device
    )
    
    # 计算详细指标
    cm, report = calculate_metrics(final_preds, final_labels)
    
    print('\n最终测试结果:')
    print(f'测试损失: {final_test_loss:.4f}')
    print(f'测试准确率: {final_test_acc:.2f}%')
    print(f'\n混淆矩阵:')
    print(cm)
    print(f'\n分类报告:')
    # classification_report使用target_names时，键是'good'和'bad'，不是'0'和'1'
    if 'good' in report:
        print(f"Good - Precision: {report['good']['precision']:.4f}, "
              f"Recall: {report['good']['recall']:.4f}, "
              f"F1: {report['good']['f1-score']:.4f}")
        print(f"Bad - Precision: {report['bad']['precision']:.4f}, "
              f"Recall: {report['bad']['recall']:.4f}, "
              f"F1: {report['bad']['f1-score']:.4f}")
    elif '0' in report:
        # 如果没有使用target_names，键是'0'和'1'
        print(f"Good (0) - Precision: {report['0']['precision']:.4f}, "
              f"Recall: {report['0']['recall']:.4f}, "
              f"F1: {report['0']['f1-score']:.4f}")
        print(f"Bad (1) - Precision: {report['1']['precision']:.4f}, "
              f"Recall: {report['1']['recall']:.4f}, "
              f"F1: {report['1']['f1-score']:.4f}")
    print(f"Overall Accuracy: {report['accuracy']:.4f}")
    
    # 可视化混淆矩阵到TensorBoard
    try:
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Good', 'Bad'], 
                   yticklabels=['Good', 'Bad'],
                   ax=ax)
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        ax.set_title('Confusion Matrix')
        writer.add_figure('Confusion_Matrix', fig, close=True)
    except Exception as e:
        print(f'警告: 混淆矩阵可视化失败: {e}')
    
    # 保存训练历史
    history = {
        'train_losses': train_losses,
        'train_accs': train_accs,
        'test_losses': test_losses,
        'test_accs': test_accs,
        'best_test_acc': best_test_acc,
        'best_test_loss': best_test_loss,
        'final_test_acc': final_test_acc,
        'final_test_loss': final_test_loss,
        'confusion_matrix': cm.tolist(),
        'classification_report': report,
        'epochs': args.epochs,
        'model_name': args.model_name,
        'category': args.category
    }
    
    history_path = os.path.join(args.log_dir, 
                               f'training_history_{args.category}_{args.model_name}_{timestamp}.json')
    with open(history_path, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    print(f'\n训练历史已保存: {history_path}')
    
    writer.close()
    print('训练完成!')


if __name__ == '__main__':
    main()


