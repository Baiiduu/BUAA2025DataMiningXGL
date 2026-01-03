"""
训练结果可视化工具
用于生成训练曲线、混淆矩阵等可视化图表
"""
import json
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']  # 中文字体
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


def plot_training_curves(history_path, save_path=None):
    """绘制训练曲线"""
    with open(history_path, 'r', encoding='utf-8') as f:
        history = json.load(f)
    
    epochs = range(1, len(history['train_losses']) + 1)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'训练曲线 - {history.get("category", "Unknown")} - {history.get("model_name", "Unknown")}', 
                 fontsize=16, fontweight='bold')
    
    # 损失曲线
    axes[0, 0].plot(epochs, history['train_losses'], 'b-', label='训练损失', linewidth=2)
    axes[0, 0].plot(epochs, history['test_losses'], 'r-', label='测试损失', linewidth=2)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('损失曲线')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 准确率曲线
    axes[0, 1].plot(epochs, history['train_accs'], 'b-', label='训练准确率', linewidth=2)
    axes[0, 1].plot(epochs, history['test_accs'], 'r-', label='测试准确率', linewidth=2)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].set_title('准确率曲线')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 最佳性能标注
    best_epoch = np.argmax(history['test_accs']) + 1
    best_acc = history['test_accs'][best_epoch - 1]
    axes[0, 1].axvline(x=best_epoch, color='g', linestyle='--', alpha=0.5, label=f'最佳: Epoch {best_epoch}')
    axes[0, 1].scatter([best_epoch], [best_acc], color='g', s=100, zorder=5)
    axes[0, 1].annotate(f'{best_acc:.2f}%', 
                        xy=(best_epoch, best_acc),
                        xytext=(10, 10), textcoords='offset points',
                        bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
                        arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
    
    # 混淆矩阵
    cm = np.array(history['confusion_matrix'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Good', 'Bad'], 
                yticklabels=['Good', 'Bad'],
                ax=axes[1, 0])
    axes[1, 0].set_xlabel('预测标签')
    axes[1, 0].set_ylabel('真实标签')
    axes[1, 0].set_title('混淆矩阵')
    
    # 性能指标
    report = history['classification_report']
    # 处理不同的键名格式
    if 'good' in report:
        good_key, bad_key = 'good', 'bad'
    elif '0' in report:
        good_key, bad_key = '0', '1'
    else:
        print('警告: 无法识别分类报告的键名')
        return
    
    metrics_data = {
        'Good': [
            report[good_key]['precision'],
            report[good_key]['recall'],
            report[good_key]['f1-score']
        ],
        'Bad': [
            report[bad_key]['precision'],
            report[bad_key]['recall'],
            report[bad_key]['f1-score']
        ]
    }
    
    x = np.arange(len(['Precision', 'Recall', 'F1-Score']))
    width = 0.35
    
    axes[1, 1].bar(x - width/2, metrics_data['Good'], width, label='Good', alpha=0.8)
    axes[1, 1].bar(x + width/2, metrics_data['Bad'], width, label='Bad', alpha=0.8)
    axes[1, 1].set_xlabel('指标')
    axes[1, 1].set_ylabel('得分')
    axes[1, 1].set_title('分类指标对比')
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(['Precision', 'Recall', 'F1-Score'])
    axes[1, 1].legend()
    axes[1, 1].set_ylim([0, 1.1])
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    # 添加数值标注
    for i, (good_val, bad_val) in enumerate(zip(metrics_data['Good'], metrics_data['Bad'])):
        axes[1, 1].text(i - width/2, good_val + 0.02, f'{good_val:.3f}', 
                       ha='center', va='bottom', fontsize=9)
        axes[1, 1].text(i + width/2, bad_val + 0.02, f'{bad_val:.3f}', 
                       ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'图表已保存至: {save_path}')
    else:
        plt.show()
    
    plt.close()


def plot_confusion_matrix_detailed(history_path, save_path=None):
    """绘制详细的混淆矩阵"""
    with open(history_path, 'r', encoding='utf-8') as f:
        history = json.load(f)
    
    cm = np.array(history['confusion_matrix'])
    
    # 计算百分比
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f'混淆矩阵 - {history.get("category", "Unknown")}', 
                 fontsize=16, fontweight='bold')
    
    # 绝对数量
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Good', 'Bad'], 
                yticklabels=['Good', 'Bad'],
                ax=axes[0], cbar_kws={'label': '样本数'})
    axes[0].set_xlabel('预测标签')
    axes[0].set_ylabel('真实标签')
    axes[0].set_title('混淆矩阵 (绝对数量)')
    
    # 百分比
    sns.heatmap(cm_percent, annot=True, fmt='.1f', cmap='Greens',
                xticklabels=['Good', 'Bad'], 
                yticklabels=['Good', 'Bad'],
                ax=axes[1], cbar_kws={'label': '百分比 (%)'})
    axes[1].set_xlabel('预测标签')
    axes[1].set_ylabel('真实标签')
    axes[1].set_title('混淆矩阵 (百分比)')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'图表已保存至: {save_path}')
    else:
        plt.show()
    
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='训练结果可视化')
    parser.add_argument('--history', type=str, required=True,
                       help='训练历史JSON文件路径')
    parser.add_argument('--output_dir', type=str, default='visualizations',
                       help='输出目录')
    parser.add_argument('--type', type=str, default='all',
                       choices=['all', 'curves', 'confusion'],
                       help='可视化类型')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 获取文件名（不含路径和扩展名）
    base_name = os.path.splitext(os.path.basename(args.history))[0]
    
    if args.type in ['all', 'curves']:
        output_path = os.path.join(args.output_dir, f'{base_name}_training_curves.png')
        plot_training_curves(args.history, output_path)
    
    if args.type in ['all', 'confusion']:
        output_path = os.path.join(args.output_dir, f'{base_name}_confusion_matrix.png')
        plot_confusion_matrix_detailed(args.history, output_path)


if __name__ == '__main__':
    main()

