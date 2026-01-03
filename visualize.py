"""
任务4: 无监督疾病诊断结果可视化工具
用于生成混淆矩阵、ROC曲线、性能对比等可视化图表
"""
import json
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, confusion_matrix
from sklearn.decomposition import PCA
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False


def load_results(results_path):
    """加载结果JSON文件"""
    with open(results_path, 'r', encoding='utf-8') as f:
        results = json.load(f)
    return results


def plot_confusion_matrices_detailed(results_path, save_path=None):
    """
    绘制详细的混淆矩阵（包含百分比）
    
    Args:
        results_path: 结果JSON文件路径
        save_path: 保存路径
    """
    results = load_results(results_path)
    
    model_names = list(results['models'].keys())
    n_models = len(model_names)
    
    fig, axes = plt.subplots(2, n_models, figsize=(6*n_models, 10))
    if n_models == 1:
        axes = axes.reshape(2, 1)
    
    fig.suptitle('混淆矩阵详细对比', fontsize=16, fontweight='bold')
    
    for idx, model_name in enumerate(model_names):
        cm = np.array(results['models'][model_name]['confusion_matrix'])
        
        # 绝对数量
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['正常', '患病'],
                   yticklabels=['正常', '患病'],
                   ax=axes[0, idx], cbar_kws={'label': '样本数'})
        axes[0, idx].set_xlabel('预测标签')
        axes[0, idx].set_ylabel('真实标签')
        axes[0, idx].set_title(f'{model_name}\n(绝对数量)')
        
        # 百分比
        cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
        sns.heatmap(cm_percent, annot=True, fmt='.1f', cmap='Greens',
                   xticklabels=['正常', '患病'],
                   yticklabels=['正常', '患病'],
                   ax=axes[1, idx], cbar_kws={'label': '百分比 (%)'})
        axes[1, idx].set_xlabel('预测标签')
        axes[1, idx].set_ylabel('真实标签')
        axes[1, idx].set_title(f'{model_name}\n(百分比)')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'混淆矩阵图已保存: {save_path}')
    else:
        plt.show()
    
    plt.close()


def plot_metrics_comparison_detailed(results_path, save_path=None):
    """
    绘制详细的性能指标对比图
    
    Args:
        results_path: 结果JSON文件路径
        save_path: 保存路径
    """
    results = load_results(results_path)
    
    model_names = list(results['models'].keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    metric_labels = ['准确率', '精确率', '召回率', 'F1分数', 'ROC-AUC']
    
    # 提取数据
    data = []
    for model_name in model_names:
        for metric, label in zip(metrics, metric_labels):
            data.append({
                '模型': model_name.split()[0] if len(model_name) > 15 else model_name,
                '指标': label,
                '得分': results['models'][model_name]['metrics'][metric]
            })
    
    df = pd.DataFrame(data)
    
    # 绘制
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(model_names)))
    
    for idx, (metric, label) in enumerate(zip(metrics, metric_labels)):
        if idx < len(axes):
            metric_data = df[df['指标'] == label]
            x = np.arange(len(model_names))
            values = [results['models'][name]['metrics'][metric] for name in model_names]
            
            bars = axes[idx].bar(x, values, color=colors, alpha=0.8)
            axes[idx].set_ylabel('得分')
            axes[idx].set_title(f'{label}对比')
            axes[idx].set_xticks(x)
            axes[idx].set_xticklabels([name.split()[0] if len(name) > 15 else name 
                                      for name in model_names], rotation=45, ha='right')
            axes[idx].set_ylim([0, 1.05])
            axes[idx].grid(True, alpha=0.3, axis='y')
            
            # 添加数值标注
            for bar, val in zip(bars, values):
                height = bar.get_height()
                axes[idx].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                              f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    
    # 隐藏多余的子图
    if len(metrics) < len(axes):
        for idx in range(len(metrics), len(axes)):
            axes[idx].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'性能对比图已保存: {save_path}')
    else:
        plt.show()
    
    plt.close()


def plot_all_metrics_radar(results_path, save_path=None):
    """
    绘制雷达图对比所有模型的性能
    
    Args:
        results_path: 结果JSON文件路径
        save_path: 保存路径
    """
    results = load_results(results_path)
    
    model_names = list(results['models'].keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    metric_labels = ['准确率', '精确率', '召回率', 'F1分数', 'ROC-AUC']
    
    # 计算角度
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]  # 闭合
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(model_names)))
    
    for idx, model_name in enumerate(model_names):
        values = [results['models'][model_name]['metrics'][metric] for metric in metrics]
        values += values[:1]  # 闭合
        
        ax.plot(angles, values, 'o-', linewidth=2, label=model_name, color=colors[idx])
        ax.fill(angles, values, alpha=0.25, color=colors[idx])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=10)
    ax.grid(True)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    ax.set_title('模型性能雷达图对比', size=16, fontweight='bold', pad=20)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'雷达图已保存: {save_path}')
    else:
        plt.show()
    
    plt.close()


def plot_summary_table(results_path, save_path=None):
    """
    绘制性能汇总表
    
    Args:
        results_path: 结果JSON文件路径
        save_path: 保存路径
    """
    results = load_results(results_path)
    
    model_names = list(results['models'].keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    metric_labels = ['准确率', '精确率', '召回率', 'F1分数', 'ROC-AUC']
    
    # 构建表格数据
    table_data = []
    for model_name in model_names:
        row = [model_name.split()[0] if len(model_name) > 15 else model_name]
        for metric in metrics:
            row.append(f"{results['models'][model_name]['metrics'][metric]:.4f}")
        table_data.append(row)
    
    # 绘制表格
    fig, ax = plt.subplots(figsize=(12, len(model_names) * 0.6 + 2))
    ax.axis('tight')
    ax.axis('off')
    
    table = ax.table(cellText=table_data,
                    colLabels=['模型'] + metric_labels,
                    cellLoc='center',
                    loc='center',
                    bbox=[0, 0, 1, 1])
    
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2)
    
    # 设置表头样式
    for i in range(len(metric_labels) + 1):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # 高亮最佳模型
    best_model_idx = None
    for idx, model_name in enumerate(model_names):
        if model_name == results['best_model']:
            best_model_idx = idx + 1
            break
    
    if best_model_idx:
        for i in range(len(metric_labels) + 1):
            table[(best_model_idx, i)].set_facecolor('#FFE082')
    
    plt.title('模型性能汇总表', fontsize=16, fontweight='bold', pad=20)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'汇总表已保存: {save_path}')
    else:
        plt.show()
    
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='无监督疾病诊断结果可视化')
    parser.add_argument('--results', type=str, required=True,
                       help='结果JSON文件路径')
    parser.add_argument('--output_dir', type=str, default='visualizations',
                       help='输出目录')
    parser.add_argument('--type', type=str, default='all',
                       choices=['all', 'confusion', 'metrics', 'radar', 'table'],
                       help='可视化类型')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 获取文件名（不含路径和扩展名）
    base_name = os.path.splitext(os.path.basename(args.results))[0]
    
    if args.type in ['all', 'confusion']:
        output_path = os.path.join(args.output_dir, f'{base_name}_confusion_matrices.png')
        plot_confusion_matrices_detailed(args.results, output_path)
    
    if args.type in ['all', 'metrics']:
        output_path = os.path.join(args.output_dir, f'{base_name}_metrics_comparison.png')
        plot_metrics_comparison_detailed(args.results, output_path)
    
    if args.type in ['all', 'radar']:
        output_path = os.path.join(args.output_dir, f'{base_name}_radar.png')
        plot_all_metrics_radar(args.results, output_path)
    
    if args.type in ['all', 'table']:
        output_path = os.path.join(args.output_dir, f'{base_name}_summary_table.png')
        plot_summary_table(args.results, output_path)
    
    print(f'\n所有可视化图表已保存到: {args.output_dir}')


if __name__ == '__main__':
    main()
