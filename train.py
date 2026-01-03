"""
任务4: 无监督疾病诊断模型训练脚本
使用多种无监督异常检测算法判断患者是否患病
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)
from sklearn.decomposition import PCA
from datetime import datetime
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False


def load_data(train_path, test_path):
    """
    加载训练集和测试集数据
    
    Args:
        train_path: 训练集CSV文件路径
        test_path: 测试集CSV文件路径
    
    Returns:
        train_data: 训练集特征数据 (只有正常样本)
        test_data: 测试集特征数据
        test_labels: 测试集标签 (0=正常, 1=患病)
    """
    print(f"正在加载数据...")
    
    # 加载训练集 (只有正常样本，无标签)
    train_df = pd.read_csv(train_path)
    print(f"训练集形状: {train_df.shape}")
    print(f"训练集列: {train_df.columns.tolist()}")
    
    # 加载测试集 (包含标签)
    test_df = pd.read_csv(test_path)
    print(f"测试集形状: {test_df.shape}")
    print(f"测试集列: {test_df.columns.tolist()}")
    
    # 分离特征和标签
    feature_cols = [col for col in train_df.columns if col.startswith('feature_')]
    train_data = train_df[feature_cols].values
    
    test_labels = test_df['label'].values
    test_data = test_df[feature_cols].values
    
    # 统计信息
    print(f"\n数据统计:")
    print(f"训练集样本数: {len(train_data)}")
    print(f"测试集样本数: {len(test_data)}")
    print(f"测试集中正常样本(label=0): {np.sum(test_labels == 0)}")
    print(f"测试集中患病样本(label=1): {np.sum(test_labels == 1)}")
    print(f"特征维度: {train_data.shape[1]}")
    
    return train_data, test_data, test_labels


def preprocess_data(train_data, test_data):
    """
    数据预处理：标准化
    
    Args:
        train_data: 训练集特征
        test_data: 测试集特征
    
    Returns:
        train_scaled: 标准化后的训练集
        test_scaled: 标准化后的测试集
        scaler: 标准化器
    """
    print("\n正在进行数据标准化...")
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_data)
    test_scaled = scaler.transform(test_data)
    print("数据标准化完成")
    
    return train_scaled, test_scaled, scaler


class AnomalyDetector:
    """异常检测器封装类"""
    
    def __init__(self, method='isolation_forest', **kwargs):
        """
        初始化异常检测器
        
        Args:
            method: 检测方法 ('isolation_forest', 'lof', 'one_class_svm')
            **kwargs: 各方法的超参数
        """
        self.method = method
        self.model = None
        self.kwargs = kwargs
        
        if method == 'isolation_forest':
            # Isolation Forest参数
            contamination = kwargs.get('contamination', 0.1)  # 异常样本比例估计
            n_estimators = kwargs.get('n_estimators', 100)
            max_samples = kwargs.get('max_samples', 'auto')
            random_state = kwargs.get('random_state', 42)
            
            self.model = IsolationForest(
                contamination=contamination,
                n_estimators=n_estimators,
                max_samples=max_samples,
                random_state=random_state,
                n_jobs=-1
            )
            
        elif method == 'lof':
            # Local Outlier Factor参数
            n_neighbors = kwargs.get('n_neighbors', 20)
            contamination = kwargs.get('contamination', 0.1)
            
            self.model = LocalOutlierFactor(
                n_neighbors=n_neighbors,
                contamination=contamination,
                novelty=True,  # 设置为True以支持predict方法
                n_jobs=-1
            )
            
        elif method == 'one_class_svm':
            # One-Class SVM参数
            nu = kwargs.get('nu', 0.1)  # 异常样本比例上限
            kernel = kwargs.get('kernel', 'rbf')
            gamma = kwargs.get('gamma', 'scale')
            
            self.model = OneClassSVM(
                nu=nu,
                kernel=kernel,
                gamma=gamma
            )
        else:
            raise ValueError(f"未知的异常检测方法: {method}")
    
    def fit(self, X):
        """
        在正常样本上训练模型
        
        Args:
            X: 训练数据 (只有正常样本)
        """
        print(f"\n正在使用 {self.method} 训练模型...")
        self.model.fit(X)
        print(f"{self.method} 模型训练完成")
    
    def predict(self, X):
        """
        预测样本是否为异常
        
        Args:
            X: 测试数据
        
        Returns:
            predictions: 预测结果 (1=正常, 0=异常/患病)
        """
        pred = self.model.predict(X)
        
        # 将预测结果转换: -1 (异常) -> 0 (患病), 1 (正常) -> 1 (正常)
        # 但在我们的任务中，1表示患病，0表示正常，所以需要反转
        # Isolation Forest和LOF: -1表示异常，1表示正常
        # 在我们的标签中: 1表示患病，0表示正常
        # 所以: -1 (异常) -> 1 (患病), 1 (正常) -> 0 (正常)
        predictions = (pred == -1).astype(int)
        
        return predictions
    
    def decision_function(self, X):
        """
        获取决策函数值（用于计算ROC-AUC）
        
        Args:
            X: 测试数据
        
        Returns:
            scores: 决策函数值
        """
        if hasattr(self.model, 'decision_function'):
            scores = self.model.decision_function(X)
            # 对于One-Class SVM，score越小越异常，需要反转
            if self.method == 'one_class_svm':
                scores = -scores
        elif hasattr(self.model, 'score_samples'):
            scores = self.model.score_samples(X)
            # 对于LOF，score越小越异常，需要反转
            if self.method == 'lof':
                scores = -scores
        else:
            # Isolation Forest使用predict_proba或decision_function
            scores = -self.model.decision_function(X)
        
        return scores


def plot_confusion_matrices(results, test_labels, save_dir):
    """
    绘制所有模型的混淆矩阵
    
    Args:
        results: 所有模型的评估结果
        test_labels: 真实标签
        save_dir: 保存目录
    """
    n_models = len(results)
    fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 5))
    
    if n_models == 1:
        axes = [axes]
    
    for idx, (model_name, result) in enumerate(results.items()):
        cm = result['metrics']['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['正常', '患病'],
                   yticklabels=['正常', '患病'],
                   ax=axes[idx], cbar_kws={'label': '样本数'})
        axes[idx].set_xlabel('预测标签')
        axes[idx].set_ylabel('真实标签')
        axes[idx].set_title(f'{model_name}\n混淆矩阵')
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'confusion_matrices.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'\n混淆矩阵图已保存: {save_path}')
    plt.close()


def plot_roc_curves(results, test_labels, save_dir):
    """
    绘制所有模型的ROC曲线
    
    Args:
        results: 所有模型的评估结果
        test_labels: 真实标签
        save_dir: 保存目录
    """
    plt.figure(figsize=(8, 6))
    
    for model_name, result in results.items():
        try:
            scores = result['scores']
            fpr, tpr, _ = roc_curve(test_labels, scores)
            auc = result['metrics']['auc']
            plt.plot(fpr, tpr, linewidth=2, label=f'{model_name} (AUC = {auc:.4f})')
        except Exception as e:
            print(f'警告: {model_name} ROC曲线绘制失败: {e}')
    
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='随机分类器 (AUC = 0.5)')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('假阳性率 (False Positive Rate)')
    plt.ylabel('真阳性率 (True Positive Rate)')
    plt.title('ROC曲线对比')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    
    save_path = os.path.join(save_dir, 'roc_curves.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'ROC曲线图已保存: {save_path}')
    plt.close()


def plot_metrics_comparison(results, save_dir):
    """
    绘制所有模型的性能指标对比图
    
    Args:
        results: 所有模型的评估结果
        save_dir: 保存目录
    """
    model_names = list(results.keys())
    metrics_list = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    metric_labels = ['准确率', '精确率', '召回率', 'F1分数', 'ROC-AUC']
    
    # 提取指标数据
    metrics_data = {label: [results[name]['metrics'][metric] 
                           for name in model_names] 
                   for metric, label in zip(metrics_list, metric_labels)}
    
    # 绘制对比图
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    
    x = np.arange(len(model_names))
    width = 0.6
    colors = plt.cm.Set3(np.linspace(0, 1, len(model_names)))
    
    for idx, (metric_name, metric_values) in enumerate(metrics_data.items()):
        if idx < len(axes):
            bars = axes[idx].bar(x, metric_values, width, color=colors, alpha=0.8)
            axes[idx].set_ylabel('得分')
            axes[idx].set_title(f'{metric_name}对比')
            axes[idx].set_xticks(x)
            axes[idx].set_xticklabels([name.split()[0] if len(name) > 15 else name 
                                      for name in model_names], rotation=45, ha='right')
            axes[idx].set_ylim([0, 1.05])
            axes[idx].grid(True, alpha=0.3, axis='y')
            
            # 添加数值标注
            for bar, val in zip(bars, metric_values):
                height = bar.get_height()
                axes[idx].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                              f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    
    # 隐藏多余的子图
    if len(metrics_data) < len(axes):
        for idx in range(len(metrics_data), len(axes)):
            axes[idx].axis('off')
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'metrics_comparison.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'性能指标对比图已保存: {save_path}')
    plt.close()


def plot_data_distribution(train_data, test_data, test_labels, save_dir):
    """
    使用PCA降维可视化数据分布
    
    Args:
        train_data: 训练集数据
        test_data: 测试集数据
        test_labels: 测试集标签
        save_dir: 保存目录
    """
    # 合并数据进行PCA
    all_data = np.vstack([train_data, test_data])
    pca = PCA(n_components=2, random_state=42)
    all_data_pca = pca.fit_transform(all_data)
    
    # 分离训练集和测试集
    train_pca = all_data_pca[:len(train_data)]
    test_pca = all_data_pca[len(train_data):]
    
    # 绘制散点图
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # 左图：训练集（都是正常样本）
    axes[0].scatter(train_pca[:, 0], train_pca[:, 1], 
                   c='blue', alpha=0.6, s=20, label='训练集（正常）')
    axes[0].set_xlabel(f'第一主成分 (解释方差: {pca.explained_variance_ratio_[0]:.2%})')
    axes[0].set_ylabel(f'第二主成分 (解释方差: {pca.explained_variance_ratio_[1]:.2%})')
    axes[0].set_title('训练集数据分布 (PCA降维)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 右图：测试集（正常vs患病）
    normal_mask = test_labels == 0
    disease_mask = test_labels == 1
    axes[1].scatter(test_pca[normal_mask, 0], test_pca[normal_mask, 1],
                   c='green', alpha=0.6, s=20, label='测试集（正常）')
    axes[1].scatter(test_pca[disease_mask, 0], test_pca[disease_mask, 1],
                   c='red', alpha=0.6, s=20, label='测试集（患病）')
    axes[1].set_xlabel(f'第一主成分 (解释方差: {pca.explained_variance_ratio_[0]:.2%})')
    axes[1].set_ylabel(f'第二主成分 (解释方差: {pca.explained_variance_ratio_[1]:.2%})')
    axes[1].set_title('测试集数据分布 (PCA降维)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'data_distribution.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'数据分布图已保存: {save_path}')
    plt.close()


def evaluate_model(y_true, y_pred, y_scores=None, model_name=""):
    """
    评估模型性能
    
    Args:
        y_true: 真实标签
        y_pred: 预测标签
        y_scores: 预测分数（用于计算ROC-AUC）
        model_name: 模型名称
    
    Returns:
        metrics: 评估指标字典
    """
    print(f"\n{'='*60}")
    print(f"{model_name} 模型评估结果")
    print(f"{'='*60}")
    
    # 基本指标
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    print(f"准确率 (Accuracy): {accuracy:.4f}")
    print(f"精确率 (Precision): {precision:.4f}")
    print(f"召回率 (Recall): {recall:.4f}")
    print(f"F1分数 (F1-Score): {f1:.4f}")
    
    # 混淆矩阵
    cm = confusion_matrix(y_true, y_pred)
    print(f"\n混淆矩阵:")
    print(f"                预测")
    print(f"             正常  患病")
    print(f"实际  正常  {cm[0][0]:4d}  {cm[0][1]:4d}")
    print(f"      患病  {cm[1][0]:4d}  {cm[1][1]:4d}")
    
    # ROC-AUC（如果有分数）
    if y_scores is not None:
        try:
            auc = roc_auc_score(y_true, y_scores)
            print(f"ROC-AUC: {auc:.4f}")
        except ValueError:
            print(f"ROC-AUC: 无法计算（可能所有预测都相同）")
            auc = 0.0
    else:
        auc = 0.0
    
    print(f"{'='*60}\n")
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'confusion_matrix': cm
    }
    
    return metrics


def main():
    """主函数"""
    # 数据路径
    data_dir = os.path.join(os.path.dirname(__file__), 'thyroid')
    train_path = os.path.join(data_dir, 'train-set.csv')
    test_path = os.path.join(data_dir, 'test-set.csv')
    
    # 加载数据
    train_data, test_data, test_labels = load_data(train_path, test_path)
    
    # 数据预处理
    train_scaled, test_scaled, scaler = preprocess_data(train_data, test_data)
    
    # 定义要训练的模型
    models_config = [
        {
            'name': 'Isolation Forest',
            'method': 'isolation_forest',
            'params': {
                'contamination': 0.1,  # 估计异常样本比例为10%
                'n_estimators': 100,
                'max_samples': 'auto',
                'random_state': 42
            }
        },
        {
            'name': 'Local Outlier Factor (LOF)',
            'method': 'lof',
            'params': {
                'n_neighbors': 20,  # 邻居数量
                'contamination': 0.1  # 估计异常样本比例
            }
        },
        {
            'name': 'One-Class SVM',
            'method': 'one_class_svm',
            'params': {
                'nu': 0.1,  # 异常样本比例上限
                'kernel': 'rbf',
                'gamma': 'scale'
            }
        }
    ]
    
    # 训练和评估所有模型
    results = {}
    
    for model_config in models_config:
        model_name = model_config['name']
        method = model_config['method']
        params = model_config['params']
        
        # 创建模型
        detector = AnomalyDetector(method=method, **params)
        
        # 训练模型
        detector.fit(train_scaled)
        
        # 预测
        predictions = detector.predict(test_scaled)
        
        # 获取预测分数（用于ROC-AUC计算）
        scores = detector.decision_function(test_scaled)
        
        # 评估模型
        metrics = evaluate_model(
            test_labels, 
            predictions, 
            scores, 
            model_name=model_name
        )
        
        results[model_name] = {
            'metrics': metrics,
            'predictions': predictions,
            'scores': scores
        }
    
    # 汇总结果
    print("\n" + "="*60)
    print("所有模型性能汇总")
    print("="*60)
    print(f"{'模型':<25} {'准确率':<10} {'精确率':<10} {'召回率':<10} {'F1分数':<10} {'ROC-AUC':<10}")
    print("-"*60)
    
    best_model = None
    best_f1 = 0
    
    for model_name, result in results.items():
        m = result['metrics']
        print(f"{model_name:<25} {m['accuracy']:<10.4f} {m['precision']:<10.4f} "
              f"{m['recall']:<10.4f} {m['f1']:<10.4f} {m['auc']:<10.4f}")
        
        if m['f1'] > best_f1:
            best_f1 = m['f1']
            best_model = model_name
    
    print("="*60)
    print(f"\n最佳模型 (基于F1分数): {best_model} (F1 = {best_f1:.4f})")
    
    # 创建可视化输出目录
    vis_dir = os.path.join(os.path.dirname(__file__), 'visualizations')
    os.makedirs(vis_dir, exist_ok=True)
    
    # 生成可视化图表
    print("\n" + "="*60)
    print("正在生成可视化图表...")
    print("="*60)
    
    try:
        plot_confusion_matrices(results, test_labels, vis_dir)
        plot_roc_curves(results, test_labels, vis_dir)
        plot_metrics_comparison(results, vis_dir)
        plot_data_distribution(train_scaled, test_scaled, test_labels, vis_dir)
    except Exception as e:
        print(f'警告: 可视化生成过程中出现错误: {e}')
    
    # 保存结果到JSON文件
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_dict = {
        'timestamp': timestamp,
        'best_model': best_model,
        'best_f1': float(best_f1),
        'models': {}
    }
    
    for model_name, result in results.items():
        results_dict['models'][model_name] = {
            'metrics': {
                'accuracy': float(result['metrics']['accuracy']),
                'precision': float(result['metrics']['precision']),
                'recall': float(result['metrics']['recall']),
                'f1': float(result['metrics']['f1']),
                'auc': float(result['metrics']['auc'])
            },
            'confusion_matrix': result['metrics']['confusion_matrix'].tolist()
        }
    
    results_path = os.path.join(vis_dir, f'results_{timestamp}.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results_dict, f, indent=2, ensure_ascii=False)
    print(f'\n结果已保存到: {results_path}')
    
    return results


if __name__ == '__main__':
    results = main()
