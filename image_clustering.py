import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import Model
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score, 
                             silhouette_score, homogeneity_score, completeness_score, v_measure_score)
import shutil
from pathlib import Path

# 配置参数
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
OUTPUT_DIR = os.path.join(BASE_DIR, 'clustered_images')
N_CLUSTERS = 6 
IMG_SIZE = (224, 224)

def load_model():
    # 加载预训练的 ResNet50 模型，不包括顶层分类层
    base_model = ResNet50(weights='imagenet', include_top=False, pooling='avg')
    return base_model

def extract_features(model, img_path):
    try:
        img = image.load_img(img_path, target_size=IMG_SIZE)
        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        x = preprocess_input(x)
        features = model.predict(x)
        return features.flatten()
    except Exception as e:
        print(f"Error processing {img_path}: {e}")
        return None

def main():
    # 1. 准备数据
    if not os.path.exists(DATASET_DIR):
        print(f"Dataset directory '{DATASET_DIR}' not found.")
        return

    image_files = [f for f in os.listdir(DATASET_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    image_files.sort()
 
    if not image_files:
        print("No images found in dataset directory.")
        return

    print(f"Found {len(image_files)} images.")

    # 2. 加载模型
    print("Loading ResNet50 model...")
    model = load_model()

    # 3. 提取特征
    print("Extracting features...")
    features = []
    valid_images = []
 
    for img_file in image_files:
        img_path = os.path.join(DATASET_DIR, img_file)
        feat = extract_features(model, img_path)
        if feat is not None:
            features.append(feat)
            valid_images.append(img_file)
 
        if len(features) % 50 == 0:
            print(f"Processed {len(features)} images...")

    features = np.array(features)
    print(f"Extracted features shape: {features.shape}")

    # 4. 降维 (可选，但有助于聚类效果)
    print("Reducing dimensions with PCA...")
    pca = PCA(n_components=0.95, random_state=42) # 保留 95% 的方差
    features_pca = pca.fit_transform(features)
    print(f"PCA features shape: {features_pca.shape}")

    # 5. K-Means 聚类
    print(f"Clustering into {N_CLUSTERS} clusters...")
    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
    kmeans.fit(features_pca)
    labels = kmeans.labels_

    # --- 评估与映射 ---
    possible_paths = [
        os.path.join(BASE_DIR, 'cluster_labels.json'),
        os.path.join(os.getcwd(), 'cluster_labels.json'),
        'cluster_labels.json'
    ]
    ground_truth_file = None

    for path in possible_paths:
        if os.path.exists(path):
            ground_truth_file = path
            break
    
    cluster_to_label_map = {}
    found_ground_truth = False

    if ground_truth_file:
        print(f"Found ground truth file: {ground_truth_file}")
        found_ground_truth = True
        with open(ground_truth_file, 'r') as f:
            true_labels_dict = json.load(f)
 
        correct_predictions = 0
        total_samples = 0
 
        print("\nMapping clusters to true labels:")
        for i in range(N_CLUSTERS):
            # 获取该簇中所有图像的索引
            cluster_indices = np.where(labels == i)[0]
            if len(cluster_indices) == 0:
                cluster_to_label_map[i] = f"cluster_{i}"
                continue
 
            # 获取这些图像的真实标签
            cluster_true_labels = []
            for idx in cluster_indices:
                img_name = valid_images[idx]
                if img_name in true_labels_dict:
                    cluster_true_labels.append(true_labels_dict[img_name])
 
            if not cluster_true_labels:
                cluster_to_label_map[i] = f"cluster_{i}"
                continue

            # 找到最频繁的标签作为该簇的预测标签
            most_common_label, count = Counter(cluster_true_labels).most_common(1)[0]
            cluster_to_label_map[i] = most_common_label
            print(f" Cluster {i} -> {most_common_label} (matches {count}/{len(cluster_true_labels)} images)")
 
            # 计算准确率贡献
            correct_predictions += count
            total_samples += len(cluster_true_labels)

        accuracy = correct_predictions / total_samples if total_samples > 0 else 0
        print(f"\nEstimated Clustering Accuracy: {accuracy:.2%}")

        # --- 更多评估指标 ---
        print("\n--- Detailed Evaluation Metrics ---")
        
        # 构建用于评估的真实标签列表
        true_labels_list = []
        pred_labels_list = []
        
        for img, label in zip(valid_images, labels):
            if img in true_labels_dict:
                true_labels_list.append(true_labels_dict[img])
                pred_labels_list.append(label)
        
        if true_labels_list:
            # 1. Adjusted Rand Index (ARI)
            ari = adjusted_rand_score(true_labels_list, pred_labels_list)
            print(f"Adjusted Rand Index (ARI): {ari:.4f}")
            
            # 2. Normalized Mutual Information (NMI)
            nmi = normalized_mutual_info_score(true_labels_list, pred_labels_list)
            print(f"Normalized Mutual Information (NMI): {nmi:.4f}")
            
            # 3. Homogeneity, Completeness, V-measure
            homogeneity = homogeneity_score(true_labels_list, pred_labels_list)
            completeness = completeness_score(true_labels_list, pred_labels_list)
            v_measure = v_measure_score(true_labels_list, pred_labels_list)
            
            print(f"Homogeneity: {homogeneity:.4f}")
            print(f"Completeness: {completeness:.4f}")
            print(f"V-Measure: {v_measure:.4f}")
    else:
        print(f"Warning: cluster_labels.json not found. Cannot calculate accuracy.")
        print(f"Tried paths: {possible_paths}")
        # 如果没有真实标签，使用默认的簇名称
        cluster_to_label_map = {i: f"cluster_{i}" for i in range(N_CLUSTERS)}

    # --- 无监督指标 ---
    print("\n--- Unsupervised Metric ---")
    sil_score = silhouette_score(features_pca, labels)
    print(f"Silhouette Score: {sil_score:.4f}")

    # --- 可视化 ---
    print("Generating visualization...")
    plt.figure(figsize=(14, 10))
    sns.set_style("whitegrid")

    # 使用 PCA 的前两个主成分进行绘图
    # 注意：features_pca 已经包含了所有样本的降维特征
    
    # 创建一个颜色调色板
    palette = sns.color_palette("hsv", N_CLUSTERS)
    
    for i in range(N_CLUSTERS):
        # 获取属于当前簇的点的索引
        indices = np.where(labels == i)
        
        # 获取对应的 PCA 坐标
        cluster_points = features_pca[indices]
        
        # 获取该簇的标签名称
        label_name = cluster_to_label_map[i]
        
        # 绘制散点
        plt.scatter(cluster_points[:, 0], cluster_points[:, 1], 
                    label=f"{label_name} (Cluster {i})",
                    alpha=0.7, s=50, color=palette[i])

    # 构建指标文本
    metrics_text = f"Silhouette Score: {sil_score:.4f}\n"
    if found_ground_truth:
        metrics_text += f"Accuracy: {accuracy:.2%}\n"
        # 检查变量是否存在 (因为它们是在 if 块中定义的)
        if 'ari' in locals(): metrics_text += f"ARI: {ari:.4f}\n"
        if 'nmi' in locals(): metrics_text += f"NMI: {nmi:.4f}\n"
        if 'v_measure' in locals(): metrics_text += f"V-Measure: {v_measure:.4f}"

    # 在图中添加文本框
    plt.text(0.02, 0.02, metrics_text, transform=plt.gca().transAxes,
             fontsize=12, verticalalignment='bottom', horizontalalignment='left',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

    plt.title(f'Image Clustering Visualization (PCA)', fontsize=16)
    plt.xlabel('Principal Component 1', fontsize=12)
    plt.ylabel('Principal Component 2', fontsize=12)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
    plt.tight_layout()
    
    # 保存图片
    viz_path = os.path.join(BASE_DIR, 'clustering_visualization.png')
    plt.savefig(viz_path, dpi=300, bbox_inches='tight')
    print(f"Visualization saved to '{viz_path}'.")
    plt.close()

    # 6. 保存结果
    print("Saving results...")
    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR)

    # 创建目录
    for i in range(N_CLUSTERS):
        if found_ground_truth:
            # 使用真实标签名称
            folder_name = f"{cluster_to_label_map[i]}_cluster{i}"
        else:
            # 没有真实标签时使用默认名称
            folder_name = f"cluster_{i}"
        os.makedirs(os.path.join(OUTPUT_DIR, folder_name), exist_ok=True)

    # 复制文件并生成 JSON
    labels_dict = {}
    for img_file, label_idx in zip(valid_images, labels):
        predicted_label = cluster_to_label_map[label_idx]
        labels_dict[img_file] = predicted_label
 
        src_path = os.path.join(DATASET_DIR, img_file)
        if found_ground_truth:
            folder_name = f"{predicted_label}_cluster{label_idx}"
        else:
            folder_name = f"cluster_{label_idx}"
        dst_path = os.path.join(OUTPUT_DIR, folder_name, img_file)
        shutil.copy(src_path, dst_path)

    # Save labels to JSON
    with open('generated_cluster_labels.json', 'w') as f:
        json.dump(labels_dict, f, indent=4)
    print(f"Labels saved to 'generated_cluster_labels.json'.")

    print(f"Clustering complete! Results saved in '{OUTPUT_DIR}'.")

if __name__ == "__main__":
    main()