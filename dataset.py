"""
图像异常检测数据集加载器
"""
import os
import json
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms


class AnomalyDataset(Dataset):
    """训练数据集 - 从train文件夹加载good和bad图像"""
    
    def __init__(self, data_root, category, transform=None):
        """
        Args:
            data_root: 数据根目录 (Image_Anomaly_Detection)
            category: 类别名称 ('hazelnut' 或 'zipper')
            transform: 图像变换
        """
        self.data_root = data_root
        self.category = category
        self.transform = transform
        
        # 构建数据路径
        self.good_dir = os.path.join(data_root, category, 'train', 'good')
        self.bad_dir = os.path.join(data_root, category, 'train', 'bad')
        
        # 加载图像路径和标签
        self.image_paths = []
        self.labels = []
        
        # 加载good图像 (标签: 0)
        if os.path.exists(self.good_dir):
            good_images = [os.path.join(self.good_dir, f) 
                          for f in os.listdir(self.good_dir) 
                          if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            self.image_paths.extend(good_images)
            self.labels.extend([0] * len(good_images))
        
        # 加载bad图像 (标签: 1)
        if os.path.exists(self.bad_dir):
            bad_images = [os.path.join(self.bad_dir, f) 
                         for f in os.listdir(self.bad_dir) 
                         if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            self.image_paths.extend(bad_images)
            self.labels.extend([1] * len(bad_images))
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # 加载图像
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


class TestDataset(Dataset):
    """测试数据集 - 从test文件夹加载，标签从JSON文件读取"""
    
    def __init__(self, data_root, category, labels_json, transform=None):
        """
        Args:
            data_root: 数据根目录 (Image_Anomaly_Detection)
            category: 类别名称 ('hazelnut' 或 'zipper')
            labels_json: JSON标签文件的路径
            transform: 图像变换
        """
        self.data_root = data_root
        self.category = category
        self.transform = transform
        
        # 加载标签文件
        with open(labels_json, 'r', encoding='utf-8') as f:
            self.labels_dict = json.load(f)
        
        # 构建测试图像目录
        test_dir = os.path.join(data_root, category, 'test')
        
        # 加载测试图像路径和标签
        self.image_paths = []
        self.labels = []
        
        if os.path.exists(test_dir):
            test_images = sorted([f for f in os.listdir(test_dir) 
                                 if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
            
            for img_name in test_images:
                img_path = os.path.join(test_dir, img_name)
                # 从JSON中获取标签
                json_key = f"{category}/test/{img_name}"
                
                if json_key in self.labels_dict:
                    label_str = self.labels_dict[json_key]['label']
                    # good -> 0, bad -> 1
                    label = 0 if label_str == 'good' else 1
                    self.image_paths.append(img_path)
                    self.labels.append(label)
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # 加载图像
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


def get_data_loaders(data_root, category, labels_json, batch_size=32, num_workers=4, image_size=224):
    """
    获取训练和测试数据加载器
    
    Args:
        data_root: 数据根目录
        category: 类别名称
        labels_json: JSON标签文件路径
        batch_size: 批次大小
        num_workers: 数据加载器工作进程数
        image_size: 图像尺寸
    
    Returns:
        train_loader: 训练数据加载器
        test_loader: 测试数据加载器
    """
    # 数据增强 - 训练集
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])  # ImageNet标准化
    ])
    
    # 测试集 - 只做标准化
    test_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    # 创建数据集
    train_dataset = AnomalyDataset(data_root, category, transform=train_transform)
    test_dataset = TestDataset(data_root, category, labels_json, transform=test_transform)
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, test_loader

