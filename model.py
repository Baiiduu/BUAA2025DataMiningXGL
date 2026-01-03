"""
图像异常检测模型定义
使用预训练的ResNet作为backbone
"""
import torch
import torch.nn as nn
import torchvision.models as models


class AnomalyDetectionModel(nn.Module):
    """基于ResNet的图像异常检测模型"""
    
    def __init__(self, num_classes=2, backbone='resnet50', pretrained=True):
        """
        Args:
            num_classes: 分类数量 (2: good/bad)
            backbone: 使用的backbone模型 ('resnet18', 'resnet34', 'resnet50', 'resnet101')
            pretrained: 是否使用预训练权重
        """
        super(AnomalyDetectionModel, self).__init__()
        
        # 加载预训练的ResNet模型
        if backbone == 'resnet18':
            self.backbone = models.resnet18(pretrained=pretrained)
            num_features = 512
        elif backbone == 'resnet34':
            self.backbone = models.resnet34(pretrained=pretrained)
            num_features = 512
        elif backbone == 'resnet50':
            self.backbone = models.resnet50(pretrained=pretrained)
            num_features = 2048
        elif backbone == 'resnet101':
            self.backbone = models.resnet101(pretrained=pretrained)
            num_features = 2048
        else:
            raise ValueError(f"不支持的backbone: {backbone}")
        
        # 替换最后的全连接层
        self.backbone.fc = nn.Identity()
        
        # 添加分类头
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        # 提取特征
        features = self.backbone(x)
        # 分类
        output = self.classifier(features)
        return output


def create_model(model_name='resnet50', num_classes=2, pretrained=True, device='cuda'):
    """
    创建模型实例
    
    Args:
        model_name: 模型名称
        num_classes: 分类数量
        pretrained: 是否使用预训练权重
        device: 设备
    
    Returns:
        model: 模型实例
    """
    model = AnomalyDetectionModel(
        num_classes=num_classes,
        backbone=model_name,
        pretrained=pretrained
    )
    
    model = model.to(device)
    return model


