import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

class SpatialCorrelationModule(nn.Module):
    """
    空间相关模块 (Spatial Correlation Module, SCM)
    这是模型的核心创新点
    """
    def __init__(self, in_channels):
        super(SpatialCorrelationModule, self).__init__()
        # 特征变换：将输入特征图变换为查询（Query）、键（Key）和值（Value）特征
        #nn.Conv2d类将输入的二维特征图通过卷积操作转换为新的特征图，参数1是进去的通道数，参数2是输出的通道数，
        # kernel_size=1表示使用1x1卷积核
        self.query_conv = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        #value特征通道数较多以丰富信息
        self.value_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        #0维张量，用于调整融合特征的权重
        self.gamma = nn.Parameter(torch.zeros(1))
        
    def forward(self, x_left, x_right):
        """
        计算左右眼之间的相关性并融合特征
        x_left: 左眼特征图
        x_right: 右眼特征图
        """
        batch_size, channels, height, width = x_left.size()
        
        # 特征变换
        query_left = self.query_conv(x_left).view(batch_size, -1, height * width).permute(0, 2, 1)
        query_right = self.query_conv(x_right).view(batch_size, -1, height * width).permute(0, 2, 1)
        
        key_left = self.key_conv(x_left).view(batch_size, -1, height * width)
        key_right = self.key_conv(x_right).view(batch_size, -1, height * width)
        
        value_left = self.value_conv(x_left).view(batch_size, -1, height * width).permute(0, 2, 1)
        value_right = self.value_conv(x_right).view(batch_size, -1, height * width).permute(0, 2, 1)
        
        # 计算相关性权重
        # 左眼到右眼的相关性
        correlation_l2r = F.softmax(torch.bmm(query_left, key_right), dim=-1)
        # 右眼到左眼的相关性
        correlation_r2l = F.softmax(torch.bmm(query_right, key_left), dim=-1)
        
        # 特征更新与融合
        updated_left = torch.bmm(correlation_l2r, value_right).permute(0, 2, 1).view(batch_size, channels, height, width)
        updated_right = torch.bmm(correlation_r2l, value_left).permute(0, 2, 1).view(batch_size, channels, height, width)
        
        # 将原始特征与更新后的特征进行拼接
        enhanced_left = torch.cat([x_left, updated_left], dim=1)
        enhanced_right = torch.cat([x_right, updated_right], dim=1)
        
        return enhanced_left, enhanced_right


class DCNetClassifier(nn.Module):
    """
    分类器模块
    """
    def __init__(self, in_features, num_classes=8):
        super(DCNetClassifier, self).__init__()
        # 全连接层：包含两个全连接层的小型网络
        self.fc1 = nn.Linear(in_features, 512)
        self.fc2 = nn.Linear(512, num_classes)
        #激活函数max(0，x)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        
    def forward(self, x):
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


class DCNet(nn.Module):
    """
    DCNet模型主类
    由三个核心模块构成：主干网络、空间相关模块和分类器
    """
    def __init__(self, backbone='resnet50', num_classes=8):
        super(DCNet, self).__init__()
        
        # 1. 主干网络 (Backbone CNN)
        if backbone == 'resnet18':
            resnet = models.resnet18(pretrained=True)
            backbone_channels = 512
        elif backbone == 'resnet34':
            resnet = models.resnet34(pretrained=True)
            backbone_channels = 512
        elif backbone == 'resnet50':
            resnet = models.resnet50(pretrained=True)
            backbone_channels = 2048
        else:
            raise ValueError("Unsupported backbone: {}".format(backbone))
        
        # 移除最后的全连接层
        self.backbone_left = nn.Sequential(*list(resnet.children())[:-2])
        self.backbone_right = nn.Sequential(*list(resnet.children())[:-2])
        
        # 2. 空间相关模块 (Spatial Correlation Module)
        self.scm = SpatialCorrelationModule(backbone_channels)
        
        # 3. 分类器 (Classifier)
        # 原始特征和增强特征拼接后通道数翻倍
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = DCNetClassifier(backbone_channels * 2 * 2, num_classes)  # *2*2 因为左右眼拼接
        
    def forward(self, left_eye, right_eye):
        """
        前向传播
        left_eye: 左眼图像
        right_eye: 右眼图像
        """
        # 主干网络处理左右眼图像
        features_left = self.backbone_left(left_eye)
        features_right = self.backbone_right(right_eye)
        
        # 空间相关模块处理
        enhanced_left, enhanced_right = self.scm(features_left, features_right)
        
        # 全局平均池化(-1是自动计算通道数)
        pooled_left = self.global_avg_pool(enhanced_left).view(enhanced_left.size(0), -1)
        pooled_right = self.global_avg_pool(enhanced_right).view(enhanced_right.size(0), -1)
        
        # 特征聚合：将左右眼特征拼接
        combined_features = torch.cat([pooled_left, pooled_right], dim=1)
        
        # 分类器
        output = self.classifier(combined_features)
        
        return output

# if __name__ == "__main__":
#     # 设置设备
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print(f"Using device: {device}")
    
#     # 创建DCNet模型实例
#     model = DCNet(backbone='resnet50', num_classes=8).to(device)
#     model.eval()  # 设置为评估模式
    
#     # 随机生成测试数据
#     # 假设输入图像大小为 448x448
#     batch_size = 2
#     channels = 3
#     height = 448
#     width = 448
    
#     # 随机生成左右眼图像
#     left_eye = torch.randn(batch_size, channels, height, width).to(device)
#     right_eye = torch.randn(batch_size, channels, height, width).to(device)
    
#     print(f"Input left eye shape: {left_eye.shape}")
#     print(f"Input right eye shape: {right_eye.shape}")
    
#     # 执行前向传播
#     with torch.no_grad():
#         output = model(left_eye, right_eye)
    
#     print(f"Output shape: {output.shape}")
#     print(f"Output values: {output}")
    
#     # 应用sigmoid获取概率
#     probabilities = torch.sigmoid(output)
#     print(f"Probabilities: {probabilities}")