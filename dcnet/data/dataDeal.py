import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import KFold


class ODIRDataset(Dataset):
    """
    ODIR-2019 数据集处理类
    """
    def __init__(self, excel_file, image_dir, transform=None, mode='train'):
        """
        初始化数据集
        Args:
            excel_file: 包含标签信息的Excel文件路径
            image_dir: 图像文件夹路径
            transform: 图像变换
            mode: 模式 ('train' 或 'test')
        """
        self.data_frame = pd.read_excel(excel_file)
        self.image_dir = image_dir
        self.transform = transform
        self.mode = mode
        
    def __len__(self):
        return len(self.data_frame)
    
    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
            
        # 获取左右眼图像路径
        left_image_name = self.data_frame.iloc[idx]["Left-Fundus"]  
        right_image_name = self.data_frame.iloc[idx]["Right-Fundus"]  
        
        left_img_path = os.path.join(self.image_dir, left_image_name)
        right_img_path = os.path.join(self.image_dir, right_image_name)
        
        # 加载图像
        left_image = Image.open(left_img_path).convert('RGB')
        right_image = Image.open(right_img_path).convert('RGB')
        
        # 获取标签
        labels = self.data_frame.iloc[idx, 7:15].values.astype(np.float32)
        labels = torch.from_numpy(labels)
        
        # 应用变换
        if self.transform:
            left_image = self.transform(left_image)
            right_image = self.transform(right_image)
            
        return left_image, right_image, labels


def get_train_transforms(img_size=448):
    """
    获取训练时的数据增强变换
    """
    return transforms.Compose([
        transforms.Resize((int(img_size * 1.1), int(img_size * 1.1))),
        transforms.RandomCrop((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def get_test_transforms(img_size=448):
    """
    获取测试时的数据变换
    """
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


# 自定义带变换的子集类
class TransformedSubset(Dataset):
        def __init__(self, subset, transform):
            self.subset = subset
            self.transform = transform
            
        def __len__(self):
            return len(self.subset)
            
        def __getitem__(self, idx):
            left_image, right_image, labels = self.subset[idx]
            if self.transform:
                left_image = self.transform(left_image)
                right_image = self.transform(right_image)
            return left_image, right_image, labels
def create_k_fold_data_loaders(excel_file, image_dir, k_folds=5, batch_size=16, img_size=448):
    """
    创建K折交叉验证数据加载器
    Args:
        excel_file: Excel文件路径
        image_dir: 图像文件夹路径
        k_folds: 折数，默认为5
        batch_size: 批次大小
        img_size: 图像尺寸
    Returns:
        generator: 返回一个生成器，每次产生(train_loader, val_loader)元组
    """
    # 定义数据变换
    train_transform = get_train_transforms(img_size)
    test_transform = get_test_transforms(img_size)
    
    # 创建完整数据集
    full_dataset = ODIRDataset(
        excel_file=excel_file,
        image_dir=image_dir,
        transform=None
    )
    
    # 获取数据集大小
    dataset_size = len(full_dataset)
    indices = np.arange(dataset_size)
    
    # 创建K折交叉验证分割器
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)
    
    # 对每一折生成训练和验证数据加载器
    for fold, (train_indices, val_indices) in enumerate(kf.split(indices)):
        print(f"Creating data loaders for fold {fold+1}/{k_folds}")
        
        # 创建训练集和验证集的子集
        train_subset = Subset(full_dataset, train_indices)
        val_subset = Subset(full_dataset, val_indices)
        
        # 应用适当的变换
        train_dataset = TransformedSubset(train_subset, train_transform)
        val_dataset = TransformedSubset(val_subset, test_transform)
        
        # 创建数据加载器
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
        
        yield fold+1, train_loader, val_loader