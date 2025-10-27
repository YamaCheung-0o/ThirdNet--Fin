"""
DCNet 模型主程序入口
用于训练和测试DCNet模型
"""

import argparse
import os
import sys
import torch
import yaml

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from train.train import train_with_k_fold_validation
from models.dcnet import DCNet


def load_config(config_path):
    """
    加载YAML配置文件
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def main():
    parser = argparse.ArgumentParser(description='DCNet for ODIR-2019')
    
    # 基本参数
    parser.add_argument('--config', type=str, default='ThirdNet/dcnet/config.yaml',
                        help='配置文件路径')
    parser.add_argument('--image_dir', type=str, default=None,
                        help='图像目录路径')
    parser.add_argument('--label_file', type=str, default=None,
                        help='标签文件路径（Excel）')
    parser.add_argument('--model_save_dir', type=str, default=None,
                        help='模型保存目录')
    parser.add_argument('--backbone', type=str, default=None,
                        choices=['resnet18', 'resnet34', 'resnet50'],
                        help='主干网络类型')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=None,
                        help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='批大小')
    parser.add_argument('--learning_rate', type=float, default=None,
                        help='初始学习率')
    parser.add_argument('--num_classes', type=int, default=None,
                        help='分类数量')
    parser.add_argument('--k_folds', type=int, default=5,
                        help='K折交叉验证的折数，如果不指定则不使用交叉验证')
    
    # 系统参数
    parser.add_argument('--gpu', type=int, default=None,
                        help='使用的GPU编号 (-1表示使用CPU)')
    
    args = parser.parse_args()
    
    # 加载配置文件
    config = load_config(args.config)
    
    # 命令行参数优先级高于配置文件
    # 数据集配置
    image_dir = args.image_dir if args.image_dir is not None else config['dataset']['image_dir']
    label_file = args.label_file if args.label_file is not None else config['dataset']['label_file']
    
    # 模型配置
    backbone = args.backbone if args.backbone is not None else config['model']['backbone']
    num_classes = args.num_classes if args.num_classes is not None else config['model']['num_classes']
    pretrained = config['model']['pretrained']
    
    # 训练配置
    epochs = args.epochs if args.epochs is not None else config['training']['epochs']
    batch_size = args.batch_size if args.batch_size is not None else config['training']['batch_size']
    learning_rate = args.learning_rate if args.learning_rate is not None else config['training']['learning_rate']
    power = config['training']['power']
    momentum = config['training']['momentum']
    weight_decay = config['training']['weight_decay']
    
    # 交叉验证配置
    k_folds = args.k_folds if args.k_folds is not None else None
    
    # 系统配置
    model_save_dir = args.model_save_dir if args.model_save_dir is not None else config['system']['model_save_dir']
    gpu = args.gpu if args.gpu is not None else config['system']['gpu']
    seed = config['system']['seed']
    
    # 创建模型保存目录
    os.makedirs(model_save_dir, exist_ok=True)
    
    # 设置随机种子
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    
    # 设置设备
    if gpu >= 0 and torch.cuda.is_available():
        device = torch.device(f'cuda:{gpu}')
        print(f"Using GPU: {gpu}")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    
    print("Starting DCNet training...")
    print(f"Configuration:")
    print(f"  Image directory: {image_dir}")
    print(f"  Label file: {label_file}")
    print(f"  Backbone: {backbone}")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Number of classes: {num_classes}")
    if k_folds is not None:
        print(f"  Using {k_folds}-fold cross validation")
    
    # 开始训练
    model_save_path = os.path.join(model_save_dir, f'dcnet_{backbone}.pth')
    train_with_k_fold_validation(
        excel_file=label_file,
        image_dir=image_dir,
        model_save_path=model_save_path,
        num_epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        k_folds=k_folds,
        device=device
    )


if __name__ == '__main__':
    main()