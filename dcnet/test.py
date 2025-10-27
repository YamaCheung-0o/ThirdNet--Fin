# test/test.py
import torch
import torch.nn as nn
import numpy as np
import argparse
import os
import sys
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, roc_auc_score, cohen_kappa_score
from tqdm import tqdm

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from models.dcnet import DCNet
from data.dataDeal import ODIRDataset, get_test_transforms
from train.train import calculate_metrics


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='Test DCNet model on ODIR-2019 dataset')
    
    parser.add_argument('--image_dir', type=str, required=True,
                        help='图像目录路径')
    parser.add_argument('--label_file', type=str, required=True,
                        help='标签文件路径（Excel）')
    parser.add_argument('--model_weights', type=str, required=True,
                        help='模型权重文件路径')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='批大小')
    parser.add_argument('--num_classes', type=int, default=8,
                        help='分类数量')
    parser.add_argument('--backbone', type=str, default='resnet50',
                        choices=['resnet18', 'resnet34', 'resnet50'],
                        help='主干网络类型')
    parser.add_argument('--gpu', type=int, default=0,
                        help='使用的GPU编号 (-1表示使用CPU)')
    parser.add_argument('--save_predictions', type=str, default=None,
                        help='保存预测结果的文件路径')
    
    return parser.parse_args()


def test_model(model, test_loader, device):
    """
    在测试集上评估模型
    """
    model.eval()
    all_outputs = []
    all_targets = []
    all_probs = []
    
    print("开始测试模型...")
    test_pbar = tqdm(test_loader, desc='Testing', unit='batch')
    
    with torch.no_grad():
        for left_eye, right_eye, labels in test_pbar:
            left_eye, right_eye, labels = left_eye.to(device), right_eye.to(device), labels.to(device)
            
            outputs = model(left_eye, right_eye)
            probs = torch.sigmoid(outputs)
            
            all_outputs.append(outputs)
            all_targets.append(labels)
            all_probs.append(probs)
    
    test_pbar.close()
    
    all_outputs = torch.cat(all_outputs)
    all_targets = torch.cat(all_targets)
    all_probs = torch.cat(all_probs)
    
    metrics = calculate_metrics(all_outputs, all_targets)
    
    return metrics, all_outputs, all_targets, all_probs


def save_predictions(outputs, targets, probs, save_path):
    """
    保存预测结果到文件
    """
    results = {
        'outputs': outputs.cpu().numpy(),
        'targets': targets.cpu().numpy(),
        'probabilities': probs.cpu().numpy()
    }
    
    np.savez(save_path, **results)
    print(f"预测结果已保存到: {save_path}")


def main():
    args = parse_args()
    
    # 设置设备
    if args.gpu >= 0 and torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu}')
        print(f"使用GPU: {args.gpu}")
    else:
        device = torch.device('cpu')
        print("使用CPU")
    
    # 创建模型
    print(f"正在创建 {args.backbone} 模型...")
    model = DCNet(backbone=args.backbone, num_classes=args.num_classes).to(device)
    
    # 加载模型权重
    if os.path.exists(args.model_weights):
        model.load_state_dict(torch.load(args.model_weights, map_location=device))
        print(f"成功加载模型权重: {args.model_weights}")
    else:
        print(f"错误: 找不到模型权重文件 {args.model_weights}")
        return
    
    # 准备测试数据
    print("准备测试数据...")
    test_transform = get_test_transforms(img_size=448)
    test_dataset = ODIRDataset(
        excel_file=args.label_file,
        image_dir=args.image_dir,
        transform=test_transform,
        mode='test'
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=4
    )
    
    print(f"测试数据集大小: {len(test_dataset)}")
    
    # 测试模型
    metrics, outputs, targets, probs = test_model(model, test_loader, device)
    
    # 输出结果
    print("\n===== 测试结果 =====")
    print(f"Kappa分数: {metrics['kappa']:.4f}")
    print(f"F1分数: {metrics['f1']:.4f}")
    print(f"AUC分数: {metrics['auc']:.4f}")
    print(f"AVG分数: {metrics['avg']:.4f}")
    
    # 保存预测结果
    if args.save_predictions:
        save_predictions(outputs, targets, probs, args.save_predictions)


if __name__ == '__main__':
    main()