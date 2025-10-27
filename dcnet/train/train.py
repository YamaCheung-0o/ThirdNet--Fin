import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score, cohen_kappa_score
from models.dcnet import DCNet
import os
import yaml
from tqdm import tqdm
# 导入数据工具
from data.dataDeal import ODIRDataset, create_k_fold_data_loaders, get_train_transforms, get_test_transforms

class PolyOptimizer(torch.optim.SGD):
    """
    实现Poly学习率衰减策略的优化器
    """
    def __init__(self, params, lr=0.007, momentum=0.9, weight_decay=1e-4, power=0.9):
        super(PolyOptimizer, self).__init__(params, lr, momentum, weight_decay)
        self.power = power
        self.initial_lr = lr
    
    def poly_lr_step(self, epoch, total_epochs):
        """
        根据当前epoch更新学习率
        """
        lr = self.initial_lr * (1 - epoch / total_epochs) ** self.power
        for param_group in self.param_groups:
            param_group['lr'] = lr
        return lr


def multilabel_soft_margin_loss(outputs, targets):
    """
    多标签软间隔损失（Multi-label Soft Margin Loss）
    """
    return nn.functional.multilabel_soft_margin_loss(outputs, targets)

def calculate_multilabel_kappa(y_true, y_pred, num_classes):
    """计算多标签任务的Kappa系数"""
    kappa_scores = []
    
    # 为每个标签单独计算Kappa
    for i in range(num_classes):
        # 提取第i个标签的真实值和预测值
        true_single = y_true[:, i]
        pred_single = y_pred[:, i]
        
        # 计算该标签的Kappa
        kappa = cohen_kappa_score(true_single, pred_single)
        kappa_scores.append(kappa)
    
    # 返回平均Kappa和各个标签的Kappa
    return np.mean(kappa_scores), kappa_scores

def calculate_metrics(outputs, targets):
    """
    计算评估指标: Kappa分数, F1分数, AUC
    """
    # 应用sigmoid获取概率
    probs = torch.sigmoid(outputs).cpu().detach().numpy()
    preds = (probs > 0.5).astype(int)
    targets_np = targets.cpu().numpy()
    
    # 计算各项指标
    kappa,perclass_kappa = calculate_multilabel_kappa(targets_np, preds,8)
    
    # 处理多标签F1分数(用macro平等对待每个类别)
    f1 = f1_score(targets_np, preds, average='macro', zero_division=0)
    
    # AUC计算
    try:
        auc = roc_auc_score(targets_np, probs, average='macro')
    except ValueError:
        # 当只有一种标签值时，AUC无法计算
        auc = 0.0
    
    avg = (kappa + f1 + auc) / 3 if auc > 0 else (kappa + f1) / 2
    
    return {
        'kappa': kappa,
        'f1': f1,
        'auc': auc,
        'avg': avg
    }


def train_epoch(model, dataloader, optimizer, device, epoch, total_epochs):
    """
    训练一个epoch
    """
    model.train()
    total_loss = 0
    all_outputs = []
    all_targets = []
    
    # 更新学习率
    current_lr = optimizer.poly_lr_step(epoch, total_epochs)
    # 创建批次级别的进度条
    batch_pbar = tqdm(dataloader, desc=f'Epoch {epoch}/{total_epochs}', leave=False, unit='batch')
    
    for batch_idx, (left_eye, right_eye, labels) in enumerate(batch_pbar):
        left_eye, right_eye, labels = left_eye.to(device), right_eye.to(device), labels.to(device)
        #梯度清零
        optimizer.zero_grad()
        #前向传播
        outputs = model(left_eye, right_eye)
        #计算损失
        loss = multilabel_soft_margin_loss(outputs, labels.float())
        #反向传播和优化
        loss.backward()
        #参数更新
        optimizer.step()
        
        total_loss += loss.item()
        all_outputs.append(outputs)
        all_targets.append(labels)

        # 更新批次进度条
        batch_pbar.set_postfix({
            'Loss': f'{loss.item():.6f}',
            'LR': f'{current_lr:.6f}'
        })
        
        # if batch_idx % 10 == 0:
        #     print(f'Epoch: {epoch} [{batch_idx * len(left_eye)}/{len(dataloader.dataset)} '
        #           f'({100. * batch_idx / len(dataloader):.0f}%)]\tLoss: {loss.item():.6f}\tLR: {current_lr:.6f}')
    
    batch_pbar.close()
    avg_loss = total_loss / len(dataloader)
    all_outputs = torch.cat(all_outputs)
    all_targets = torch.cat(all_targets)
    
    metrics = calculate_metrics(all_outputs, all_targets)
    
    print(f'Epoch {epoch} - Average loss: {avg_loss:.4f}, Kappa: {metrics["kappa"]:.4f}, '
          f'F1: {metrics["f1"]:.4f}, AUC: {metrics["auc"]:.4f}, AVG: {metrics["avg"]:.4f}')
    
    return avg_loss, metrics


def validate(model, dataloader, device):
    """
    验证模型
    """
    model.eval()
    total_loss = 0
    all_outputs = []
    all_targets = []

    # 创建验证进度条
    val_pbar = tqdm(dataloader, desc=f'Validating Epoch', leave=False, unit='batch')
    
    with torch.no_grad():
        for left_eye, right_eye, labels in val_pbar:
            left_eye, right_eye, labels = left_eye.to(device), right_eye.to(device), labels.to(device)
            
            outputs = model(left_eye, right_eye)
            loss = multilabel_soft_margin_loss(outputs, labels.float())
            
            total_loss += loss.item()
            all_outputs.append(outputs)
            all_targets.append(labels)
    
    val_pbar.close()
    avg_loss = total_loss / len(dataloader)
    all_outputs = torch.cat(all_outputs)
    all_targets = torch.cat(all_targets)
    
    metrics = calculate_metrics(all_outputs, all_targets)
    
    print(f'Validation - Average loss: {avg_loss:.4f}, Kappa: {metrics["kappa"]:.4f}, '
          f'F1: {metrics["f1"]:.4f}, AUC: {metrics["auc"]:.4f}, AVG: {metrics["avg"]:.4f}')
    
    return avg_loss, metrics 

def train_with_k_fold_validation(excel_file, image_dir, model_save_path, num_epochs, batch_size, learning_rate, k_folds, device):
    """
    使用K折交叉验证进行训练
    """
    all_fold_metrics = []
    
    # 为每折创建数据加载器并训练模型
    for fold, train_loader, val_loader in create_k_fold_data_loaders(excel_file, image_dir, k_folds, batch_size):
        print(f"\n===== Training Fold {fold} =====")
        
        # 为每折创建新模型
        model = DCNet(backbone='resnet50', num_classes=8).to(device)
        
        # 创建优化器
        optimizer = PolyOptimizer(model.parameters(), lr=learning_rate, power=0.9)
        
        best_avg_metric = 0.0
        best_metrics = None

        # 使用tqdm创建epoch级别的进度条
        epoch_pbar = tqdm(range(1, num_epochs + 1), desc=f'Fold {fold} Epochs', unit='epoch')
        
        # 训练循环
        for epoch in epoch_pbar:
            # 训练一个epoch
            train_loss, train_metrics = train_epoch(model, train_loader, optimizer, device, epoch, num_epochs)
            val_loss, val_metrics = validate(model, val_loader, device)
            
            # 保存最佳模型
            if val_metrics['avg'] > best_avg_metric:
                best_avg_metric = val_metrics['avg']
                best_metrics = val_metrics
                # 为每折保存单独的模型
                fold_model_path = model_save_path.replace('.pth', f'_fold{fold}.pth')
                torch.save(model.state_dict(), fold_model_path)
                print(f"New best model for fold {fold} saved with AVG metric: {best_avg_metric:.4f}")
        
        epoch_pbar.close()
        all_fold_metrics.append(best_metrics)
        print(f"Best metrics for fold {fold}: Kappa: {best_metrics['kappa']:.4f}, "
              f"F1: {best_metrics['f1']:.4f}, AUC: {best_metrics['auc']:.4f}, AVG: {best_metrics['avg']:.4f}")
    
    # 计算所有折的平均指标
    avg_kappa = np.mean([m['kappa'] for m in all_fold_metrics])
    avg_f1 = np.mean([m['f1'] for m in all_fold_metrics])
    avg_auc = np.mean([m['auc'] for m in all_fold_metrics])
    avg_avg = np.mean([m['avg'] for m in all_fold_metrics])
    
    print("\n===== Cross-Validation Results =====")
    print(f"Average across {k_folds} folds:")
    print(f"  Kappa: {avg_kappa:.4f}")
    print(f"  F1: {avg_f1:.4f}")
    print(f"  AUC: {avg_auc:.4f}")
    print(f"  AVG: {avg_avg:.4f}")
    
    return all_fold_metrics
