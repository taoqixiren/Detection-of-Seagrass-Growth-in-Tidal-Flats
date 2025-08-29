#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CNN神经网络训练脚本
用于滩涂检测项目的图像评分预测

网络架构：
- RGB三通道各3层3x3卷积 + 1层池化
- 全连接层：1024->256->64->16->3
- 输出3维数据对应图片名中的3个评分
"""

import os
import re
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import time
import logging
from datetime import datetime

# 导入配置文件
from config import config

# 设置随机种子
torch.manual_seed(config.RANDOM_SEED)
np.random.seed(config.RANDOM_SEED)

class TidalFlatDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # 加载图片
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert('RGB')
        
        # 调整图片大小到配置文件指定的尺寸
        if isinstance(config.IMAGE_SIZE, tuple):
            target_size = config.IMAGE_SIZE
        else:
            target_size = (config.IMAGE_SIZE, config.IMAGE_SIZE)
        if image.size != target_size:
            image = image.resize(target_size)
        
        # 应用变换
        if self.transform:
            image = self.transform(image)
        
        # 获取标签
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        
        return image, label

class TidalFlatCNN(nn.Module):
    """滩涂检测CNN模型"""
    
    def __init__(self):
        super(TidalFlatCNN, self).__init__()
        
        # 使用配置文件中的CNN层参数
        cnn_layers = config.CONV_LAYERS
        
        # 动态构建卷积层
        self.conv_layers = nn.ModuleList()
        self.pool_layers = nn.ModuleList()
        
        in_channels = config.INPUT_CHANNELS
        for i, layer_config in enumerate(cnn_layers):
            out_channels = layer_config['out_channels']
            kernel_size = layer_config['kernel_size']
            padding = layer_config['padding']
            
            self.conv_layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding))
            
            # 添加池化层（如果配置中指定）
            if layer_config.get('pool', False):
                pool_size = layer_config.get('pool_size', 2)
                self.pool_layers.append(nn.MaxPool2d(pool_size, pool_size))
            else:
                self.pool_layers.append(None)
            
            in_channels = out_channels
        
        # 使用全局平均池化替代自适应池化以兼容MPS设备
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # 计算全连接层的输入大小（使用全局池化后为通道数）
        fc_input_size = cnn_layers[-1]['out_channels']
        
        # 动态构建全连接层
        fc_layers = config.HIDDEN_LAYERS
        self.fc_layers = nn.ModuleList()
        
        prev_size = fc_input_size
        for fc_size in fc_layers:
            self.fc_layers.append(nn.Linear(prev_size, fc_size))
            prev_size = fc_size
        
        # 输出层
        self.output_layer = nn.Linear(prev_size, config.OUTPUT_SIZE)
        
        # Dropout层
        self.dropout = nn.Dropout(config.DROPOUT_RATE)
        
        # Batch Normalization - 使用配置文件中的参数
        self.bn_layers = nn.ModuleList()
        for layer_config in cnn_layers:
            if layer_config.get('batch_norm', False):
                self.bn_layers.append(nn.BatchNorm2d(layer_config['out_channels']))
            else:
                self.bn_layers.append(None)
        
    def forward(self, x):
        # 动态执行卷积层
        for i, (conv_layer, pool_layer, bn_layer) in enumerate(zip(self.conv_layers, self.pool_layers, self.bn_layers)):
            x = F.relu(conv_layer(x))
            
            # 应用批归一化（如果存在）
            if bn_layer is not None:
                x = bn_layer(x)
            
            # 应用池化层（如果存在）
            if pool_layer is not None:
                x = pool_layer(x)
        
        # 全局平均池化
        x = self.global_pool(x)
        
        # 展平
        x = x.view(x.size(0), -1)
        
        # 动态执行全连接层
        for fc_layer in self.fc_layers:
            x = F.relu(fc_layer(x))
            x = self.dropout(x)
        
        # 输出层
        x = self.output_layer(x)
        
        return x

def extract_labels_from_filename(filename):
    """从文件名中提取三个评分标签"""
    # 文件名格式：000001_score1*score2*score3.jpg
    pattern = r'\d+_([0-9]+)\*([0-9]+)\*([0-9]+)\.jpg'
    match = re.match(pattern, filename)
    if match:
        score1, score2, score3 = match.groups()
        labels = [float(score1), float(score2), float(score3)]
        # 确保标签在配置文件指定的范围内
        labels = [max(config.LABEL_MIN, min(config.LABEL_MAX, label)) for label in labels]
        return labels
    else:
        raise ValueError(f"无法从文件名 {filename} 中提取标签")

def load_dataset(data_dir):
    """加载数据集"""
    image_paths = []
    labels = []
    
    print("正在加载数据集...")
    
    # 遍历所有图片文件
    for filename in os.listdir(data_dir):
        if filename.endswith('.jpg'):
            image_path = os.path.join(data_dir, filename)
            image_paths.append(image_path)
            
            # 提取标签
            try:
                label = extract_labels_from_filename(filename)
                labels.append(label)
            except ValueError as e:
                print(f"跳过文件 {filename}: {e}")
                continue
    
    print(f"成功加载 {len(image_paths)} 张图片")
    return image_paths, labels

def create_data_transforms():
    """创建数据变换"""
    # 使用配置文件中的参数
    train_transform = config.get_train_transforms()
    val_transform = config.get_val_transforms()
    
    return train_transform, val_transform

def calculate_accuracy(predictions, targets, threshold=None, sum_threshold=None):
    """计算准确率：三个输出数据偏差均小于阈值且偏差和小于总阈值"""
    # 使用配置文件中的默认阈值
    if threshold is None:
        threshold = config.ACCURACY_THRESHOLD
    if sum_threshold is None:
        sum_threshold = config.ACCURACY_SUM_THRESHOLD
    
    # 将预测值和目标值转换回原始范围（0-100）
    pred_scaled = predictions * config.LABEL_SCALE
    target_scaled = targets * config.LABEL_SCALE
    
    # 计算每个样本的绝对偏差
    abs_diff = np.abs(pred_scaled - target_scaled)
    
    # 检查每个样本是否满足条件
    individual_condition = np.all(abs_diff <= threshold, axis=1)  # 每个偏差都小于3
    sum_condition = np.sum(abs_diff, axis=1) <= sum_threshold  # 偏差和小于6
    
    # 两个条件都满足才算准确
    accurate = individual_condition & sum_condition
    accuracy = np.mean(accurate)
    
    return accuracy, abs_diff

def setup_logging():
    """设置日志记录"""
    # 创建logs目录
    os.makedirs(config.LOG_DIR, exist_ok=True)
    
    # 设置日志文件名
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = f'{config.LOG_DIR}/training_{timestamp}.log'
    
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_filename, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)

def find_latest_checkpoint():
    """查找最新的训练检查点"""
    checkpoint_dir = config.CHECKPOINT_DIR
    if not os.path.exists(checkpoint_dir):
        return None
    
    checkpoint_files = [f for f in os.listdir(checkpoint_dir) if f.startswith('model_epoch_') and f.endswith('.pth')]
    if not checkpoint_files:
        return None
    
    # 按epoch数字排序，找到最新的
    checkpoint_files.sort(key=lambda x: int(x.split('_')[2].split('.')[0]))
    latest_checkpoint = os.path.join(checkpoint_dir, checkpoint_files[-1])
    
    return latest_checkpoint

def load_checkpoint(checkpoint_path, model, optimizer, scheduler):
    """从检查点加载模型状态"""
    print(f"正在加载检查点: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    start_epoch = checkpoint['epoch']
    train_losses = checkpoint.get('train_losses', [])
    test_accuracies = checkpoint.get('test_accuracies', [])
    best_train_loss = checkpoint.get('best_train_loss', float('inf'))
    
    print(f"从第 {start_epoch} 轮继续训练")
    return start_epoch, train_losses, test_accuracies, best_train_loss

def save_checkpoint_with_history(epoch, model, optimizer, scheduler, train_loss, test_accuracy, train_losses, test_accuracies, best_train_loss):
    """保存包含训练历史的检查点"""
    epoch_model_path = f'{config.CHECKPOINT_DIR}/model_epoch_{epoch:03d}.pth'
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'train_loss': train_loss,
        'test_accuracy': test_accuracy,
        'train_losses': train_losses,
        'test_accuracies': test_accuracies,
        'learning_rate': optimizer.param_groups[0]['lr'],
        'best_train_loss': best_train_loss
    }, epoch_model_path)
    return epoch_model_path

def train_model(model, train_loader, test_loader, num_epochs=None, learning_rate=None, resume_training=True):
    """训练模型"""
    # 使用配置文件中的默认参数
    if num_epochs is None:
        num_epochs = config.NUM_EPOCHS
    if learning_rate is None:
        learning_rate = config.LEARNING_RATE
    
    # 设备选择
    device = config.get_device()
    device_name = config.get_device_name()
    
    logger = setup_logging()
    logger.info(f"使用设备: {device} ({device_name})")
    print(f"使用设备: {device} ({device_name})")
    
    model = model.to(device)
    
    # 损失函数和优化器
    criterion = config.get_loss_function()
    optimizer = config.get_optimizer(model.parameters(), learning_rate)
    
    # 动态学习率调度器
    scheduler = config.get_scheduler(optimizer)
    
    # 记录训练历史
    train_losses = []
    test_accuracies = []
    start_epoch = 0
    
    # 创建模型保存目录
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    
    # 检查是否需要从检查点恢复训练
    best_train_loss = float('inf')
    if resume_training:
        latest_checkpoint = find_latest_checkpoint()
        if latest_checkpoint:
            try:
                start_epoch, train_losses, test_accuracies, best_train_loss = load_checkpoint(
                    latest_checkpoint, model, optimizer, scheduler
                )
                # 重新设置学习率为当前指定的值
                for param_group in optimizer.param_groups:
                    param_group['lr'] = learning_rate
                logger.info(f"成功从检查点恢复训练，从第 {start_epoch + 1} 轮开始")
                logger.info(f"学习率已更新为: {learning_rate}")
                logger.info(f"历史最佳训练损失: {best_train_loss:.6f}")
                print(f"成功从检查点恢复训练，从第 {start_epoch + 1} 轮开始")
                print(f"学习率已更新为: {learning_rate}")
                print(f"历史最佳训练损失: {best_train_loss:.6f}")
            except Exception as e:
                logger.warning(f"加载检查点失败: {e}，从头开始训练")
                print(f"加载检查点失败: {e}，从头开始训练")
                start_epoch = 0
                train_losses = []
                test_accuracies = []
                best_train_loss = float('inf')
        else:
            logger.info("未找到检查点，从头开始训练")
            print("未找到检查点，从头开始训练")
    else:
        # 不从检查点恢复，但检查是否存在最佳模型
        if os.path.exists(config.BEST_MODEL_PATH):
            try:
                model.load_state_dict(torch.load(config.BEST_MODEL_PATH, map_location=device))
                logger.info("加载上一次训练的最佳模型，从头开始新的训练")
                print("加载上一次训练的最佳模型，从头开始新的训练")
            except Exception as e:
                logger.warning(f"加载最佳模型失败: {e}，使用随机初始化模型")
                print(f"加载最佳模型失败: {e}，使用随机初始化模型")
        else:
            logger.info("未找到最佳模型，使用随机初始化模型从头开始训练")
            print("未找到最佳模型，使用随机初始化模型从头开始训练")
    
    logger.info("开始训练...")
    
    for epoch in range(start_epoch, num_epochs):
        start_time = time.time()
        
        # 训练阶段
        model.train()
        train_loss = 0.0
        train_batches = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_batches += 1
            
            if batch_idx % 10 == 0:
                logger.info(f'Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.6f}')
        
        # 计算平均训练损失
        avg_train_loss = train_loss / train_batches
        train_losses.append(avg_train_loss)
        
        # 在部分训练数据上评估准确率
        test_accuracy = evaluate_test_accuracy(model, test_loader, device)
        test_accuracies.append(test_accuracy)
        
        # 动态调整学习率（基于训练损失）
        scheduler.step(avg_train_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        epoch_time = time.time() - start_time
        
        # 记录详细信息
        log_message = (f'Epoch {epoch+1}/{num_epochs} 完成 - '
                      f'训练损失: {avg_train_loss:.6f}, '
                      f'准确率 (部分训练数据): {test_accuracy:.4f}, '
                      f'学习率: {current_lr:.2e}, '
                      f'时间: {epoch_time:.2f}s')
        
        logger.info(log_message)
        print(log_message)
        
        # 每个epoch都保存模型（包含训练历史）
        epoch_model_path = save_checkpoint_with_history(
            epoch + 1, model, optimizer, scheduler, 
            avg_train_loss, test_accuracy, train_losses, test_accuracies, best_train_loss
        )
        
        logger.info(f'保存第{epoch+1}轮模型: {epoch_model_path}')
        
        # 保存最佳模型（基于训练损失）
        if avg_train_loss < best_train_loss:
            best_train_loss = avg_train_loss
            torch.save(model.state_dict(), config.BEST_MODEL_PATH)
            logger.info(f'保存最佳模型 (训练损失: {avg_train_loss:.6f})')
    
    return train_losses, test_accuracies

def evaluate_test_accuracy(model, test_loader, device):
    """在测试集上评估准确率"""
    model.eval()
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            
            all_predictions.extend(output.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
    
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)
    
    accuracy, _ = calculate_accuracy(all_predictions, all_targets)
    return accuracy

def plot_training_history(train_losses, test_accuracies):
    """绘制训练历史"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 绘制损失曲线
    ax1.plot(train_losses, label='训练损失', color='blue')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('损失')
    ax1.set_title('训练损失曲线')
    ax1.legend()
    ax1.grid(True)
    
    # 绘制准确率曲线
    ax2.plot(test_accuracies, label='准确率 (部分训练数据)', color='green')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('准确率')
    ax2.set_title('准确率曲线')
    ax2.legend()
    ax2.grid(True)
    ax2.set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig(config.TRAINING_HISTORY_PATH, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"训练历史图已保存为 {config.TRAINING_HISTORY_PATH}")

def evaluate_model(model, test_loader):
    """评估模型"""
    # 设备选择优先级：CUDA > MPS > CPU
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    
    model = model.to(device)
    model.eval()
    
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            
            all_predictions.extend(output.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
    
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)
    
    # 计算各项指标
    mse = np.mean((all_predictions - all_targets) ** 2)
    mae = np.mean(np.abs(all_predictions - all_targets))
    
    # 计算准确率
    accuracy, abs_diff = calculate_accuracy(all_predictions, all_targets)
    
    print(f"\n模型评估结果:")
    print(f"均方误差 (MSE): {mse:.6f}")
    print(f"平均绝对误差 (MAE): {mae:.6f}")
    print(f"准确率 (偏差<3且和<6): {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # 分别计算每个评分的误差
    for i, score_name in enumerate(['生长覆盖情况', '集中程度', '坏死情况']):
        score_mse = np.mean((all_predictions[:, i] - all_targets[:, i]) ** 2)
        score_mae = np.mean(np.abs(all_predictions[:, i] - all_targets[:, i]))
        # 计算该评分的平均绝对偏差（转换回0-100范围）
        score_abs_diff = np.mean(abs_diff[:, i])
        print(f"{score_name} - MSE: {score_mse:.6f}, MAE: {score_mae:.6f}, 平均偏差: {score_abs_diff:.2f}")
    
    # 显示一些预测示例
    print(f"\n预测示例 (前5个样本):")
    print(f"{'预测值':<25} {'真实值':<25} {'偏差':<25} {'准确':<10}")
    print("-" * 85)
    
    for i in range(min(5, len(all_predictions))):
        pred_scaled = all_predictions[i] * 100
        target_scaled = all_targets[i] * 100
        diff = abs_diff[i]
        
        # 检查是否准确
        individual_ok = np.all(diff <= 10.0)
        sum_ok = np.sum(diff) <= 23.0
        is_accurate = individual_ok and sum_ok
        
        pred_str = f"[{pred_scaled[0]:.1f}, {pred_scaled[1]:.1f}, {pred_scaled[2]:.1f}]"
        target_str = f"[{target_scaled[0]:.1f}, {target_scaled[1]:.1f}, {target_scaled[2]:.1f}]"
        diff_str = f"[{diff[0]:.1f}, {diff[1]:.1f}, {diff[2]:.1f}]"
        accurate_str = "✓" if is_accurate else "✗"
        
        print(f"{pred_str:<25} {target_str:<25} {diff_str:<25} {accurate_str:<10}")
    
    return all_predictions, all_targets

def main():
    """主函数"""
    # 使用配置文件中的数据目录
    data_dir = config.DATA_DIR
    
    # 检查数据目录是否存在
    if not os.path.exists(data_dir):
        print(f"错误：数据目录 {data_dir} 不存在")
        return
    
    # 加载数据集
    image_paths, labels = load_dataset(data_dir)
    
    if len(image_paths) == 0:
        print("错误：未找到有效的图片文件")
        return
    
    # 标准化标签到0-1范围
    labels = np.array(labels)
    labels = labels / config.LABEL_SCALE  # 使用配置文件中的标签缩放参数
    
    # 使用全部数据作为训练集，不划分验证集和测试集
    train_paths = image_paths
    train_labels = labels
    
    # 从训练集中随机选择指定比例的数据用于准确度测试
    test_size = int((1 - config.TRAIN_SPLIT) * len(train_paths))
    test_indices = np.random.choice(len(train_paths), size=test_size, replace=False)
    test_paths = [train_paths[i] for i in test_indices]
    test_labels = [train_labels[i] for i in test_indices]
    
    print(f"训练集: {len(train_paths)} 张图片")
    print(f"准确度测试样本: {len(test_paths)} 张图片 (从训练集中随机选择)")
    
    # 创建数据变换
    train_transform, val_transform = create_data_transforms()
    
    # 创建数据集和数据加载器
    train_dataset = TidalFlatDataset(train_paths, train_labels, train_transform)
    test_dataset = TidalFlatDataset(test_paths, test_labels, val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=config.NUM_WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS)
    
    # 创建模型
    model = TidalFlatCNN()
    
    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n模型参数总数: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    
    # 检查是否有检查点可以恢复
    latest_checkpoint = find_latest_checkpoint()
    resume_training = False
    
    if latest_checkpoint:
        print(f"\n发现检查点: {latest_checkpoint}")
        user_input = input("是否从检查点恢复训练？(y/n): ").strip().lower()
        if user_input in ['y', 'yes', '是', '1']:
            resume_training = True
            print("将从检查点恢复训练...")
        else:
            print("将开始新的训练...")
    else:
        print("\n未发现检查点，将开始新的训练...")
    
    # 训练模型
    train_losses, test_accuracies = train_model(model, train_loader, test_loader, num_epochs=config.NUM_EPOCHS, learning_rate=config.LEARNING_RATE, resume_training=resume_training)
    
    # 绘制训练历史
    plot_training_history(train_losses, test_accuracies)
    
    # 加载最佳模型进行测试
    model.load_state_dict(torch.load(config.BEST_MODEL_PATH))
    
    # 评估模型
    predictions, targets = evaluate_model(model, test_loader)
    
    # 保存最终模型
    torch.save(model.state_dict(), config.FINAL_MODEL_PATH)
    print(f"\n最终模型已保存为 {config.FINAL_MODEL_PATH}")
    
    print("\n训练完成！")

if __name__ == '__main__':
    main()