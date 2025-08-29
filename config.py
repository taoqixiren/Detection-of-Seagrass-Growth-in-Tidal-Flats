#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
滩涂检测CNN训练配置文件
统一管理所有训练参数、模型架构参数、数据处理参数等
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms

class Config:
    """配置类，包含所有训练和模型参数"""
    
    # ==================== 数据相关配置 ====================
    # 数据目录
    DATA_DIR = './augmented_images'
    
    # 数据集划分
    TEST_RATIO = 0.1  # 从训练集中随机选择20%用于准确度测试
    TRAIN_SPLIT = 0.9  # 训练集比例
    
    # 图像尺寸
    IMAGE_SIZE = (600, 450)  # 减小尺寸以降低内存使用，保持4:3比例
    
    # 数据加载器参数
    BATCH_SIZE = 28  # 进一步减小批次大小以降低内存使用
    NUM_WORKERS = 1  # 减少工作进程数
    SHUFFLE_TRAIN = True
    SHUFFLE_TEST = False
    
    # 标签范围
    LABEL_MIN = 0
    LABEL_MAX = 100
    LABEL_SCALE = 100.0  # 标签标准化因子
    
    # ==================== 模型架构配置 ====================
    # 输入通道数
    INPUT_CHANNELS = 3  # RGB
    
    # 卷积层配置
    CONV_LAYERS = [
        {'out_channels': 32, 'kernel_size': 3, 'padding': 1, 'pool': False, 'batch_norm': False},
        {'out_channels': 32, 'kernel_size': 3, 'padding': 1, 'pool': False, 'batch_norm': False},
        {'out_channels': 64, 'kernel_size': 3, 'padding': 1, 'pool': True, 'pool_size': 2, 'batch_norm': True},
        {'out_channels': 64, 'kernel_size': 3, 'padding': 1, 'pool': False, 'batch_norm': False},
        {'out_channels': 128, 'kernel_size': 3, 'padding': 1, 'pool': False, 'batch_norm': False},
        {'out_channels': 128, 'kernel_size': 3, 'padding': 1, 'pool': True, 'pool_size': 2, 'batch_norm': True},
        {'out_channels': 256, 'kernel_size': 3, 'padding': 1, 'pool': False, 'batch_norm': False},
        {'out_channels': 256, 'kernel_size': 3, 'padding': 1, 'pool': False, 'batch_norm': False},
        {'out_channels': 512, 'kernel_size': 3, 'padding': 1, 'pool': True, 'pool_size': 2, 'batch_norm': True}
    ]
    
    # 自适应池化输出尺寸
    POOL_SIZE = 4
    
    # 全连接层配置（隐藏层，不包括输出层）
    HIDDEN_LAYERS = [1024, 256, 32]
    
    # Dropout概率
    DROPOUT_RATE = 0.5
    
    # 输出维度（三个评分）
    OUTPUT_SIZE = 3
    
    # ==================== 训练配置 ====================
    # 训练轮数
    NUM_EPOCHS = 50
    
    # 学习率
    LEARNING_RATE = 0.000003
    
    # 优化器参数
    OPTIMIZER_PARAMS = {
        'lr': LEARNING_RATE,
        'weight_decay': 1e-5
    }
    
    # 学习率调度器参数
    SCHEDULER_PARAMS = {
        'mode': 'min',
        'factor': 0.3,
        'patience': 1,
        'verbose': True,
        'min_lr': 1e-9
    }
    
    # 损失函数类型
    LOSS_FUNCTION = 'MSELoss'  # 均方误差损失
    
    # ==================== 设备配置 ====================
    # 设备选择优先级：CUDA > MPS > CPU
    DEVICE_PRIORITY = ['cuda', 'mps', 'cpu']
    
    # ==================== 文件路径配置 ====================
    # 模型保存路径
    MODEL_SAVE_DIR = 'model_checkpoints'
    CHECKPOINT_DIR = 'model_checkpoints'
    BEST_MODEL_PATH = 'best_model.pth'
    FINAL_MODEL_PATH = 'final_model.pth'
    
    # 日志配置
    LOG_DIR = 'logs'
    LOG_LEVEL = 'INFO'
    
    # 训练历史图片保存路径
    TRAINING_HISTORY_PATH = 'training_history.png'
    
    # ==================== 数据增强配置 ====================
    # 训练时数据增强参数
    TRAIN_TRANSFORMS_PARAMS = {
        'resize': IMAGE_SIZE,
        'horizontal_flip_prob': 0.5,
        'rotation_degrees': 10,
        'color_jitter': {
            'brightness': 0.2,
            'contrast': 0.2,
            'saturation': 0.2,
            'hue': 0.1
        },
        'normalize_mean': [0.485, 0.456, 0.406],
        'normalize_std': [0.229, 0.224, 0.225]
    }
    
    # 验证时数据变换参数
    VAL_TRANSFORMS_PARAMS = {
        'resize': IMAGE_SIZE,
        'normalize_mean': [0.485, 0.456, 0.406],
        'normalize_std': [0.229, 0.224, 0.225]
    }
    
    # ==================== 评估配置 ====================
    # 准确率计算阈值
    ACCURACY_THRESHOLD = 10  # 单个评分偏差阈值
    ACCURACY_SUM_THRESHOLD = 23  # 总偏差阈值
    
    # 日志输出频率
    LOG_BATCH_FREQUENCY = 10  # 每10个batch输出一次日志
    
    # ==================== 随机种子 ====================
    RANDOM_SEED = 41
    
    # ==================== 检查点配置 ====================
    SAVE_CHECKPOINT_EVERY_EPOCH = True  # 每个epoch都保存检查点
    CHECKPOINT_FILENAME_FORMAT = 'model_epoch_{:03d}.pth'
    
    @classmethod
    def get_device(cls):
        """获取可用设备"""
        if torch.cuda.is_available():
            return torch.device('cuda')
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        else:
            return torch.device('cpu')
    
    @classmethod
    def get_device_name(cls):
        """获取设备名称"""
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return "Apple Silicon GPU (MPS)"
        else:
            return "CPU"
    
    @classmethod
    def get_loss_function(cls):
        """获取损失函数"""
        if cls.LOSS_FUNCTION == 'MSELoss':
            return nn.MSELoss()
        else:
            raise ValueError(f"不支持的损失函数: {cls.LOSS_FUNCTION}")
    
    @classmethod
    def get_optimizer(cls, parameters, lr=None):
        """获取优化器"""
        if lr is None:
            lr = cls.LEARNING_RATE
        return optim.Adam(parameters, lr=lr, weight_decay=cls.OPTIMIZER_PARAMS['weight_decay'])
    
    @classmethod
    def get_scheduler(cls, optimizer):
        """获取学习率调度器"""
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=cls.SCHEDULER_PARAMS['mode'],
            factor=cls.SCHEDULER_PARAMS['factor'],
            patience=cls.SCHEDULER_PARAMS['patience'],
            verbose=cls.SCHEDULER_PARAMS['verbose'],
            min_lr=cls.SCHEDULER_PARAMS['min_lr']
        )
    
    @classmethod
    def get_train_transforms(cls):
        """获取训练时的数据变换"""
        params = cls.TRAIN_TRANSFORMS_PARAMS
        return transforms.Compose([
            transforms.Resize(params['resize']),
            transforms.RandomHorizontalFlip(p=params['horizontal_flip_prob']),
            transforms.RandomRotation(params['rotation_degrees']),
            transforms.ColorJitter(
                brightness=params['color_jitter']['brightness'],
                contrast=params['color_jitter']['contrast'],
                saturation=params['color_jitter']['saturation'],
                hue=params['color_jitter']['hue']
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=params['normalize_mean'],
                std=params['normalize_std']
            )
        ])
    
    @classmethod
    def get_val_transforms(cls):
        """获取验证时的数据变换"""
        params = cls.VAL_TRANSFORMS_PARAMS
        return transforms.Compose([
            transforms.Resize(params['resize']),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=params['normalize_mean'],
                std=params['normalize_std']
            )
        ])
    
    @classmethod
    def validate_config(cls):
        """验证配置的有效性"""
        # 检查数据目录是否存在
        if not os.path.exists(cls.DATA_DIR):
            raise ValueError(f"数据目录不存在: {cls.DATA_DIR}")
        
        # 检查参数范围
        if cls.LEARNING_RATE <= 0:
            raise ValueError(f"学习率必须大于0: {cls.LEARNING_RATE}")
        
        if cls.NUM_EPOCHS <= 0:
            raise ValueError(f"训练轮数必须大于0: {cls.NUM_EPOCHS}")
        
        if cls.BATCH_SIZE <= 0:
            raise ValueError(f"批次大小必须大于0: {cls.BATCH_SIZE}")
        
        if not 0 < cls.TEST_RATIO < 1:
            raise ValueError(f"测试集比例必须在0-1之间: {cls.TEST_RATIO}")
        
        print("配置验证通过")
        return True
    
    @classmethod
    def print_config(cls):
        """打印当前配置"""
        print("=" * 50)
        print("当前训练配置:")
        print("=" * 50)
        print(f"数据目录: {cls.DATA_DIR}")
        print(f"图像尺寸: {cls.IMAGE_SIZE}")
        print(f"批次大小: {cls.BATCH_SIZE}")
        print(f"训练轮数: {cls.NUM_EPOCHS}")
        print(f"学习率: {cls.LEARNING_RATE}")
        print(f"权重衰减: {cls.OPTIMIZER_PARAMS['weight_decay']}")
        print(f"Dropout率: {cls.DROPOUT_RATE}")
        print(f"测试集比例: {cls.TEST_RATIO}")
        print(f"随机种子: {cls.RANDOM_SEED}")
        print(f"准确率阈值: {cls.ACCURACY_THRESHOLD}")
        print(f"总偏差阈值: {cls.ACCURACY_SUM_THRESHOLD}")
        print("=" * 50)

# 创建全局配置实例
config = Config()

# 在导入时验证配置
if __name__ == '__main__':
    config.validate_config()
    config.print_config()