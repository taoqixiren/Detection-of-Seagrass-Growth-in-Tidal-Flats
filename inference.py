#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
滩涂检测CNN模型推理模块
用于加载训练好的模型并对新图片进行预测
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import json
import base64
from io import BytesIO

# 导入配置文件和模型定义
from config import config
from cnn_training import TidalFlatCNN

class TidalFlatInference:
    """滩涂检测推理类"""
    
    def __init__(self, model_path=None):
        """
        初始化推理器
        
        Args:
            model_path: 模型文件路径，默认使用最佳模型
        """
        self.device = config.get_device()
        self.model = None
        self.transform = None
        
        # 设置模型路径
        if model_path is None:
            model_path = config.BEST_MODEL_PATH
        
        self.model_path = model_path
        
        # 加载模型
        self.load_model()
        
        # 设置数据变换
        self.setup_transforms()
    
    def load_model(self):
        """加载训练好的模型"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")
        
        # 创建模型实例
        self.model = TidalFlatCNN()
        
        # 加载模型权重
        try:
            state_dict = torch.load(self.model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            self.model.to(self.device)
            self.model.eval()
            print(f"成功加载模型: {self.model_path}")
        except Exception as e:
            raise RuntimeError(f"加载模型失败: {e}")
    
    def setup_transforms(self):
        """设置图片预处理变换"""
        # 使用与训练时相同的验证变换
        self.transform = config.get_val_transforms()
    
    def preprocess_image(self, image_input):
        """
        预处理图片
        
        Args:
            image_input: PIL Image对象或图片文件路径
            
        Returns:
            torch.Tensor: 预处理后的图片张量
        """
        # 如果输入是文件路径，则加载图片
        if isinstance(image_input, str):
            if not os.path.exists(image_input):
                raise FileNotFoundError(f"图片文件不存在: {image_input}")
            image = Image.open(image_input).convert('RGB')
        elif isinstance(image_input, Image.Image):
            image = image_input.convert('RGB')
        else:
            raise ValueError("输入必须是PIL Image对象或图片文件路径")
        
        # 调整图片大小
        if isinstance(config.IMAGE_SIZE, tuple):
            target_size = config.IMAGE_SIZE
        else:
            target_size = (config.IMAGE_SIZE, config.IMAGE_SIZE)
        
        if image.size != target_size:
            image = image.resize(target_size)
        
        # 应用变换
        if self.transform:
            image_tensor = self.transform(image)
        else:
            # 如果没有变换，手动转换为张量
            image_tensor = transforms.ToTensor()(image)
        
        # 添加批次维度
        image_tensor = image_tensor.unsqueeze(0)
        
        return image_tensor
    
    def predict(self, image_input, return_raw=False):
        """
        对图片进行预测
        
        Args:
            image_input: PIL Image对象或图片文件路径
            return_raw: 是否返回原始预测值（0-1范围），默认False返回0-100范围
            
        Returns:
            dict: 包含预测结果的字典
        """
        try:
            # 预处理图片
            image_tensor = self.preprocess_image(image_input)
            image_tensor = image_tensor.to(self.device)
            
            # 进行预测
            with torch.no_grad():
                output = self.model(image_tensor)
                prediction = output.cpu().numpy()[0]  # 取第一个（也是唯一一个）样本
            
            # 转换预测结果
            if return_raw:
                scores = prediction.tolist()
            else:
                # 转换到0-100范围
                scores = (prediction * config.LABEL_SCALE).tolist()
            
            # 构建结果字典
            result = {
                'success': True,
                'scores': {
                    'growth_condition': round(scores[0], 2),  # 生长情况
                    'aggregation_level': round(scores[1], 2),       # 聚集水平
                    'necrosis_condition': round(scores[2], 2)     # 坏死情况（集群中心）
                },
                'raw_scores': scores,
                'model_path': self.model_path,
                'device': str(self.device)
            }
            
            return result
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'scores': None
            }
    
    def predict_with_visualization(self, image_input):
        """
        对图片进行预测并返回中间层特征图用于可视化
        
        Args:
            image_input: PIL Image对象或图片文件路径
            
        Returns:
            dict: 包含预测结果和特征图的字典
        """
        try:
            # 预处理图片
            image_tensor = self.preprocess_image(image_input)
            image_tensor = image_tensor.to(self.device)
            
            # 存储中间层输出
            feature_maps = []
            
            # 定义钩子函数来捕获中间层输出
            def hook_fn(module, input, output):
                # 只保存卷积层的输出
                if isinstance(module, torch.nn.Conv2d):
                    # 取第一个样本的前几个通道用于可视化
                    feature_map = output[0].detach().cpu().numpy()
                    # 只保存前3个通道（如果有的话）
                    channels_to_save = min(3, feature_map.shape[0])
                    feature_maps.append(feature_map[:channels_to_save])
            
            # 注册钩子
            hooks = []
            for layer in self.model.conv_layers:
                hook = layer.register_forward_hook(hook_fn)
                hooks.append(hook)
            
            # 进行预测
            with torch.no_grad():
                output = self.model(image_tensor)
                prediction = output.cpu().numpy()[0]
            
            # 移除钩子
            for hook in hooks:
                hook.remove()
            
            # 转换预测结果到0-100范围
            scores = (prediction * config.LABEL_SCALE).tolist()
            
            # 处理特征图用于前端显示
            processed_feature_maps = []
            for i, feature_map in enumerate(feature_maps):
                # 为每个通道创建base64图片
                for j, channel in enumerate(feature_map):
                    # 归一化到0-255范围
                    channel_norm = (channel - channel.min()) / (channel.max() - channel.min() + 1e-8)
                    channel_norm = (channel_norm * 255).astype(np.uint8)
                    
                    # 转换为PIL图片
                    from PIL import Image
                    import io
                    import base64
                    
                    # 创建灰度图片
                    img = Image.fromarray(channel_norm, mode='L')
                    # 调整大小到80x80用于显示
                    img = img.resize((80, 80), Image.Resampling.LANCZOS)
                    
                    # 转换为base64
                    buffer = io.BytesIO()
                    img.save(buffer, format='PNG')
                    img_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
                    
                    processed_feature_maps.append(img_base64)
            
            result = {
                'success': True,
                'scores': {
                    'growth_condition': round(scores[0], 2),
                    'aggregation_level': round(scores[1], 2),
                    'necrosis_condition': round(scores[2], 2)
                },
                'feature_maps': processed_feature_maps,
                'model_path': self.model_path,
                'device': str(self.device)
            }
            
            return result
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'scores': None,
                'feature_maps': None
            }
    
    def batch_predict(self, image_paths):
        """
        批量预测多张图片
        
        Args:
            image_paths: 图片路径列表
            
        Returns:
            list: 预测结果列表
        """
        results = []
        for image_path in image_paths:
            result = self.predict(image_path)
            result['image_path'] = image_path
            results.append(result)
        
        return results

# 全局推理器实例（用于Web API）
_global_inference = None

def get_inference():
    """获取全局推理器实例"""
    global _global_inference
    if _global_inference is None:
        _global_inference = TidalFlatInference()
    return _global_inference

def predict_image(image_input, with_visualization=False):
    """
    便捷的预测函数
    
    Args:
        image_input: PIL Image对象或图片文件路径
        with_visualization: 是否包含可视化信息
        
    Returns:
        dict: 预测结果
    """
    inference = get_inference()
    
    if with_visualization:
        return inference.predict_with_visualization(image_input)
    else:
        return inference.predict(image_input)

if __name__ == "__main__":
    # 测试推理功能
    import sys
    
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        if os.path.exists(image_path):
            print(f"正在预测图片: {image_path}")
            result = predict_image(image_path, with_visualization=True)
            
            if result['success']:
                print("\n预测结果:")
                print(f"生长情况: {result['scores']['growth_condition']:.2f}")
                print(f"聚集水平: {result['scores']['aggregation_level']:.2f}")
                print(f"坏死情况（集群中心）: {result['scores']['necrosis_condition']:.2f}")
                print(f"\n特征图数量: {len(result['feature_maps'])}")
            else:
                print(f"预测失败: {result['error']}")
        else:
            print(f"图片文件不存在: {image_path}")
    else:
        print("用法: python inference.py <图片路径>")