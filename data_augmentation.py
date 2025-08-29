#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据增强脚本
功能：
1. 对annotated_images文件夹中的图片进行数据增强（上下镜像、左右镜像、白色替换）
2. 重新命名所有图片为数字序号+评分格式
"""

import os
import cv2
import numpy as np
import re
from pathlib import Path
import shutil

def extract_scores_from_filename(filename):
    """
    从文件名中提取三个评分
    例如：dji_fly_20250816_183654_76_1755350050767_video_frame_000000_10*3*70.jpg
    返回：(10, 3, 70)
    """
    pattern = r'_(\d+)\*(\d+)\*(\d+)\.jpg$'
    match = re.search(pattern, filename)
    if match:
        return tuple(map(int, match.groups()))
    return None

def calculate_average_color(image):
    """
    计算图片的平均颜色
    """
    return np.mean(image, axis=(0, 1)).astype(np.uint8)

def replace_white_with_average(image, white_threshold=240):
    """
    将图片中的白色部分替换为全图平均色
    white_threshold: 白色阈值，像素值大于此值的被认为是白色
    """
    # 计算平均颜色
    avg_color = calculate_average_color(image)
    
    # 创建图片副本
    result = image.copy()
    
    # 找到白色像素（所有通道都大于阈值）
    white_mask = np.all(image >= white_threshold, axis=2)
    
    # 将白色像素替换为平均颜色
    result[white_mask] = avg_color
    
    return result

def augment_image(image_path, output_dir, base_index, scores):
    """
    对单张图片进行数据增强
    返回生成的图片数量
    """
    # 读取图片
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"无法读取图片: {image_path}")
        return 0
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 生成的图片列表
    augmented_images = []
    
    # 1. 原图
    augmented_images.append((image, "original"))
    
    # 2. 上下镜像
    flipped_vertical = cv2.flip(image, 0)
    augmented_images.append((flipped_vertical, "vertical_flip"))
    
    # 3. 左右镜像
    flipped_horizontal = cv2.flip(image, 1)
    augmented_images.append((flipped_horizontal, "horizontal_flip"))
    
    # 4. 白色替换（原图）
    white_replaced = replace_white_with_average(image)
    augmented_images.append((white_replaced, "white_replaced"))
    
    # 5. 白色替换+上下镜像
    white_replaced_vertical = replace_white_with_average(flipped_vertical)
    augmented_images.append((white_replaced_vertical, "white_replaced_vertical_flip"))
    
    # 6. 白色替换+左右镜像
    white_replaced_horizontal = replace_white_with_average(flipped_horizontal)
    augmented_images.append((white_replaced_horizontal, "white_replaced_horizontal_flip"))
    
    # 保存所有增强后的图片
    saved_count = 0
    for i, (aug_image, aug_type) in enumerate(augmented_images):
        # 新的文件名格式：数字序号_评分1*评分2*评分3.jpg
        new_filename = f"{base_index + i:06d}_{scores[0]}*{scores[1]}*{scores[2]}.jpg"
        output_path = os.path.join(output_dir, new_filename)
        
        # 保存图片
        if cv2.imwrite(output_path, aug_image):
            print(f"已保存: {new_filename} ({aug_type})")
            saved_count += 1
        else:
            print(f"保存失败: {new_filename}")
    
    return saved_count

def main():
    # 输入和输出目录
    input_dir = "./annotated_images"
output_dir = "./augmented_images"
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取所有jpg文件
    image_files = [f for f in os.listdir(input_dir) if f.lower().endswith('.jpg')]
    image_files.sort()  # 按文件名排序
    
    print(f"找到 {len(image_files)} 张图片")
    print(f"输入目录: {input_dir}")
    print(f"输出目录: {output_dir}")
    print("开始数据增强处理...\n")
    
    total_generated = 0
    current_index = 1  # 从1开始编号
    
    for i, filename in enumerate(image_files):
        print(f"处理第 {i+1}/{len(image_files)} 张图片: {filename}")
        
        # 提取评分
        scores = extract_scores_from_filename(filename)
        if scores is None:
            print(f"无法从文件名提取评分: {filename}")
            continue
        
        # 图片路径
        image_path = os.path.join(input_dir, filename)
        
        # 进行数据增强
        generated_count = augment_image(image_path, output_dir, current_index, scores)
        total_generated += generated_count
        current_index += generated_count
        
        print(f"为 {filename} 生成了 {generated_count} 张增强图片\n")
    
    print(f"数据增强完成！")
    print(f"总共处理了 {len(image_files)} 张原始图片")
    print(f"生成了 {total_generated} 张增强图片")
    print(f"输出目录: {output_dir}")

if __name__ == "__main__":
    main()