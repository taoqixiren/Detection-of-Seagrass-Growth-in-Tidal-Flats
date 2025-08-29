#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
图片尺寸自动缩放脚本（无交互版本）
将目录中所有图片的尺寸减小到一半
自动创建备份目录
"""

import os
from PIL import Image
import glob
import shutil
from datetime import datetime

def resize_image_to_half(image_path, output_path=None):
    """
    将图片尺寸缩小到一半
    
    Args:
        image_path (str): 输入图片路径
        output_path (str): 输出图片路径，如果为None则覆盖原图片
    """
    try:
        # 打开图片
        with Image.open(image_path) as img:
            # 获取原始尺寸
            original_width, original_height = img.size
            
            # 计算新尺寸（减半）
            new_width = max(1, original_width // 2)  # 确保尺寸至少为1
            new_height = max(1, original_height // 2)
            
            # 缩放图片
            resized_img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
            
            # 保存图片
            if output_path is None:
                output_path = image_path
            
            resized_img.save(output_path, quality=95, optimize=True)
            
            print(f"✓ {os.path.basename(image_path)} ({original_width}x{original_height} -> {new_width}x{new_height})")
            return True
            
    except Exception as e:
        print(f"✗ 处理图片 {os.path.basename(image_path)} 时出错: {str(e)}")
        return False

def main():
    """
    主函数 - 自动处理模式
    """
    # 获取当前脚本所在目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    print("=== 图片尺寸自动缩放工具 ===")
    print(f"工作目录: {current_dir}")
    
    # 支持的图片格式
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.webp']
    
    # 获取所有图片文件
    image_files = []
    for extension in image_extensions:
        image_files.extend(glob.glob(os.path.join(current_dir, extension)))
        image_files.extend(glob.glob(os.path.join(current_dir, extension.upper())))
    
    if not image_files:
        print("未找到任何图片文件")
        return
    
    print(f"找到 {len(image_files)} 个图片文件")
    
    # 创建备份目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = os.path.join(current_dir, f'backup_original_{timestamp}')
    os.makedirs(backup_dir, exist_ok=True)
    print(f"备份目录已创建: {backup_dir}")
    
    # 处理每个图片
    processed_count = 0
    failed_count = 0
    
    print("\n开始处理图片...")
    for i, image_path in enumerate(image_files, 1):
        try:
            # 创建备份
            backup_path = os.path.join(backup_dir, os.path.basename(image_path))
            shutil.copy2(image_path, backup_path)
            
            # 缩放图片
            if resize_image_to_half(image_path):
                processed_count += 1
            else:
                failed_count += 1
            
            # 显示进度
            if i % 50 == 0 or i == len(image_files):
                print(f"进度: {i}/{len(image_files)} ({i/len(image_files)*100:.1f}%)")
                
        except Exception as e:
            print(f"✗ 处理文件 {os.path.basename(image_path)} 时出错: {str(e)}")
            failed_count += 1
    
    print(f"\n=== 处理完成 ===")
    print(f"成功处理: {processed_count} 个文件")
    print(f"处理失败: {failed_count} 个文件")
    print(f"总计文件: {len(image_files)} 个")
    print(f"备份位置: {backup_dir}")
    
    if failed_count == 0:
        print("\n🎉 所有图片都已成功缩放到一半尺寸！")
    else:
        print(f"\n⚠️  有 {failed_count} 个文件处理失败，请检查错误信息")

if __name__ == "__main__":
    main()