#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
图片尺寸缩放脚本
将目录中所有图片的尺寸减小到一半
"""

import os
from PIL import Image
import glob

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
            new_width = original_width // 2
            new_height = original_height // 2
            
            # 缩放图片
            resized_img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
            
            # 保存图片
            if output_path is None:
                output_path = image_path
            
            resized_img.save(output_path, quality=95, optimize=True)
            
            print(f"已处理: {os.path.basename(image_path)} ({original_width}x{original_height} -> {new_width}x{new_height})")
            
    except Exception as e:
        print(f"处理图片 {image_path} 时出错: {str(e)}")

def resize_all_images_in_directory(directory_path, create_backup=False):
    """
    处理目录中的所有图片
    
    Args:
        directory_path (str): 图片目录路径
        create_backup (bool): 是否创建备份目录
    """
    # 支持的图片格式
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.webp']
    
    # 获取所有图片文件
    image_files = []
    for extension in image_extensions:
        image_files.extend(glob.glob(os.path.join(directory_path, extension)))
        image_files.extend(glob.glob(os.path.join(directory_path, extension.upper())))
    
    if not image_files:
        print("未找到任何图片文件")
        return
    
    print(f"找到 {len(image_files)} 个图片文件")
    
    # 创建备份目录（如果需要）
    if create_backup:
        backup_dir = os.path.join(directory_path, 'backup_original')
        os.makedirs(backup_dir, exist_ok=True)
        print(f"备份目录已创建: {backup_dir}")
    
    # 处理每个图片
    processed_count = 0
    for image_path in image_files:
        try:
            # 创建备份（如果需要）
            if create_backup:
                backup_path = os.path.join(backup_dir, os.path.basename(image_path))
                with Image.open(image_path) as img:
                    img.save(backup_path)
            
            # 缩放图片
            resize_image_to_half(image_path)
            processed_count += 1
            
        except Exception as e:
            print(f"处理文件 {image_path} 时出错: {str(e)}")
    
    print(f"\n处理完成！成功处理了 {processed_count}/{len(image_files)} 个图片文件")

def main():
    """
    主函数
    """
    # 获取当前脚本所在目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    print("=== 图片尺寸缩放工具 ===")
    print(f"工作目录: {current_dir}")
    
    # 询问是否创建备份
    while True:
        backup_choice = input("是否创建原图备份？(y/n): ").lower().strip()
        if backup_choice in ['y', 'yes', '是']:
            create_backup = True
            break
        elif backup_choice in ['n', 'no', '否']:
            create_backup = False
            break
        else:
            print("请输入 y 或 n")
    
    # 确认操作
    print("\n注意：此操作将把所有图片的尺寸缩小到一半")
    if not create_backup:
        print("警告：未选择创建备份，原图片将被覆盖！")
    
    while True:
        confirm = input("确认继续？(y/n): ").lower().strip()
        if confirm in ['y', 'yes', '是']:
            break
        elif confirm in ['n', 'no', '否']:
            print("操作已取消")
            return
        else:
            print("请输入 y 或 n")
    
    # 开始处理
    print("\n开始处理图片...")
    resize_all_images_in_directory(current_dir, create_backup)

if __name__ == "__main__":
    main()