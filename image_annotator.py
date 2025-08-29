import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import os
import shutil
import glob

class ImageAnnotator:
    def __init__(self, root):
        self.root = root
        self.root.title("滩涂图片标注工具")
        self.root.geometry("800x700")
        
        # 设置文件夹路径
        self.source_folder = "/Users/zhouzhan/Desktop/滩涂检测/extracted_frames"
        self.target_folder = "/Users/zhouzhan/Desktop/滩涂检测/annotated_images"
        
        # 创建目标文件夹
        if not os.path.exists(self.target_folder):
            os.makedirs(self.target_folder)
        
        # 获取所有图片文件
        self.image_files = glob.glob(os.path.join(self.source_folder, "*.jpg"))
        self.current_index = 0
        
        if not self.image_files:
            messagebox.showerror("错误", "在指定文件夹中没有找到图片文件！")
            return
        
        self.setup_ui()
        self.load_current_image()
    
    def setup_ui(self):
        # 主框架
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 图片显示区域
        self.image_label = ttk.Label(main_frame)
        self.image_label.grid(row=0, column=0, columnspan=3, pady=(0, 20))
        
        # 图片信息
        self.info_label = ttk.Label(main_frame, text="", font=("Arial", 10))
        self.info_label.grid(row=1, column=0, columnspan=3, pady=(0, 20))
        
        # 输入框架
        input_frame = ttk.LabelFrame(main_frame, text="评分输入 (0-100)", padding="10")
        input_frame.grid(row=2, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(0, 20))
        
        # 生长覆盖情况
        ttk.Label(input_frame, text="生长覆盖情况（0-100）：").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.growth_var = tk.StringVar()
        self.growth_entry = ttk.Entry(input_frame, textvariable=self.growth_var, width=10)
        self.growth_entry.grid(row=0, column=1, sticky=tk.W, padx=(10, 0), pady=5)
        
        # 集中程度
        ttk.Label(input_frame, text="集中程度（0-100）：").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.concentration_var = tk.StringVar()
        self.concentration_entry = ttk.Entry(input_frame, textvariable=self.concentration_var, width=10)
        self.concentration_entry.grid(row=1, column=1, sticky=tk.W, padx=(10, 0), pady=5)
        
        # 坏死情况
        ttk.Label(input_frame, text="坏死情况（0-100）：").grid(row=2, column=0, sticky=tk.W, pady=5)
        self.necrosis_var = tk.StringVar()
        self.necrosis_entry = ttk.Entry(input_frame, textvariable=self.necrosis_var, width=10)
        self.necrosis_entry.grid(row=2, column=1, sticky=tk.W, padx=(10, 0), pady=5)
        
        # 按钮框架
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=3, column=0, columnspan=3, pady=20)
        
        # 提交按钮
        self.submit_btn = ttk.Button(button_frame, text="提交并保存", command=self.submit_annotation)
        self.submit_btn.grid(row=0, column=0, padx=(0, 10))
        
        # 跳过按钮
        self.skip_btn = ttk.Button(button_frame, text="跳过当前图片", command=self.skip_image)
        self.skip_btn.grid(row=0, column=1, padx=(10, 0))
        
        # 进度信息
        self.progress_label = ttk.Label(main_frame, text="", font=("Arial", 10))
        self.progress_label.grid(row=4, column=0, columnspan=3, pady=(10, 0))
        
        # 配置网格权重
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
    
    def load_current_image(self):
        if self.current_index >= len(self.image_files):
            messagebox.showinfo("完成", "所有图片都已处理完成！")
            self.root.quit()
            return
        
        current_file = self.image_files[self.current_index]
        
        try:
            # 加载并调整图片大小
            image = Image.open(current_file)
            # 保持宽高比，最大尺寸为600x400
            image.thumbnail((600, 400), Image.Resampling.LANCZOS)
            
            # 转换为tkinter可用的格式
            self.photo = ImageTk.PhotoImage(image)
            self.image_label.configure(image=self.photo)
            
            # 更新信息标签
            filename = os.path.basename(current_file)
            self.info_label.configure(text=f"当前图片: {filename}")
            
            # 更新进度
            progress_text = f"进度: {self.current_index + 1}/{len(self.image_files)}"
            self.progress_label.configure(text=progress_text)
            
            # 清空输入框
            self.growth_var.set("")
            self.concentration_var.set("")
            self.necrosis_var.set("")
            
        except Exception as e:
            messagebox.showerror("错误", f"无法加载图片: {str(e)}")
            self.skip_image()
    
    def validate_input(self, value):
        """验证输入值是否为0-100的数字"""
        try:
            num = float(value)
            return 0 <= num <= 100
        except ValueError:
            return False
    
    def submit_annotation(self):
        # 获取输入值
        growth = self.growth_var.get().strip()
        concentration = self.concentration_var.get().strip()
        necrosis = self.necrosis_var.get().strip()
        
        # 验证输入
        if not all([growth, concentration, necrosis]):
            messagebox.showerror("错误", "请填写所有评分项！")
            return
        
        if not all([self.validate_input(growth), 
                   self.validate_input(concentration), 
                   self.validate_input(necrosis)]):
            messagebox.showerror("错误", "所有评分必须是0-100之间的数字！")
            return
        
        try:
            # 获取当前图片文件
            current_file = self.image_files[self.current_index]
            original_filename = os.path.basename(current_file)
            
            # 创建新的文件名：原文件名_生长覆盖*集中程度*坏死情况.jpg
            name_without_ext = os.path.splitext(original_filename)[0]
            new_filename = f"{name_without_ext}_{growth}*{concentration}*{necrosis}.jpg"
            new_filepath = os.path.join(self.target_folder, new_filename)
            
            # 复制文件到新位置
            shutil.copy2(current_file, new_filepath)
            
            # 删除原文件
            os.remove(current_file)
            
            # 从列表中移除已处理的文件
            self.image_files.pop(self.current_index)
            
            # 不增加current_index，因为列表已经缩短了
            # 加载下一张图片
            self.load_current_image()
            

            
        except Exception as e:
            messagebox.showerror("错误", f"保存文件时出错: {str(e)}")
    
    def skip_image(self):
        """跳过当前图片"""
        self.current_index += 1
        self.load_current_image()

def main():
    root = tk.Tk()
    app = ImageAnnotator(root)
    root.mainloop()

if __name__ == "__main__":
    main()