# 滩涂检测项目部署指南

本文档详细说明如何在其他设备上部署和运行滩涂检测项目。

## 系统要求

- Python 3.8 或更高版本
- Git
- 至少 4GB 内存
- 支持 CUDA 的 GPU（可选，用于加速训练）

## 部署步骤

### 1. 克隆项目

```bash
git clone git@github.com:taoqixiren/-.git
cd -
```

或者使用 HTTPS：

```bash
git clone https://github.com/taoqixiren/-.git
cd -
```

### 2. 创建虚拟环境

推荐使用虚拟环境来隔离项目依赖：

```bash
# 使用 venv
python -m venv venv

# 激活虚拟环境
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

或者使用 conda：

```bash
conda create -n tidal_detection python=3.8
conda activate tidal_detection
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### 4. 配置项目

检查并根据需要修改 `config.py` 文件中的配置：

- `IMAGE_SIZE`: 图像处理尺寸
- `BATCH_SIZE`: 批处理大小
- `LEARNING_RATE`: 学习率
- 其他训练参数

### 5. 准备数据

如果需要训练新模型：

1. 将训练图像放入相应目录
2. 使用 `image_annotator.py` 进行图像标注
3. 运行 `data_augmentation.py` 进行数据增强

### 6. 运行项目

#### 6.1 训练模型（可选）

如果需要重新训练模型：

```bash
python cnn_training.py
```

#### 6.2 启动 Web 应用

```bash
python app.py
```

应用将在 `http://localhost:5000` 启动。

#### 6.3 使用推理脚本

对单个图像进行推理：

```bash
python inference.py --image_path /path/to/your/image.jpg
```

## 目录结构说明

```
滩涂检测/
├── app.py                 # Flask Web 应用主文件
├── cnn_training.py        # CNN 模型训练脚本
├── config.py              # 配置文件
├── data_augmentation.py   # 数据增强脚本
├── image_annotator.py     # 图像标注工具
├── inference.py           # 推理脚本
├── best_model.pth         # 训练好的模型文件
├── requirements.txt       # Python 依赖列表
├── static/                # 静态文件（CSS, JS）
├── templates/             # HTML 模板
├── uploads/               # 上传文件目录
├── augmented_images/      # 增强后的图像
└── logs/                  # 训练日志
```

## 常见问题

### 1. 内存不足

如果遇到内存不足问题，可以：

- 减小 `config.py` 中的 `BATCH_SIZE`
- 减小 `IMAGE_SIZE`
- 关闭其他占用内存的应用

### 2. CUDA 相关错误

如果没有 GPU 或 CUDA 环境：

- 确保 PyTorch 安装的是 CPU 版本
- 在 `config.py` 中设置使用 CPU

### 3. 端口占用

如果 5000 端口被占用，可以修改 `app.py` 中的端口设置：

```python
if __name__ == '__main__':
    app.run(debug=True, port=8080)  # 改为其他端口
```

### 4. 权限问题

确保有足够的权限读写项目目录，特别是 `uploads/` 和 `logs/` 目录。

## 生产环境部署

### 使用 Gunicorn（推荐）

```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

### 使用 Docker

创建 `Dockerfile`：

```dockerfile
FROM python:3.8-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 5000
CMD ["python", "app.py"]
```

构建和运行：

```bash
docker build -t tidal-detection .
docker run -p 5000:5000 tidal-detection
```

## 技术支持

如果在部署过程中遇到问题，请检查：

1. Python 版本是否符合要求
2. 所有依赖是否正确安装
3. 配置文件是否正确设置
4. 日志文件中的错误信息

更多技术细节请参考项目中的其他文档文件。