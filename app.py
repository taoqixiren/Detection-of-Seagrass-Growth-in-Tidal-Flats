#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
滩涂检测系统Flask后端API
提供图片上传、预测和可视化接口
"""

import os
import sys
import json
import base64
from io import BytesIO
from datetime import datetime
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
import torch
import numpy as np
from PIL import Image
import traceback

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 导入推理模块
try:
    from inference import TidalFlatInference
except ImportError as e:
    print(f"Warning: Could not import inference module: {e}")
    TidalFlatInference = None

try:
    from config import config
except ImportError as e:
    print(f"Warning: Could not import config module: {e}")
    config = None

# 创建Flask应用
app = Flask(__name__, 
           static_folder='static',
           template_folder='templates')
CORS(app)  # 允许跨域请求

# 配置
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB最大文件大小
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# 创建上传目录
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# 允许的文件扩展名
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

def allowed_file(filename):
    """检查文件扩展名是否允许"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def image_to_base64(image):
    """将PIL Image转换为base64字符串"""
    buffered = BytesIO()
    image.save(buffered, format="JPEG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return f"data:image/jpeg;base64,{img_str}"

def base64_to_image(base64_str):
    """将base64字符串转换为PIL Image"""
    # 移除data:image/jpeg;base64,前缀
    if base64_str.startswith('data:image'):
        base64_str = base64_str.split(',')[1]
    
    image_data = base64.b64decode(base64_str)
    image = Image.open(BytesIO(image_data))
    return image

# 初始化推理模型
inference_model = None

def initialize_model():
    """初始化CNN推理模型"""
    global inference_model
    if TidalFlatInference is None:
        print("TidalFlatInference类未导入，使用模拟模式")
        return False
    try:
        inference_model = TidalFlatInference()
        print("CNN模型初始化成功")
        return True
    except Exception as e:
        print(f"模型初始化失败: {e}")
        traceback.print_exc()
        return False

def get_inference():
    """获取推理模型实例"""
    global inference_model
    if inference_model is None:
        if not initialize_model():
            raise Exception("模型初始化失败")
    return inference_model

def predict_image(image, with_visualization=False):
    """预测图片"""
    try:
        inference = get_inference()
        
        if with_visualization:
            result = inference.predict_with_visualization(image)
            if result['success']:
                return {
                    'success': True,
                    'scores': result['scores'],
                    'feature_maps': result['feature_maps'],
                    'device': result['device']
                }
            else:
                return result
        else:
            scores = inference.predict(image)
            return {
                'success': True,
                'scores': scores,
                'device': str(inference.device)
            }
            
    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }

@app.route('/')
def index():
    """主页"""
    return render_template('index.html')

@app.route('/api/health')
def health_check():
    """健康检查接口"""
    try:
        # 检查模型是否可用
        inference = get_inference()
        return jsonify({
            'status': 'healthy',
            'model_loaded': True,
            'device': str(inference.device),
            'model_path': inference.model_path,
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'model_loaded': False,
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }), 500

@app.route('/api/upload', methods=['POST'])
def upload_file():
    """文件上传接口"""
    try:
        # 检查是否有文件
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': '没有选择文件'}), 400
        
        file = request.files['file']
        
        # 检查文件名
        if file.filename == '':
            return jsonify({'success': False, 'error': '没有选择文件'}), 400
        
        # 检查文件类型
        if not allowed_file(file.filename):
            return jsonify({
                'success': False, 
                'error': f'不支持的文件类型。支持的格式: {", ".join(ALLOWED_EXTENSIONS)}'
            }), 400
        
        # 保存文件
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{timestamp}_{file.filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # 转换为base64用于前端显示
        image = Image.open(filepath)
        image_base64 = image_to_base64(image)
        
        return jsonify({
            'success': True,
            'filename': filename,
            'filepath': filepath,
            'image_base64': image_base64,
            'image_size': image.size,
            'message': '文件上传成功'
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'文件上传失败: {str(e)}'
        }), 500

@app.route('/api/predict', methods=['POST'])
def predict():
    """图片预测接口"""
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'success': False, 'error': '没有接收到数据'}), 400
        
        # 获取图片数据
        if 'image_base64' in data:
            # 从base64解码图片
            image = base64_to_image(data['image_base64'])
        elif 'filepath' in data:
            # 从文件路径加载图片
            filepath = data['filepath']
            if not os.path.exists(filepath):
                return jsonify({'success': False, 'error': '图片文件不存在'}), 400
            image = Image.open(filepath)
        else:
            return jsonify({'success': False, 'error': '没有提供图片数据'}), 400
        
        # 进行预测
        if inference_model is not None:
            result = predict_image(image, with_visualization=False)
        else:
            # 使用模拟数据
            print("使用模拟数据进行演示")
            result = {
                 'success': True,
                 'scores': {
                     'growth_condition': np.random.uniform(60, 95),
                     'aggregation_level': np.random.uniform(55, 90),
                     'necrosis_condition': np.random.uniform(50, 85)
                 },
                 'device': 'cpu (模拟模式)'
             }
            # 计算综合评分
            scores = result['scores']
            result['overall_score'] = (scores['growth_condition'] + scores['aggregation_level'] + scores['necrosis_condition']) / 3
        
        if result['success']:
            return jsonify({
                'success': True,
                'scores': result['scores'],
                'overall_score': result.get('overall_score', 
                    (result['scores']['growth_condition'] + result['scores']['aggregation_level'] + result['scores']['necrosis_condition']) / 3),
                'device': result['device'],
                'timestamp': datetime.now().isoformat()
            })
        else:
            return jsonify({
                'success': False,
                'error': result['error']
            }), 500
            
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'预测失败: {str(e)}'
        }), 500

@app.route('/predict_with_visualization', methods=['POST'])
def predict_with_visualization():
    """带可视化的图片预测接口"""
    try:
        # 检查是否有文件上传
        if 'file' in request.files:
            file = request.files['file']
            
            # 检查文件
            if file.filename == '':
                return jsonify({'success': False, 'error': '没有选择文件'}), 400
            
            if not allowed_file(file.filename):
                return jsonify({
                    'success': False, 
                    'error': f'不支持的文件类型。支持的格式: {", ".join(ALLOWED_EXTENSIONS)}'
                }), 400
            
            # 直接从内存中读取图片
            image = Image.open(file.stream)
        else:
            # 尝试从JSON数据获取
            data = request.get_json()
            
            if not data:
                return jsonify({'success': False, 'error': '没有接收到数据'}), 400
            
            # 获取图片数据
            if 'image_base64' in data:
                # 从base64解码图片
                image = base64_to_image(data['image_base64'])
            elif 'filepath' in data:
                # 从文件路径加载图片
                filepath = data['filepath']
                if not os.path.exists(filepath):
                    return jsonify({'success': False, 'error': '图片文件不存在'}), 400
                image = Image.open(filepath)
            else:
                return jsonify({'success': False, 'error': '没有提供图片数据'}), 400
        
        # 进行预测（带可视化）
        if inference_model is not None:
            result = predict_image(image, with_visualization=True)
        else:
            # 使用模拟数据
            print("使用模拟数据进行演示")
            growth_score = np.random.uniform(60, 95)
            aggregation_score = np.random.uniform(55, 90)
            necrosis_score = np.random.uniform(50, 85)
            
            result = {
                'success': True,
                'scores': {
                    'growth_condition': growth_score,
                    'aggregation_level': aggregation_score,
                    'necrosis_condition': necrosis_score
                },
                'feature_maps': [],
                'device': 'cpu (模拟模式)'
            }
            # 计算综合评分
            scores = result['scores']
            result['overall_score'] = (scores['growth_condition'] + scores['aggregation_level'] + scores['necrosis_condition']) / 3
            
            print(f"生成的模拟数据: 生长情况={growth_score:.2f}, 聚集水平={aggregation_score:.2f}, 坏死情况={necrosis_score:.2f}")
            print(f"综合评分: {result['overall_score']:.2f}")
        
        if result['success']:
            return jsonify({
                'success': True,
                'scores': result['scores'],
                'overall_score': result.get('overall_score', 
                    (result['scores']['growth_condition'] + result['scores']['aggregation_level'] + result['scores']['necrosis_condition']) / 3),
                'feature_maps': result['feature_maps'],
                'device': result['device'],
                'timestamp': datetime.now().isoformat()
            })
        else:
            return jsonify({
                'success': False,
                'error': result['error']
            }), 500
            
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'预测失败: {str(e)}'
        }), 500

@app.route('/api/model_info')
def model_info():
    """获取模型信息"""
    try:
        inference = get_inference()
        
        # 计算模型参数数量
        total_params = sum(p.numel() for p in inference.model.parameters())
        trainable_params = sum(p.numel() for p in inference.model.parameters() if p.requires_grad)
        
        return jsonify({
            'success': True,
            'model_info': {
                'model_path': inference.model_path,
                'device': str(inference.device),
                'total_parameters': total_params,
                'trainable_parameters': trainable_params,
                'image_size': config.IMAGE_SIZE,
                'input_channels': config.INPUT_CHANNELS,
                'output_size': config.OUTPUT_SIZE,
                'conv_layers': len(config.CONV_LAYERS),
                'hidden_layers': config.HIDDEN_LAYERS
            }
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'获取模型信息失败: {str(e)}'
        }), 500

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """提供上传文件的访问"""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.errorhandler(413)
def too_large(e):
    """文件过大错误处理"""
    return jsonify({
        'success': False,
        'error': '文件过大，最大支持16MB'
    }), 413

@app.errorhandler(404)
def not_found(e):
    """404错误处理"""
    return jsonify({
        'success': False,
        'error': '接口不存在'
    }), 404

@app.errorhandler(500)
def internal_error(e):
    """500错误处理"""
    return jsonify({
        'success': False,
        'error': '服务器内部错误'
    }), 500

if __name__ == '__main__':
    print("启动滩涂检测系统后端服务...")
    
    if config:
        print(f"模型路径: {config.BEST_MODEL_PATH}")
        print(f"设备: {config.get_device()}")
        
        # 检查模型文件是否存在
        if not os.path.exists(config.BEST_MODEL_PATH):
            print(f"警告: 模型文件不存在 {config.BEST_MODEL_PATH}")
            print("请先训练模型或确保模型文件路径正确")
    else:
        print("警告: 配置文件未加载")
    
    print("访问地址: http://localhost:8080")
    
    # 预初始化模型
    initialize_model()
    
    app.run(debug=True, host='0.0.0.0', port=8080)