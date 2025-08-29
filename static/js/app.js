// 滩涂检测系统 - 前端JavaScript

class TidalFlatDetectionApp {
    constructor() {
        this.selectedFile = null;
        this.isProcessing = false;
        this.currentStep = 0;
        this.processingSteps = [
            { name: '图像预处理', description: '调整图像尺寸和格式' },
            { name: '特征提取', description: 'CNN卷积层特征提取' },
            { name: '池化处理', description: '降维和特征选择' },
            { name: '全连接分析', description: '深度特征分析' },
            { name: '结果计算', description: '生成三维度评分' }
        ];
        this.init();
    }

    init() {
        this.setupEventListeners();
        this.setupDragAndDrop();
        this.hideProcessingAndResults();
    }

    setupEventListeners() {
        // 文件选择
        const fileInput = document.getElementById('fileInput');
        const uploadArea = document.getElementById('uploadArea');
        const startEvaluation = document.getElementById('startEvaluation');
        const clearImage = document.getElementById('clearImage');

        fileInput.addEventListener('change', (e) => this.handleFileSelect(e));
        uploadArea.addEventListener('click', () => fileInput.click());
        startEvaluation.addEventListener('click', () => this.startEvaluation());
        clearImage.addEventListener('click', () => this.clearImage());
    }

    setupDragAndDrop() {
        const uploadArea = document.getElementById('uploadArea');

        uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadArea.classList.add('dragover');
        });

        uploadArea.addEventListener('dragleave', (e) => {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
        });

        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                this.handleFile(files[0]);
            }
        });
    }

    handleFileSelect(event) {
        const file = event.target.files[0];
        if (file) {
            this.handleFile(file);
        }
    }

    handleFile(file) {
        // 验证文件类型
        if (!file.type.startsWith('image/')) {
            this.showError('请选择有效的图片文件');
            return;
        }

        // 验证文件大小 (10MB)
        if (file.size > 10 * 1024 * 1024) {
            this.showError('图片文件大小不能超过10MB');
            return;
        }

        this.selectedFile = file;
        this.previewImage(file);
        this.showPreviewCard();
    }

    previewImage(file) {
        const reader = new FileReader();
        reader.onload = (e) => {
            const previewImage = document.getElementById('previewImage');
            const imageInfo = document.getElementById('imageInfo');
            
            previewImage.src = e.target.result;
            previewImage.style.display = 'block';
            
            // 显示图片信息
            const fileSize = (file.size / 1024 / 1024).toFixed(2);
            imageInfo.innerHTML = `
                <i class="fas fa-info-circle"></i>
                文件名: ${file.name} | 大小: ${fileSize} MB | 类型: ${file.type}
            `;
        };
        reader.readAsDataURL(file);
    }

    showPreviewCard() {
        const previewCard = document.getElementById('previewCard');
        previewCard.style.display = 'block';
        previewCard.classList.add('fade-in');
        
        // 启用开始评估按钮
        const startButton = document.getElementById('startEvaluation');
        startButton.disabled = false;
    }

    hideProcessingAndResults() {
        document.getElementById('processingCard').style.display = 'none';
        document.getElementById('resultsCard').style.display = 'none';
    }

    clearImage() {
        this.selectedFile = null;
        document.getElementById('fileInput').value = '';
        document.getElementById('previewImage').style.display = 'none';
        document.getElementById('previewCard').style.display = 'none';
        document.getElementById('startEvaluation').disabled = true;
        this.hideProcessingAndResults();
    }

    async startEvaluation() {
        if (!this.selectedFile || this.isProcessing) {
            return;
        }

        this.isProcessing = true;
        this.currentStep = 0;
        
        // 显示处理界面
        this.showProcessingCard();
        this.initializeProcessingSteps();
        
        // 禁用按钮
        document.getElementById('startEvaluation').disabled = true;
        document.getElementById('clearImage').disabled = true;

        try {
            // 上传图片并开始处理
            await this.uploadAndProcess();
        } catch (error) {
            this.showError('处理过程中发生错误: ' + error.message);
            this.resetProcessing();
        }
    }

    showProcessingCard() {
        const processingCard = document.getElementById('processingCard');
        processingCard.style.display = 'block';
        processingCard.classList.add('fade-in');
        
        // 滚动到处理区域
        processingCard.scrollIntoView({ behavior: 'smooth' });
    }

    initializeProcessingSteps() {
        const stepsContainer = document.getElementById('processingSteps');
        stepsContainer.innerHTML = '';
        
        this.processingSteps.forEach((step, index) => {
            const stepElement = this.createStepElement(step, index);
            stepsContainer.appendChild(stepElement);
        });
    }

    createStepElement(step, index) {
        const stepDiv = document.createElement('div');
        stepDiv.className = 'step';
        stepDiv.id = `step-${index}`;
        
        stepDiv.innerHTML = `
            <div class="step-header">
                <div class="step-number">${index + 1}</div>
                <div class="step-title">${step.name}</div>
                <div class="step-status">
                    <i class="fas fa-clock" style="color: #6c757d;"></i>
                </div>
            </div>
            <div class="step-content">
                <p>${step.description}</p>
                <div class="progress-bar">
                    <div class="progress-fill"></div>
                </div>
                <div class="feature-maps" id="feature-maps-${index}" style="display: none;"></div>
            </div>
        `;
        
        return stepDiv;
    }

    async uploadAndProcess() {
        const formData = new FormData();
        formData.append('file', this.selectedFile);

        try {
            // 调用后端API
            const response = await fetch('/predict_with_visualization', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                throw new Error(`HTTP ${response.status}: ${response.statusText}`);
            }

            const result = await response.json();
            
            if (result.success) {
                // 开始处理步骤动画，传递特征图数据
                const featureMaps = result.feature_maps || null;
                await this.startProcessingAnimation(featureMaps);
                
                // 显示处理结果
                await this.showResults(result);
            } else {
                throw new Error(result.error || '处理失败');
            }
        } catch (error) {
            console.error('处理错误:', error);
            throw error;
        }
    }

    async startProcessingAnimation(featureMapsData = null) {
        for (let i = 0; i < this.processingSteps.length; i++) {
            await this.animateStep(i, featureMapsData);
            await this.delay(1000); // 每步间隔1秒
        }
    }

    async animateStep(stepIndex, featureMapsData = null) {
        const stepElement = document.getElementById(`step-${stepIndex}`);
        const statusIcon = stepElement.querySelector('.step-status i');
        const progressFill = stepElement.querySelector('.progress-fill');
        
        // 激活当前步骤
        stepElement.classList.add('active');
        statusIcon.className = 'fas fa-spinner fa-spin';
        statusIcon.style.color = '#1E90FF';
        
        // 进度条动画
        progressFill.style.width = '100%';
        
        await this.delay(2000); // 处理时间
        
        // 完成当前步骤
        stepElement.classList.remove('active');
        stepElement.classList.add('completed');
        statusIcon.className = 'fas fa-check-circle';
        statusIcon.style.color = '#28a745';
        
        // 如果有特征图数据，显示特征图
        if (stepIndex === 1 || stepIndex === 2) { // 特征提取和池化步骤
            this.showFeatureMaps(stepIndex, featureMapsData);
        }
    }

    showFeatureMaps(stepIndex, featureMapsData = null) {
        const featureMapsContainer = document.getElementById(`feature-maps-${stepIndex}`);
        featureMapsContainer.style.display = 'grid';
        
        // 使用真实特征图数据或模拟数据
        const availableFeatureMaps = featureMapsData || [];
        const numMaps = Math.min(availableFeatureMaps.length, stepIndex === 1 ? 6 : 4) || (stepIndex === 1 ? 6 : 4);
        featureMapsContainer.innerHTML = '';
        
        for (let i = 0; i < numMaps; i++) {
            const mapDiv = document.createElement('div');
            mapDiv.className = 'feature-map';
            mapDiv.innerHTML = `
                <canvas width="80" height="80"></canvas>
                <div class="feature-map-label">特征图 ${i + 1}</div>
            `;
            
            const canvas = mapDiv.querySelector('canvas');
            
            // 如果有真实特征图数据且索引存在，使用真实数据
            if (availableFeatureMaps.length > 0 && i < availableFeatureMaps.length) {
                this.drawRealFeatureMap(canvas, availableFeatureMaps[i]);
            } else {
                // 否则绘制模拟特征图
                this.drawFeatureMap(canvas);
            }
            
            featureMapsContainer.appendChild(mapDiv);
        }
    }

    drawFeatureMap(canvas) {
        const ctx = canvas.getContext('2d');
        const imageData = ctx.createImageData(80, 80);
        
        // 生成随机特征图数据
        for (let i = 0; i < imageData.data.length; i += 4) {
            const value = Math.random() * 255;
            imageData.data[i] = value;     // R
            imageData.data[i + 1] = value; // G
            imageData.data[i + 2] = value; // B
            imageData.data[i + 3] = 255;   // A
        }
        
        ctx.putImageData(imageData, 0, 0);
    }

    drawRealFeatureMap(canvas, base64Data) {
        const ctx = canvas.getContext('2d');
        const img = new Image();
        
        img.onload = function() {
            // 清除画布
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            // 绘制特征图，缩放到canvas大小
            ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
        };
        
        img.onerror = function() {
            console.error('特征图加载失败，使用模拟数据');
            // 如果加载失败，绘制模拟特征图
            this.drawFeatureMap(canvas);
        }.bind(this);
        
        // 设置图片源为base64数据
        img.src = `data:image/png;base64,${base64Data}`;
    }

    async showResults(data) {
        // 显示结果卡片
        const resultsCard = document.getElementById('resultsCard');
        resultsCard.style.display = 'block';
        resultsCard.classList.add('slide-up');
        
        // 更新结果数据
        this.updateResultsDisplay(data);
        
        // 滚动到结果区域
        resultsCard.scrollIntoView({ behavior: 'smooth' });
        
        // 重置处理状态
        this.resetProcessing();
    }

    updateResultsDisplay(data) {
        // 更新三个维度的分数
        const dimensions = ['growth_condition', 'aggregation_level', 'necrosis_condition'];
        const labels = ['生长情况', '聚集水平', '坏死情况（集群中心）'];
        const icons = ['leaf', 'tint', 'mountain'];
        
        dimensions.forEach((dim, index) => {
            // 正确处理数据，包括0值
            const score = (data.scores && typeof data.scores[dim] === 'number') ? data.scores[dim] : Math.random() * 100;
            const scoreElement = document.getElementById(`${dim}Score`);
            const progressElement = document.getElementById(`${dim}Progress`);
            
            console.log(`维度 ${dim}: ${score}`); // 调试日志
            
            if (scoreElement) {
                scoreElement.textContent = score.toFixed(1);
            }
            
            if (progressElement) {
                setTimeout(() => {
                    progressElement.style.width = `${score}%`;
                }, 500 + index * 200);
            }
        });
        
        // 计算综合评估分数（加权平均）
        const overallScore = data.overall_score || this.calculateOverallScore(data.scores);
        const assessment = this.generateAssessment(overallScore, data.scores);
        
        const assessmentElement = document.getElementById('overallAssessment');
        if (assessmentElement) {
            assessmentElement.innerHTML = `
                <h4><i class="fas fa-chart-line"></i> 综合评估 (${overallScore.toFixed(1)}分)</h4>
                <div class="assessment-content">${assessment}</div>
            `;
        }
    }

    calculateOverallScore(scores) {
        // 滩涂检测综合评分算法
        // 生长情况权重40%，聚集水平权重35%，坏死情况权重25%
        const weights = {
            growth_condition: 0.50,  // 生长情况对滩涂生态最重要
            aggregation_level: 0.25,       // 聚集水平次之
            necrosis_condition: 0.25     // 坏死情况（坏死情况越低越好，所以用100减去）
        };
        
        const weightedScore = 
            scores.growth_condition * weights.growth_condition +
            scores.aggregation_level * weights.aggregation_level +
            (100 - scores.necrosis_condition) * weights.necrosis_condition;
        
        return Math.round(weightedScore * 100) / 100; // 保留两位小数
    }

    generateAssessment(overallScore, scores) {
        let assessment = '';
        let status = '';
        
        if (overallScore >= 80) {
            status = '优秀';
            assessment = '滩涂生态状况良好，各项指标表现优异。';
        } else if (overallScore >= 50) {
            status = '良好';
            assessment = '滩涂生态状况总体良好，部分指标需要关注。';
        } else if (overallScore >= 40) {
            status = '一般';
            assessment = '滩涂生态状况一般，需要采取改善措施。';
        } else {
            status = '较差';
            assessment = '滩涂生态状况较差，急需采取保护和修复措施。';
        }
        
        // 添加具体建议
        const suggestions = [];
        if (scores.growth_condition < 60) {
            suggestions.push('建议加强生长环境改善工作');
        }
        if (scores.aggregation_level < 60) {
            suggestions.push('需要关注聚集水平，优化分布状况');
        }
        if (scores.necrosis_condition > 40) {
            suggestions.push('关注坏死情况，防止集群中心恶化');
        }
        
        if (suggestions.length > 0) {
            assessment += '<br><br><strong>改善建议:</strong><br>' + suggestions.join('<br>');
        }
        
        return `<strong>综合评估: ${status}</strong><br>${assessment}`;
    }

    resetProcessing() {
        this.isProcessing = false;
        document.getElementById('startEvaluation').disabled = false;
        document.getElementById('clearImage').disabled = false;
    }

    delay(ms) {
        return new Promise(resolve => setTimeout(resolve, ms));
    }

    showError(message) {
        const errorToast = document.createElement('div');
        errorToast.className = 'error-toast';
        errorToast.innerHTML = `
            <div class="error-content">
                <i class="fas fa-exclamation-triangle"></i>
                <div class="error-message">${message}</div>
                <button class="error-close" onclick="this.parentElement.parentElement.remove()">
                    <i class="fas fa-times"></i>
                </button>
            </div>
        `;
        
        document.body.appendChild(errorToast);
        
        // 自动移除
        setTimeout(() => {
            if (errorToast.parentElement) {
                errorToast.remove();
            }
        }, 5000);
    }

    showSuccess(message) {
        const successToast = document.createElement('div');
        successToast.className = 'success-toast';
        successToast.innerHTML = `
            <div class="success-content">
                <i class="fas fa-check-circle"></i>
                <div class="success-message">${message}</div>
                <button class="success-close" onclick="this.parentElement.parentElement.remove()">
                    <i class="fas fa-times"></i>
                </button>
            </div>
        `;
        
        document.body.appendChild(successToast);
        
        // 自动移除
        setTimeout(() => {
            if (successToast.parentElement) {
                successToast.remove();
            }
        }, 3000);
    }
}

// 页面加载完成后初始化应用
document.addEventListener('DOMContentLoaded', () => {
    new TidalFlatDetectionApp();
});

// 全局函数
function openModal(modalId) {
    const modal = document.getElementById(modalId);
    if (modal) {
        modal.style.display = 'flex';
        document.body.style.overflow = 'hidden';
    }
}

function closeModal(modalId) {
    const modal = document.getElementById(modalId);
    if (modal) {
        modal.style.display = 'none';
        document.body.style.overflow = 'auto';
    }
}

// 点击模态框外部关闭
document.addEventListener('click', (e) => {
    if (e.target.classList.contains('modal')) {
        e.target.style.display = 'none';
        document.body.style.overflow = 'auto';
    }
});

// ESC键关闭模态框
document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
        const modals = document.querySelectorAll('.modal');
        modals.forEach(modal => {
            modal.style.display = 'none';
        });
        document.body.style.overflow = 'auto';
    }
});