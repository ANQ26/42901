# 轻量化智能陪护系统

一个以多模态大模型与边缘计算为核心技术的轻量化智能陪护系统，专为老年人居家陪护设计。

## 系统概述

本系统以轻量化多模态大模型为核心，融合边缘计算、计算机视觉与语音交互技术，搭载于低成本嵌入式硬件终端，可实时感知老人动作姿态、语音指令与环境状态，通过本地边缘算力实现无需云端依赖的实时响应。

### 核心特性

- **轻量化多模态大模型**：采用量化和PEFT技术，支持在边缘设备上运行
- **本地边缘计算**：无需云端依赖，实时响应，保护隐私
- **多模态感知**：融合视觉、语音、传感器数据
- **隐私安全**：联邦学习框架，差分隐私保护
- **低成本硬件**：支持Raspberry Pi、Jetson Nano等低成本嵌入式设备

## 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        应用层 (Application Layer)                 │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌───────────┐│
│  │ 异常预警系统 │ │ 情感陪伴对话 │ │ 健康监测模块 │ │ 智能家居  ││
│  └─────────────┘ └─────────────┘ └─────────────┘ └───────────┘│
├─────────────────────────────────────────────────────────────────┤
│                      多模态融合层 (Fusion Layer)                 │
│  ┌─────────────────────────────────────────────────────────────┐│
│  │              多模态大模型 + 情感分析 + 决策引擎              ││
│  └─────────────────────────────────────────────────────────────┘│
├─────────────────────────────────────────────────────────────────┤
│                      感知层 (Perception Layer)                   │
│  ┌─────────────┐ ┌─────────────┐ ┌───────────────────────────┐│
│  │  计算机视觉  │ │  语音交互   │ │      传感器数据采集        ││
│  │ 姿态识别    │ │ ASR + TTS   │ │ 环境状态 + 健康指标        ││
│  └─────────────┘ └─────────────┘ └───────────────────────────┘│
├─────────────────────────────────────────────────────────────────┤
│                      边缘计算层 (Edge Layer)                     │
│  ┌─────────────┐ ┌─────────────┐ ┌───────────────────────────┐│
│  │  ONNX推理   │ │ 模型量化    │ │      联邦学习框架          ││
│  │ 模型剪枝    │ │ 知识蒸馏    │ │ 差分隐私 + 安全聚合        ││
│  └─────────────┘ └─────────────┘ └───────────────────────────┘│
├─────────────────────────────────────────────────────────────────┤
│                      硬件层 (Hardware Layer)                     │
│  ┌─────────────────────────────────────────────────────────────┐│
│  │  Raspberry Pi | Jetson Nano | 低成本摄像头 | 麦克风阵列    ││
│  └─────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────┘
```

## 核心功能模块

### 1. 多模态大模型模块 (`src/models/`)

**功能特性：**
- 支持轻量化多模态模型（Qwen-VL、LLaVA等）
- 4/8位量化支持，显著减少内存占用
- PEFT/LoRA适配器，支持高效微调
- 多模态融合引擎，融合文本、图像、音频特征

**关键文件：**
- `multimodal_model.py` - 轻量化多模态模型核心实现
- `multimodal_fusion.py` - 多模态融合引擎

### 2. 计算机视觉模块 (`src/vision/`)

**功能特性：**
- 实时姿态估计（MediaPipe Pose）
- 活动识别（站立、行走、坐着、躺着、跌倒等）
- 人脸检测和表情识别
- 物体检测（YOLOv5n）
- 手势识别

**关键文件：**
- `vision_engine.py` - 视觉引擎核心
- `activity_recognition.py` - 活动和手势识别

**支持的活动类型：**
- 正常活动：站立、行走、坐着、躺着、抬手、转身
- 异常活动：跌倒、长时间静止、异常步态、剧烈摇晃

### 3. 语音交互模块 (`src/audio/`)

**功能特性：**
- 语音识别（Whisper）
- 语音合成（TTS）
- 唤醒词检测（"小护"）
- 实时流式识别

**关键文件：**
- `audio_engine.py` - 音频引擎核心

### 4. 边缘计算引擎 (`src/edge/`)

**功能特性：**
- ONNX模型导出和推理
- 动态/静态量化
- 模型剪枝
- 知识蒸馏
- 多种推理后端支持（ONNX Runtime、TensorFlow Lite、OpenVINO、PyTorch）

**关键文件：**
- `inference_engine.py` - 边缘推理引擎

### 5. 异常行为预警系统 (`src/monitoring/`)

**功能特性：**
- 跌倒检测与预警
- 长时间静止检测
- 异常步态识别
- 多级告警机制（警告、紧急、严重）
- 紧急联系人通知
- 告警冷却机制

**关键文件：**
- `alert_system.py` - 告警系统核心

### 6. 情感陪伴对话系统 (`src/conversation/`)

**功能特性：**
- 多轮对话管理
- 情感分析与共情回应
- 日常问候与话题推荐
- 提醒功能（吃药、休息、活动等）
- 对话历史记录

**关键文件：**
- `conversation_manager.py` - 对话管理器

**支持的情感类型：**
- 开心、悲伤、焦虑、孤独、疲惫、平静、愤怒

### 7. 健康数据监测模块 (`src/monitoring/`)

**功能特性：**
- 生命体征估算（心率、呼吸频率）
- 活动水平监测
- 异常阈值告警
- 每日健康报告
- 数据持久化存储

**关键文件：**
- `health_monitor.py` - 健康监测器

### 8. 智能家居联动接口 (`src/smart_home/`)

**功能特性：**
- MQTT协议支持
- 设备状态管理
- 场景模式控制
- 语音控制
- 手势控制

**支持的设备类型：**
- 智能灯、空调、窗帘、门锁、摄像头、紧急按钮

**预设场景模式：**
- 回家模式、睡眠模式、紧急模式、观影模式

**关键文件：**
- `smart_home_hub.py` - 智能家居中心

### 9. 联邦学习框架 (`src/federated/`)

**功能特性：**
- 联邦平均算法
- 差分隐私保护
- 安全聚合
- 客户端-服务器架构
- 隐私预算管理

**关键文件：**
- `federated_learning.py` - 联邦学习管理器

## 项目结构

```
42901/
├── src/
│   ├── __init__.py
│   ├── config.py              # 系统配置
│   ├── main.py                # 主应用入口
│   ├── models/                # 多模态模型模块
│   │   ├── __init__.py
│   │   ├── multimodal_model.py
│   │   └── multimodal_fusion.py
│   ├── vision/                # 计算机视觉模块
│   │   ├── __init__.py
│   │   ├── vision_engine.py
│   │   └── activity_recognition.py
│   ├── audio/                 # 语音交互模块
│   │   ├── __init__.py
│   │   └── audio_engine.py
│   ├── edge/                  # 边缘计算模块
│   │   ├── __init__.py
│   │   └── inference_engine.py
│   ├── monitoring/            # 监测模块
│   │   ├── __init__.py
│   │   ├── alert_system.py
│   │   └── health_monitor.py
│   ├── conversation/          # 对话模块
│   │   ├── __init__.py
│   │   └── conversation_manager.py
│   ├── smart_home/            # 智能家居模块
│   │   ├── __init__.py
│   │   └── smart_home_hub.py
│   ├── federated/             # 联邦学习模块
│   │   ├── __init__.py
│   │   └── federated_learning.py
│   └── utils/                 # 工具模块
│       ├── __init__.py
│       ├── logger.py
│       └── helpers.py
├── data/                      # 数据目录
├── models/                    # 模型目录
├── logs/                      # 日志目录
├── requirements.txt           # Python依赖
├── .gitignore
├── LICENSE
└── README.md
```

## 快速开始

### 环境要求

- Python 3.8+
- PyTorch 2.0+
- 可选：CUDA 11.8+（GPU加速）

### 安装依赖

```bash
pip install -r requirements.txt
```

### 基本使用

```python
from src.main import create_system

# 创建系统实例
system = create_system()

# 初始化系统
if system.initialize():
    print("系统初始化成功")
    
    # 启动系统
    if system.start():
        print("系统已启动")
        
        # 发送消息进行对话
        response = system.send_message("你好，小护")
        print(f"系统回应: {response['response']}")
        
        # 获取系统状态
        status = system.get_status()
        print(f"系统状态: {status}")
        
        # 停止系统
        system.stop()
```

### 命令行启动

```bash
# 启动系统
python -m src.main

# 启动API服务器
python -m src.main --api --port 8000

# 调试模式
python -m src.main --debug
```

## 配置说明

系统配置位于 `src/config.py`，可通过 `SystemConfig` 类进行配置。

### 主要配置项

**模型配置：**
- `model_name`: 使用的模型名称
- `use_quantization`: 是否启用量化
- `quantization_bits`: 量化位数（4或8）
- `use_peft`: 是否使用PEFT/LoRA

**视觉配置：**
- `confidence_threshold`: 置信度阈值
- `camera_index`: 摄像头索引
- `frame_width/frame_height`: 帧尺寸

**音频配置：**
- `asr_model`: 语音识别模型
- `tts_model`: 语音合成模型
- `wake_word`: 唤醒词

**告警配置：**
- `alert_threshold`: 告警阈值
- `alert_cooldown`: 告警冷却时间（秒）
- `emergency_contacts`: 紧急联系人列表

## 技术亮点

### 1. 轻量化设计
- 模型量化：4/8位量化，内存占用减少75%+
- 模型剪枝：自动移除冗余参数
- 知识蒸馏：大模型指导小模型训练
- ONNX优化：跨平台推理加速

### 2. 隐私保护
- 本地边缘推理：数据不上传云端
- 联邦学习：模型聚合，数据不出本地
- 差分隐私：添加噪声保护敏感信息
- 安全聚合：加密梯度传输

### 3. 多模态融合
- 视觉+语音+文本多模态输入
- 实时情感分析
- 上下文理解
- 个性化对话

### 4. 低成本硬件支持
- 支持Raspberry Pi 4/5
- 支持Jetson Nano/Xavier
- 单目摄像头即可运行
- 普通麦克风阵列

## 解决的痛点问题

| 传统问题 | 本系统解决方案 |
|---------|--------------|
| 智能化不足 | 多模态大模型+实时感知 |
| 隐私泄露 | 边缘计算+联邦学习+差分隐私 |
| 网络依赖强 | 纯本地推理，无需云端 |
| 成本高昂 | 支持低成本嵌入式硬件 |
| 响应延迟 | 边缘优化，毫秒级响应 |

## 扩展开发

### 添加新设备

```python
from src.smart_home.smart_home_hub import SmartHomeHub

hub = SmartHomeHub()
hub.initialize()

# 注册新设备
hub.get_controller().register_device(
    device_id="new_device_1",
    device_name="我的新设备",
    device_type="light"  # 或自定义类型
)
```

### 添加新场景

```python
from src.smart_home.smart_home_hub import SmartHomeHub

hub = SmartHomeHub()
hub.initialize()

# 创建新场景
hub.get_scene_manager().create_scene(
    scene_id="my_scene",
    scene_name="我的场景",
    description="自定义场景",
    device_states={
        "light_living": {"power": True, "brightness": 70},
        "ac_living": {"power": True, "temperature": 26}
    }
)
```

### 自定义告警规则

```python
from src.monitoring.alert_system import AlertSystem, AlertRule

alert_system = AlertSystem()
alert_system.initialize()

# 注册告警处理器
def my_alert_handler(event):
    print(f"自定义告警: {event.message}")

alert_system.get_handler().register_handler("fall", my_alert_handler)
```

## 许可证

MIT License - 详见 [LICENSE](LICENSE) 文件。

## 联系方式

如有问题或建议，请提交 Issue 或 Pull Request。
