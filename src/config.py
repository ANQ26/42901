import os
from pathlib import Path
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from typing_extensions import Literal

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
CONFIG_DIR = PROJECT_ROOT / "config"
LOGS_DIR = PROJECT_ROOT / "logs"

for dir_path in [DATA_DIR, MODELS_DIR, CONFIG_DIR, LOGS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)


class ModelConfig(BaseModel):
    model_name: str = Field(default="Qwen/Qwen-VL-Chat-Int4")
    use_quantization: bool = Field(default=True)
    quantization_bits: int = Field(default=4, ge=4, le=8)
    use_peft: bool = Field(default=True)
    lora_r: int = Field(default=8)
    lora_alpha: int = Field(default=32)
    lora_dropout: float = Field(default=0.05)
    max_seq_length: int = Field(default=2048)
    device: str = Field(default="cuda")
    use_cpu: bool = Field(default=False)


class VisionConfig(BaseModel):
    pose_model: str = Field(default="mediapipe_pose")
    confidence_threshold: float = Field(default=0.5)
    camera_index: int = Field(default=0)
    frame_width: int = Field(default=640)
    frame_height: int = Field(default=480)
    fps: int = Field(default=30)
    enable_pose_tracking: bool = Field(default=True)
    enable_face_detection: bool = Field(default=True)
    enable_object_detection: bool = Field(default=True)


class AudioConfig(BaseModel):
    asr_model: str = Field(default="openai/whisper-small")
    tts_model: str = Field(default="tts_models/zh-CN/baker/tacotron2-DDC-GST")
    sample_rate: int = Field(default=16000)
    channels: int = Field(default=1)
    silence_threshold: int = Field(default=500)
    chunk_size: int = Field(default=1024)
    language: str = Field(default="zh")
    enable_wake_word: bool = Field(default=True)
    wake_word: str = Field(default="小护")


class EdgeConfig(BaseModel):
    inference_backend: Literal["onnx", "tflite", "openvino", "torch"] = Field(default="onnx")
    optimize_for_edge: bool = Field(default=True)
    enable_onnx_quantization: bool = Field(default=True)
    enable_pruning: bool = Field(default=True)
    pruning_ratio: float = Field(default=0.3)
    enable_knowledge_distillation: bool = Field(default=True)
    use_npu: bool = Field(default=False)
    npu_device: Optional[str] = Field(default=None)
    max_batch_size: int = Field(default=1)
    inference_timeout: float = Field(default=5.0)


class MonitoringConfig(BaseModel):
    abnormal_behaviors: List[str] = Field(default_factory=lambda: [
        "跌倒", "长时间静止", "异常步态", "剧烈摇晃", "突然倒地"
    ])
    alert_threshold: float = Field(default=0.8)
    alert_cooldown: int = Field(default=60)
    emergency_contacts: List[Dict[str, str]] = Field(default_factory=list)
    enable_sms_alert: bool = Field(default=False)
    enable_phone_call: bool = Field(default=False)
    enable_app_push: bool = Field(default=True)
    health_monitoring_interval: int = Field(default=300)
    vital_signs: List[str] = Field(default_factory=lambda: [
        "心率", "呼吸频率", "活动量"
    ])


class ConversationConfig(BaseModel):
    personality: str = Field(default="亲切、耐心、有同理心的陪护者")
    max_history: int = Field(default=10)
    response_timeout: float = Field(default=10.0)
    enable_emotion_recognition: bool = Field(default=True)
    emotion_threshold: float = Field(default=0.6)
    supported_emotions: List[str] = Field(default_factory=lambda: [
        "开心", "悲伤", "焦虑", "孤独", "疲惫", "平静"
    ])
    daily_check_in_time: str = Field(default="08:00")
    enable_reminders: bool = Field(default=True)


class SmartHomeConfig(BaseModel):
    mqtt_broker: str = Field(default="localhost")
    mqtt_port: int = Field(default=1883)
    mqtt_keepalive: int = Field(default=60)
    supported_devices: List[str] = Field(default_factory=lambda: [
        "智能灯", "空调", "窗帘", "门锁", "摄像头", "紧急按钮"
    ])
    enable_voice_control: bool = Field(default=True)
    enable_gesture_control: bool = Field(default=True)
    scene_modes: Dict[str, Dict[str, Any]] = Field(default_factory=lambda: {
        "回家模式": {"灯光": "开启", "空调": "自动"},
        "睡眠模式": {"灯光": "关闭", "窗帘": "关闭"},
        "紧急模式": {"所有灯光": "开启", "警报": "触发"}
    })


class FederatedConfig(BaseModel):
    enable_federated_learning: bool = Field(default=True)
    server_address: str = Field(default="localhost:8080")
    client_id: str = Field(default_factory=lambda: os.urandom(8).hex())
    min_fit_clients: int = Field(default=2)
    min_evaluate_clients: int = Field(default=2)
    min_available_clients: int = Field(default=2)
    num_rounds: int = Field(default=10)
    local_epochs: int = Field(default=1)
    batch_size: int = Field(default=32)
    dp_noise_multiplier: float = Field(default=1.0)
    dp_max_grad_norm: float = Field(default=1.0)
    enable_differential_privacy: bool = Field(default=True)
    enable_secure_aggregation: bool = Field(default=True)


class MainLoopConfig(BaseModel):
    tick_interval: float = Field(default=0.01, ge=0.001, le=1.0)
    enable_vision_task: bool = Field(default=True)
    enable_audio_task: bool = Field(default=True)
    enable_health_task: bool = Field(default=True)
    enable_conversation_task: bool = Field(default=True)
    enable_federated_task: bool = Field(default=False)
    health_report_interval: float = Field(default=300.0, ge=60.0)
    daily_check_in_enabled: bool = Field(default=True)
    daily_check_in_time: str = Field(default="08:00")
    max_consecutive_errors: int = Field(default=10)
    error_cooldown_seconds: float = Field(default=5.0)
    enable_performance_monitoring: bool = Field(default=True)
    performance_report_interval: float = Field(default=60.0)


class TaskSchedulerConfig(BaseModel):
    max_concurrent_tasks: int = Field(default=4, ge=1, le=16)
    task_timeout_seconds: float = Field(default=30.0, ge=1.0)
    enable_task_priority: bool = Field(default=True)
    queue_size: int = Field(default=100)
    enable_coroutine_tasks: bool = Field(default=True)


class ValidationConfig(BaseModel):
    enable_input_validation: bool = Field(default=True)
    enable_output_validation: bool = Field(default=True)
    max_message_length: int = Field(default=10000)
    max_image_dimension: int = Field(default=4096)
    min_confidence_threshold: float = Field(default=0.1, ge=0.0, le=1.0)
    max_frame_rate: int = Field(default=60)


class ThreadSafetyConfig(BaseModel):
    enable_lock_timeout: bool = Field(default=True)
    lock_timeout_seconds: float = Field(default=5.0)
    enable_deadlock_detection: bool = Field(default=True)
    deadlock_check_interval: float = Field(default=10.0)
    max_thread_count: int = Field(default=32)


class SystemConfig(BaseModel):
    log_level: str = Field(default="INFO")
    log_format: str = Field(default="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>")
    data_dir: Path = Field(default=DATA_DIR)
    models_dir: Path = Field(default=MODELS_DIR)
    enable_api_server: bool = Field(default=True)
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    enable_websocket: bool = Field(default=True)
    websocket_port: int = Field(default=8765)
    max_concurrent_connections: int = Field(default=10)
    enable_auto_start: bool = Field(default=False)
    hardware_platform: Literal["rpi4", "rpi5", "jetson_nano", "jetson_orin", "x86"] = Field(default="x86")
    
    main_loop: MainLoopConfig = Field(default_factory=MainLoopConfig)
    task_scheduler: TaskSchedulerConfig = Field(default_factory=TaskSchedulerConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    thread_safety: ThreadSafetyConfig = Field(default_factory=ThreadSafetyConfig)
    
    model: ModelConfig = Field(default_factory=ModelConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    edge: EdgeConfig = Field(default_factory=EdgeConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    conversation: ConversationConfig = Field(default_factory=ConversationConfig)
    smart_home: SmartHomeConfig = Field(default_factory=SmartHomeConfig)
    federated: FederatedConfig = Field(default_factory=FederatedConfig)

    class Config:
        arbitrary_types_allowed = True


def load_config(config_path: Optional[str] = None) -> SystemConfig:
    import yaml
    
    if config_path and os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            config_data = yaml.safe_load(f)
        return SystemConfig(**config_data)
    
    return SystemConfig()


config = load_config()
