from typing import Optional, List, Dict, Any, Tuple, AsyncGenerator, Callable
from dataclasses import dataclass, field
from collections import deque
from datetime import datetime
import asyncio
import threading
import time
import json
from pathlib import Path

from src.config import config
from src.utils.logger import setup_logger, get_logger
from src.utils.helpers import SingletonMeta, timer

from src.vision.vision_engine import VisionEngine, VisionOutput
from src.vision.activity_recognition import ActivityRecognizer, ActivityRecognitionResult, GestureRecognizer
from src.audio.audio_engine import AudioEngine, ASRResult, WakeWordResult
from src.models.multimodal_fusion import MultimodalFusionEngine, FusionOutput
from src.monitoring.alert_system import AlertSystem, AlertEvent
from src.monitoring.health_monitor import HealthMonitor, VitalSignReading
from src.conversation.conversation_manager import ConversationManager, ConversationMessage
from src.smart_home.smart_home_hub import SmartHomeHub, DeviceState, SceneMode
from src.edge.inference_engine import EdgeInferenceEngine
from src.federated.federated_learning import FederatedLearningManager

from loguru import logger


@dataclass
class SystemStatus:
    is_running: bool
    timestamp: float
    modules: Dict[str, bool]
    active_alerts: int
    conversation_active: bool
    current_activity: str
    current_emotion: str
    device_count: int


@dataclass
class SystemEvent:
    event_id: str
    event_type: str
    source: str
    data: Dict[str, Any]
    timestamp: float


class EventBus:
    def __init__(self):
        self._subscribers: Dict[str, List[Callable]] = {}
        self._event_history: deque = deque(maxlen=1000)
        
        logger.info("初始化事件总线")
    
    def subscribe(self, event_type: str, callback: Callable) -> None:
        if event_type not in self._subscribers:
            self._subscribers[event_type] = []
        self._subscribers[event_type].append(callback)
        logger.debug(f"已订阅事件类型: {event_type}")
    
    def unsubscribe(self, event_type: str, callback: Callable) -> None:
        if event_type in self._subscribers:
            if callback in self._subscribers[event_type]:
                self._subscribers[event_type].remove(callback)
                logger.debug(f"已取消订阅事件类型: {event_type}")
    
    def publish(self, event: SystemEvent) -> None:
        self._event_history.append(event)
        
        subscribers = self._subscribers.get(event.event_type, [])
        subscribers += self._subscribers.get("*", [])
        
        for callback in subscribers:
            try:
                callback(event)
            except Exception as e:
                logger.error(f"事件回调执行失败: {e}")
        
        logger.debug(f"已发布事件: {event.event_type}")
    
    def get_event_history(
        self,
        event_type: Optional[str] = None,
        limit: int = 100
    ) -> List[SystemEvent]:
        events = list(self._event_history)
        
        if event_type:
            events = [e for e in events if e.event_type == event_type]
        
        return events[-limit:]


class SmartCareSystem(metaclass=SingletonMeta):
    def __init__(self):
        self._is_initialized = False
        self._is_running = False
        
        self._vision_engine: Optional[VisionEngine] = None
        self._audio_engine: Optional[AudioEngine] = None
        self._fusion_engine: Optional[MultimodalFusionEngine] = None
        self._alert_system: Optional[AlertSystem] = None
        self._health_monitor: Optional[HealthMonitor] = None
        self._conversation_manager: Optional[ConversationManager] = None
        self._smart_home_hub: Optional[SmartHomeHub] = None
        self._edge_engine: Optional[EdgeInferenceEngine] = None
        self._federated_manager: Optional[FederatedLearningManager] = None
        
        self._activity_recognizer: Optional[ActivityRecognizer] = None
        self._gesture_recognizer: Optional[GestureRecognizer] = None
        
        self._event_bus: EventBus = EventBus()
        
        self._main_thread: Optional[threading.Thread] = None
        self._async_loop: Optional[asyncio.AbstractEventLoop] = None
        
        self._current_activity: str = "未知"
        self._current_emotion: str = "平静"
        self._last_vision_output: Optional[VisionOutput] = None
        self._last_audio_result: Optional[ASRResult] = None
        
        self._modules_status: Dict[str, bool] = {}
        
        self._data_dir = config.data_dir
        self._data_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("初始化智能陪护系统")
    
    def initialize(self) -> bool:
        if self._is_initialized:
            logger.info("系统已初始化，跳过")
            return True
        
        try:
            logger.info("开始初始化智能陪护系统...")
            
            setup_logger(
                log_level=config.log_level,
                log_format=config.log_format,
                log_file=str(config.LOGS_DIR / "smart_care.log")
            )
            
            self._modules_status = {
                "vision": False,
                "audio": False,
                "fusion": False,
                "alert": False,
                "health": False,
                "conversation": False,
                "smart_home": False,
                "edge": False,
                "federated": False
            }
            
            try:
                self._vision_engine = VisionEngine(config.vision)
                self._vision_engine.initialize()
                self._activity_recognizer = ActivityRecognizer()
                self._gesture_recognizer = GestureRecognizer()
                self._modules_status["vision"] = True
                logger.info("视觉模块初始化完成")
            except Exception as e:
                logger.warning(f"视觉模块初始化失败: {e}")
            
            try:
                self._audio_engine = AudioEngine(config.audio)
                self._audio_engine.initialize()
                self._modules_status["audio"] = True
                logger.info("音频模块初始化完成")
            except Exception as e:
                logger.warning(f"音频模块初始化失败: {e}")
            
            try:
                self._fusion_engine = MultimodalFusionEngine()
                self._modules_status["fusion"] = True
                logger.info("多模态融合模块初始化完成")
            except Exception as e:
                logger.warning(f"多模态融合模块初始化失败: {e}")
            
            try:
                self._alert_system = AlertSystem(config.monitoring)
                self._alert_system.initialize()
                self._modules_status["alert"] = True
                logger.info("告警系统初始化完成")
            except Exception as e:
                logger.warning(f"告警系统初始化失败: {e}")
            
            try:
                self._health_monitor = HealthMonitor(config.monitoring)
                self._health_monitor.initialize()
                self._modules_status["health"] = True
                logger.info("健康监测模块初始化完成")
            except Exception as e:
                logger.warning(f"健康监测模块初始化失败: {e}")
            
            try:
                self._conversation_manager = ConversationManager(config.conversation)
                self._conversation_manager.initialize()
                self._modules_status["conversation"] = True
                logger.info("对话管理模块初始化完成")
            except Exception as e:
                logger.warning(f"对话管理模块初始化失败: {e}")
            
            try:
                self._smart_home_hub = SmartHomeHub(config.smart_home)
                self._smart_home_hub.initialize()
                self._modules_status["smart_home"] = True
                logger.info("智能家居模块初始化完成")
            except Exception as e:
                logger.warning(f"智能家居模块初始化失败: {e}")
            
            try:
                self._edge_engine = EdgeInferenceEngine(config.edge)
                self._edge_engine.initialize()
                self._modules_status["edge"] = True
                logger.info("边缘计算模块初始化完成")
            except Exception as e:
                logger.warning(f"边缘计算模块初始化失败: {e}")
            
            try:
                if config.federated.enable_federated_learning:
                    self._federated_manager = FederatedLearningManager(config.federated)
                    self._federated_manager.initialize()
                    self._modules_status["federated"] = True
                    logger.info("联邦学习模块初始化完成")
            except Exception as e:
                logger.warning(f"联邦学习模块初始化失败: {e}")
            
            self._subscribe_to_events()
            
            self._is_initialized = True
            
            initialized_modules = sum(self._modules_status.values())
            total_modules = len(self._modules_status)
            
            logger.info(f"智能陪护系统初始化完成，{initialized_modules}/{total_modules} 模块可用")
            
            self._publish_event("system", "initialized", {
                "modules_status": self._modules_status.copy()
            })
            
            return True
            
        except Exception as e:
            logger.error(f"系统初始化失败: {e}")
            return False
    
    def _subscribe_to_events(self) -> None:
        self._event_bus.subscribe("alert.*", self._on_alert_event)
        self._event_bus.subscribe("health.*", self._on_health_event)
        self._event_bus.subscribe("activity.*", self._on_activity_event)
        self._event_bus.subscribe("conversation.*", self._on_conversation_event)
        self._event_bus.subscribe("gesture.*", self._on_gesture_event)
        
        logger.debug("已注册事件订阅")
    
    def _publish_event(
        self,
        event_type: str,
        source: str,
        data: Dict[str, Any]
    ) -> None:
        event = SystemEvent(
            event_id=f"evt_{int(time.time() * 1000)}",
            event_type=event_type,
            source=source,
            data=data,
            timestamp=time.time()
        )
        self._event_bus.publish(event)
    
    def _on_alert_event(self, event: SystemEvent) -> None:
        logger.warning(f"收到告警事件: {event.event_type}")
        
        if self._smart_home_hub and event.event_type == "alert.critical":
            self._smart_home_hub.activate_scene("emergency_mode")
    
    def _on_health_event(self, event: SystemEvent) -> None:
        logger.debug(f"收到健康事件: {event.event_type}")
    
    def _on_activity_event(self, event: SystemEvent) -> None:
        activity = event.data.get("activity", "未知")
        self._current_activity = activity
        
        logger.debug(f"活动变更: {activity}")
        
        if self._health_monitor:
            self._health_monitor.estimate_from_activity(
                activity,
                self._last_vision_output.pose if self._last_vision_output else None
            )
    
    def _on_conversation_event(self, event: SystemEvent) -> None:
        logger.debug(f"收到对话事件: {event.event_type}")
        
        emotion = event.data.get("emotion")
        if emotion:
            self._current_emotion = emotion
    
    def _on_gesture_event(self, event: SystemEvent) -> None:
        gesture = event.data.get("gesture", "")
        
        if self._smart_home_hub:
            self._smart_home_hub.process_gesture(gesture)
        
        logger.debug(f"识别到手势: {gesture}")
    
    def start(self) -> bool:
        if not self._is_initialized:
            logger.error("系统未初始化，无法启动")
            return False
        
        if self._is_running:
            logger.info("系统已在运行中")
            return True
        
        try:
            self._is_running = True
            
            self._main_thread = threading.Thread(target=self._main_loop, daemon=True)
            self._main_thread.start()
            
            logger.info("智能陪护系统已启动")
            self._publish_event("system", "start", {"status": "running"})
            
            return True
            
        except Exception as e:
            logger.error(f"系统启动失败: {e}")
            self._is_running = False
            return False
    
    def _main_loop(self) -> None:
        logger.info("主循环已启动")
        
        frame_count = 0
        
        while self._is_running:
            try:
                frame_count += 1
                
                if self._vision_engine and self._vision_engine._is_running:
                    pass
                
                if self._audio_engine and self._audio_engine._is_initialized:
                    pass
                
                time.sleep(0.01)
                
            except Exception as e:
                logger.error(f"主循环错误: {e}")
                time.sleep(0.1)
        
        logger.info("主循环已停止")
    
    def process_frame(self, frame: Any) -> Dict[str, Any]:
        if not self._vision_engine:
            return {"error": "视觉模块不可用"}
        
        try:
            vision_output = self._vision_engine.process_frame(frame)
            self._last_vision_output = vision_output
            
            result = {
                "frame_id": vision_output.frame_id,
                "timestamp": vision_output.timestamp,
                "pose_detected": vision_output.pose is not None,
                "face_detected": vision_output.face is not None,
                "objects_detected": len(vision_output.objects) if vision_output.objects else 0
            }
            
            if vision_output.pose and self._activity_recognizer:
                activity_result = self._activity_recognizer.detect(
                    vision_output.pose,
                    confidence=0.8,
                    duration=0.0,
                    pose_data=vision_output.pose
                )
                
                if activity_result:
                    self._current_activity = activity_result.activity
                    
                    self._publish_event("activity.detected", "vision", {
                        "activity": activity_result.activity,
                        "confidence": activity_result.confidence,
                        "is_abnormal": activity_result.is_abnormal
                    })
                    
                    if activity_result.is_abnormal and self._alert_system:
                        self._alert_system.process_activity(
                            activity_result.activity,
                            activity_result.confidence,
                            activity_result.duration,
                            vision_output.pose
                        )
                    
                    result["activity"] = activity_result.activity
                    result["activity_confidence"] = activity_result.confidence
                    result["is_abnormal"] = activity_result.is_abnormal
            
            if vision_output.pose and self._gesture_recognizer:
                gesture, gesture_confidence = self._gesture_recognizer.recognize(vision_output.pose)
                
                if gesture != "无手势":
                    self._publish_event("gesture.detected", "vision", {
                        "gesture": gesture,
                        "confidence": gesture_confidence
                    })
                    
                    result["gesture"] = gesture
                    result["gesture_confidence"] = gesture_confidence
            
            return result
            
        except Exception as e:
            logger.error(f"处理帧失败: {e}")
            return {"error": str(e)}
    
    def process_audio(self, audio_data: Any) -> Dict[str, Any]:
        if not self._audio_engine:
            return {"error": "音频模块不可用"}
        
        try:
            asr_result = self._audio_engine.transcribe(audio_data)
            self._last_audio_result = asr_result
            
            result = {
                "text": asr_result.text,
                "confidence": asr_result.confidence,
                "language": asr_result.language,
                "is_final": asr_result.is_final
            }
            
            if asr_result.text and self._audio_engine._wake_word:
                wake_result = self._audio_engine.check_wake_word(asr_result.text)
                
                if wake_result.detected:
                    self._publish_event("wake_word.detected", "audio", {
                        "wake_word": wake_result.wake_word,
                        "confidence": wake_result.confidence
                    })
                    
                    result["wake_word_detected"] = True
                    result["wake_word"] = wake_result.wake_word
                    
                    if self._conversation_manager:
                        self._audio_engine.set_conversation_mode(True)
            
            if asr_result.text and self._audio_engine.is_in_conversation():
                if self._conversation_manager:
                    response, metadata = self._conversation_manager.process_message(
                        asr_result.text
                    )
                    
                    result["response"] = response
                    result["metadata"] = metadata
                    
                    self._publish_event("conversation.response", "conversation", {
                        "user_input": asr_result.text,
                        "response": response,
                        "emotion": metadata.get("emotion")
                    })
                    
                    if self._audio_engine._tts:
                        self._audio_engine.speak(response, blocking=False)
            
            if self._smart_home_hub and asr_result.text:
                smart_home_result = self._smart_home_hub.process_voice_command(asr_result.text)
                if smart_home_result.get("success"):
                    result["smart_home_action"] = smart_home_result
            
            return result
            
        except Exception as e:
            logger.error(f"处理音频失败: {e}")
            return {"error": str(e)}
    
    def send_message(self, message: str) -> Dict[str, Any]:
        if not self._conversation_manager:
            return {"error": "对话模块不可用"}
        
        try:
            response, metadata = self._conversation_manager.process_message(message)
            
            self._publish_event("conversation.user_message", "conversation", {
                "message": message,
                "response": response
            })
            
            return {
                "response": response,
                "metadata": metadata,
                "success": True
            }
            
        except Exception as e:
            logger.error(f"发送消息失败: {e}")
            return {"error": str(e), "success": False}
    
    def get_status(self) -> SystemStatus:
        active_alerts = 0
        if self._alert_system:
            active_alerts = len(self._alert_system.get_active_alerts())
        
        conversation_active = False
        if self._audio_engine:
            conversation_active = self._audio_engine.is_in_conversation()
        
        device_count = 0
        if self._smart_home_hub:
            device_count = len(self._smart_home_hub.get_device_states())
        
        return SystemStatus(
            is_running=self._is_running,
            timestamp=time.time(),
            modules=self._modules_status.copy(),
            active_alerts=active_alerts,
            conversation_active=conversation_active,
            current_activity=self._current_activity,
            current_emotion=self._current_emotion,
            device_count=device_count
        )
    
    def get_health_summary(self) -> Dict[str, Any]:
        if not self._health_monitor:
            return {"error": "健康监测模块不可用"}
        
        return self._health_monitor.get_daily_summary()
    
    def get_devices_status(self) -> List[Dict[str, Any]]:
        if not self._smart_home_hub:
            return []
        
        return self._smart_home_hub.get_device_states()
    
    def get_scenes(self) -> List[Dict[str, Any]]:
        if not self._smart_home_hub:
            return []
        
        return self._smart_home_hub.get_scenes()
    
    def activate_scene(self, scene_id: str) -> bool:
        if not self._smart_home_hub:
            return False
        
        return self._smart_home_hub.activate_scene(scene_id)
    
    def control_device(
        self,
        device_id: str,
        action: str,
        parameters: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        if not self._smart_home_hub:
            return {"error": "智能家居模块不可用"}
        
        command = self._smart_home_hub.control_device(device_id, action, parameters)
        
        return {
            "command_id": command.command_id,
            "device_id": command.device_id,
            "action": command.action,
            "status": command.status
        }
    
    def acknowledge_alert(self, alert_id: str) -> bool:
        if not self._alert_system:
            return False
        
        return self._alert_system.acknowledge_alert(alert_id)
    
    def get_active_alerts(self) -> List[Dict[str, Any]]:
        if not self._alert_system:
            return []
        
        alerts = self._alert_system.get_active_alerts()
        
        return [
            {
                "event_id": a.event_id,
                "event_type": a.event_type,
                "severity": a.severity,
                "message": a.message,
                "timestamp": a.timestamp,
                "confidence": a.confidence
            }
            for a in alerts
        ]
    
    def get_conversation_history(self) -> List[Dict[str, Any]]:
        if not self._conversation_manager:
            return []
        
        messages = self._conversation_manager.get_session_history()
        
        return [
            {
                "role": m.role,
                "content": m.content,
                "timestamp": m.timestamp,
                "emotion": m.emotion
            }
            for m in messages
        ]
    
    def start_federated_training(self) -> bool:
        if not self._federated_manager:
            logger.warning("联邦学习模块不可用")
            return False
        
        self._federated_manager.start_local_training()
        return True
    
    def stop_federated_training(self) -> None:
        if self._federated_manager:
            self._federated_manager.stop_training()
    
    def get_federated_status(self) -> Dict[str, Any]:
        if not self._federated_manager:
            return {"enabled": False}
        
        return {
            "enabled": True,
            **self._federated_manager.get_training_status()
        }
    
    def subscribe_to_events(
        self,
        event_type: str,
        callback: Callable
    ) -> None:
        self._event_bus.subscribe(event_type, callback)
    
    def stop(self) -> None:
        if not self._is_running and not self._is_initialized:
            return
        
        logger.info("正在停止智能陪护系统...")
        
        self._is_running = False
        
        if self._main_thread:
            self._main_thread.join(timeout=2.0)
            self._main_thread = None
        
        if self._federated_manager:
            self._federated_manager.stop()
        
        if self._smart_home_hub:
            self._smart_home_hub.stop()
        
        if self._conversation_manager:
            self._conversation_manager.stop()
        
        if self._health_monitor:
            self._health_monitor.stop()
        
        if self._alert_system:
            self._alert_system.stop()
        
        if self._audio_engine:
            self._audio_engine.release()
        
        if self._vision_engine:
            self._vision_engine.release()
        
        if self._edge_engine:
            self._edge_engine.release()
        
        self._is_initialized = False
        
        self._publish_event("system", "stop", {"status": "stopped"})
        
        logger.info("智能陪护系统已停止")


def create_system() -> SmartCareSystem:
    return SmartCareSystem()


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="智能陪护系统")
    parser.add_argument("--config", type=str, help="配置文件路径")
    parser.add_argument("--api", action="store_true", help="启动API服务器")
    parser.add_argument("--port", type=int, default=8000, help="API端口")
    parser.add_argument("--debug", action="store_true", help="调试模式")
    
    args = parser.parse_args()
    
    setup_logger(
        log_level="DEBUG" if args.debug else config.log_level
    )
    
    system = create_system()
    
    try:
        if not system.initialize():
            logger.error("系统初始化失败")
            return 1
        
        if not system.start():
            logger.error("系统启动失败")
            return 1
        
        logger.info("智能陪护系统运行中，按 Ctrl+C 停止...")
        
        import signal
        import sys
        
        def signal_handler(sig, frame):
            logger.info("收到停止信号...")
            system.stop()
            sys.exit(0)
        
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
        
        while system._is_running:
            time.sleep(1.0)
        
        return 0
        
    except KeyboardInterrupt:
        logger.info("收到键盘中断")
        system.stop()
        return 0
    except Exception as e:
        logger.error(f"主程序错误: {e}")
        system.stop()
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
