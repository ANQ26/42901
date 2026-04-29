from typing import Optional, List, Dict, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime
from collections import deque
import time
import threading
import asyncio

from src.config import config
from src.utils.helpers import SingletonMeta
from loguru import logger


@dataclass
class AlertEvent:
    event_id: str
    event_type: str
    severity: str
    message: str
    timestamp: float
    confidence: float
    details: Dict[str, Any] = field(default_factory=dict)
    is_acknowledged: bool = False
    acknowledged_by: Optional[str] = None
    acknowledged_time: Optional[float] = None


@dataclass
class AlertRule:
    rule_id: str
    name: str
    description: str
    condition: str
    severity: str
    threshold: float
    cooldown: int
    enabled: bool = True


class AlertHandler:
    def __init__(self):
        self._handlers: Dict[str, List[Callable]] = {}
        
        logger.info("初始化告警处理器")
    
    def register_handler(self, alert_type: str, handler: Callable) -> None:
        if alert_type not in self._handlers:
            self._handlers[alert_type] = []
        self._handlers[alert_type].append(handler)
        logger.debug(f"已注册 {alert_type} 告警处理器")
    
    def unregister_handler(self, alert_type: str, handler: Callable) -> None:
        if alert_type in self._handlers:
            if handler in self._handlers[alert_type]:
                self._handlers[alert_type].remove(handler)
                logger.debug(f"已移除 {alert_type} 告警处理器")
    
    def trigger_handlers(self, event: AlertEvent) -> None:
        handlers = self._handlers.get(event.event_type, [])
        handlers += self._handlers.get("*", [])
        
        for handler in handlers:
            try:
                handler(event)
            except Exception as e:
                logger.error(f"告警处理器执行失败: {e}")


class AbnormalBehaviorDetector:
    FALL_BEHAVIORS = ["跌倒", "突然倒地"]
    STATIC_BEHAVIORS = ["长时间静止"]
    ANOMALOUS_GAIT = ["异常步态", "剧烈摇晃"]
    
    def __init__(self, monitoring_config: Optional[Dict] = None):
        self.config = monitoring_config or config.monitoring
        self._alert_threshold = self.config.alert_threshold
        self._alert_cooldown = self.config.alert_cooldown
        
        self._last_alert_time: Dict[str, float] = {}
        self._behavior_history: deque = deque(maxlen=100)
        self._consecutive_detections: Dict[str, int] = {}
        
        self._fall_confidence_history: deque = deque(maxlen=10)
        self._static_duration = 0.0
        self._static_start_time: Optional[float] = None
        
        logger.info("初始化异常行为检测器")
    
    def detect(
        self,
        activity: str,
        confidence: float,
        duration: float,
        pose_data: Optional[Any] = None
    ) -> Optional[AlertEvent]:
        detection_time = time.time()
        
        self._behavior_history.append({
            "activity": activity,
            "confidence": confidence,
            "duration": duration,
            "timestamp": detection_time
        })
        
        if activity in self.FALL_BEHAVIORS:
            return self._detect_fall(activity, confidence, detection_time, pose_data)
        
        if activity in self.STATIC_BEHAVIORS:
            return self._detect_static(activity, confidence, duration, detection_time)
        
        if activity in self.ANOMALOUS_GAIT:
            return self._detect_anomalous_gait(activity, confidence, detection_time)
        
        return None
    
    def _detect_fall(
        self,
        activity: str,
        confidence: float,
        detection_time: float,
        pose_data: Optional[Any]
    ) -> Optional[AlertEvent]:
        self._fall_confidence_history.append(confidence)
        
        avg_confidence = sum(self._fall_confidence_history) / len(self._fall_confidence_history)
        
        if avg_confidence >= self._alert_threshold:
            if self._is_in_cooldown("fall", detection_time):
                return None
            
            self._last_alert_time["fall"] = detection_time
            
            return AlertEvent(
                event_id=f"fall_{int(detection_time)}",
                event_type="fall",
                severity="critical",
                message=f"检测到跌倒行为，置信度: {avg_confidence:.2f}",
                timestamp=detection_time,
                confidence=avg_confidence,
                details={
                    "activity": activity,
                    "pose_data_available": pose_data is not None,
                    "detection_count": len(self._fall_confidence_history)
                }
            )
        
        return None
    
    def _detect_static(
        self,
        activity: str,
        confidence: float,
        duration: float,
        detection_time: float
    ) -> Optional[AlertEvent]:
        if self._static_start_time is None:
            self._static_start_time = detection_time
        
        total_static_duration = detection_time - self._static_start_time
        
        if total_static_duration >= 300.0:
            if self._is_in_cooldown("static", detection_time):
                return None
            
            self._last_alert_time["static"] = detection_time
            
            return AlertEvent(
                event_id=f"static_{int(detection_time)}",
                event_type="static",
                severity="warning",
                message=f"检测到长时间静止，持续时间: {total_static_duration:.1f}秒",
                timestamp=detection_time,
                confidence=confidence,
                details={
                    "activity": activity,
                    "duration_seconds": total_static_duration,
                    "duration_minutes": total_static_duration / 60
                }
            )
        
        return None
    
    def _detect_anomalous_gait(
        self,
        activity: str,
        confidence: float,
        detection_time: float
    ) -> Optional[AlertEvent]:
        key = "anomalous_gait"
        
        self._consecutive_detections[key] = self._consecutive_detections.get(key, 0) + 1
        
        if self._consecutive_detections[key] >= 5:
            if self._is_in_cooldown(key, detection_time):
                return None
            
            self._last_alert_time[key] = detection_time
            self._consecutive_detections[key] = 0
            
            return AlertEvent(
                event_id=f"gait_{int(detection_time)}",
                event_type="anomalous_gait",
                severity="warning",
                message=f"检测到异常步态或剧烈摇晃",
                timestamp=detection_time,
                confidence=confidence,
                details={
                    "activity": activity,
                    "consecutive_count": 5
                }
            )
        
        return None
    
    def _is_in_cooldown(self, event_type: str, current_time: float) -> bool:
        last_time = self._last_alert_time.get(event_type, 0)
        return (current_time - last_time) < self._alert_cooldown
    
    def reset_static_timer(self) -> None:
        self._static_start_time = None
        self._static_duration = 0.0
        logger.debug("静止计时器已重置")
    
    def get_behavior_history(self) -> List[Dict]:
        return list(self._behavior_history)
    
    def get_stats(self) -> Dict[str, Any]:
        return {
            "behavior_history_length": len(self._behavior_history),
            "last_alert_times": self._last_alert_time.copy(),
            "consecutive_detections": self._consecutive_detections.copy()
        }


class AlertSystem(metaclass=SingletonMeta):
    SEVERITY_LEVELS = {
        "critical": 3,
        "high": 2,
        "warning": 1,
        "info": 0
    }
    
    def __init__(self, monitoring_config: Optional[Dict] = None):
        self.config = monitoring_config or config.monitoring
        self._detector = AbnormalBehaviorDetector(self.config)
        self._handler = AlertHandler()
        
        self._alert_history: deque = deque(maxlen=1000)
        self._active_alerts: Dict[str, AlertEvent] = {}
        
        self._notification_callbacks: List[Callable] = []
        
        self._is_running = False
        self._alert_thread: Optional[threading.Thread] = None
        
        logger.info("初始化告警系统")
    
    def initialize(self) -> None:
        self._register_default_handlers()
        self._is_running = True
        logger.info("告警系统已初始化")
    
    def _register_default_handlers(self) -> None:
        self._handler.register_handler("fall", self._handle_fall_alert)
        self._handler.register_handler("static", self._handle_static_alert)
        self._handler.register_handler("anomalous_gait", self._handle_gait_alert)
        self._handler.register_handler("health", self._handle_health_alert)
    
    def _handle_fall_alert(self, event: AlertEvent) -> None:
        logger.critical(f"[紧急] 跌倒告警: {event.message}")
        self._trigger_emergency_contacts(event)
        self._activate_alert_mode()
    
    def _handle_static_alert(self, event: AlertEvent) -> None:
        logger.warning(f"[警告] 静止告警: {event.message}")
        self._send_notification(event)
    
    def _handle_gait_alert(self, event: AlertEvent) -> None:
        logger.warning(f"[警告] 步态异常: {event.message}")
        self._send_notification(event)
    
    def _handle_health_alert(self, event: AlertEvent) -> None:
        level = self.SEVERITY_LEVELS.get(event.severity, 0)
        
        if level >= self.SEVERITY_LEVELS["high"]:
            logger.critical(f"[紧急] 健康告警: {event.message}")
            self._trigger_emergency_contacts(event)
        else:
            logger.warning(f"[健康] {event.message}")
            self._send_notification(event)
    
    def process_activity(
        self,
        activity: str,
        confidence: float,
        duration: float,
        pose_data: Optional[Any] = None
    ) -> Optional[AlertEvent]:
        event = self._detector.detect(activity, confidence, duration, pose_data)
        
        if event is not None:
            self._process_alert(event)
        
        return event
    
    def _process_alert(self, event: AlertEvent) -> None:
        self._alert_history.append(event)
        self._active_alerts[event.event_id] = event
        
        self._handler.trigger_handlers(event)
        
        logger.info(f"告警已处理: {event.event_type} - {event.severity}")
    
    def _trigger_emergency_contacts(self, event: AlertEvent) -> None:
        contacts = self.config.emergency_contacts
        
        if not contacts:
            logger.warning("未配置紧急联系人")
            return
        
        for contact in contacts:
            name = contact.get("name", "未知")
            phone = contact.get("phone", "")
            
            logger.info(f"通知紧急联系人: {name} ({phone})")
            
            if self.config.enable_sms_alert:
                logger.debug(f"发送SMS到 {phone}")
            
            if self.config.enable_phone_call:
                logger.debug(f"拨打电话到 {phone}")
    
    def _send_notification(self, event: AlertEvent) -> None:
        if self.config.enable_app_push:
            for callback in self._notification_callbacks:
                try:
                    callback(event)
                except Exception as e:
                    logger.error(f"通知回调执行失败: {e}")
    
    def _activate_alert_mode(self) -> None:
        logger.info("激活紧急告警模式")
    
    def create_health_alert(
        self,
        metric_name: str,
        current_value: float,
        threshold: float,
        severity: str = "warning"
    ) -> AlertEvent:
        event = AlertEvent(
            event_id=f"health_{int(time.time())}",
            event_type="health",
            severity=severity,
            message=f"健康指标异常: {metric_name} = {current_value}, 阈值 = {threshold}",
            timestamp=time.time(),
            confidence=0.9,
            details={
                "metric": metric_name,
                "current_value": current_value,
                "threshold": threshold
            }
        )
        
        self._process_alert(event)
        return event
    
    def acknowledge_alert(self, event_id: str, acknowledged_by: str = "user") -> bool:
        if event_id not in self._active_alerts:
            logger.warning(f"未找到告警: {event_id}")
            return False
        
        event = self._active_alerts[event_id]
        event.is_acknowledged = True
        event.acknowledged_by = acknowledged_by
        event.acknowledged_time = time.time()
        
        del self._active_alerts[event_id]
        
        logger.info(f"告警已确认: {event_id} by {acknowledged_by}")
        return True
    
    def get_active_alerts(self) -> List[AlertEvent]:
        return list(self._active_alerts.values())
    
    def get_alert_history(
        self,
        event_type: Optional[str] = None,
        severity: Optional[str] = None,
        limit: int = 100
    ) -> List[AlertEvent]:
        results = list(self._alert_history)
        
        if event_type:
            results = [e for e in results if e.event_type == event_type]
        
        if severity:
            results = [e for e in results if e.severity == severity]
        
        return results[-limit:]
    
    def register_notification_callback(self, callback: Callable) -> None:
        self._notification_callbacks.append(callback)
        logger.debug("已注册通知回调")
    
    def get_detector(self) -> AbnormalBehaviorDetector:
        return self._detector
    
    def get_handler(self) -> AlertHandler:
        return self._handler
    
    def stop(self) -> None:
        self._is_running = False
        if self._alert_thread:
            self._alert_thread.join(timeout=2.0)
        logger.info("告警系统已停止")
