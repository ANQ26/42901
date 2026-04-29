from typing import Optional, List, Dict, Any, Tuple, Callable
from dataclasses import dataclass, field
from collections import deque
from datetime import datetime
import time
import threading
import json
from pathlib import Path

from src.config import config
from src.utils.helpers import SingletonMeta
from loguru import logger


@dataclass
class VitalSignReading:
    timestamp: float
    heart_rate: Optional[float] = None
    respiratory_rate: Optional[float] = None
    blood_oxygen: Optional[float] = None
    blood_pressure_systolic: Optional[float] = None
    blood_pressure_diastolic: Optional[float] = None
    temperature: Optional[float] = None
    activity_level: Optional[float] = None
    source: str = "estimated"


@dataclass
class HealthAlert:
    alert_id: str
    metric: str
    current_value: float
    threshold: float
    severity: str
    message: str
    timestamp: float
    is_acknowledged: bool = False


@dataclass
class HealthThresholds:
    heart_rate_min: float = 60.0
    heart_rate_max: float = 100.0
    respiratory_rate_min: float = 12.0
    respiratory_rate_max: float = 20.0
    blood_oxygen_min: float = 95.0
    temperature_min: float = 36.0
    temperature_max: float = 37.5


class VitalSignsEstimator:
    def __init__(self):
        self._last_pose_data = None
        self._motion_history: deque = deque(maxlen=100)
        
        self._resting_heart_rate_base = 72.0
        self._respiratory_rate_base = 16.0
        
        logger.info("初始化生命体征估算器")
    
    def estimate_from_pose(
        self,
        pose_data: Any,
        activity: str = "未知"
    ) -> VitalSignReading:
        timestamp = time.time()
        
        motion_intensity = self._calculate_motion_intensity(pose_data)
        
        heart_rate = self._estimate_heart_rate(motion_intensity, activity)
        respiratory_rate = self._estimate_respiratory_rate(motion_intensity, activity)
        activity_level = self._calculate_activity_level(motion_intensity, activity)
        
        self._motion_history.append({
            "timestamp": timestamp,
            "motion_intensity": motion_intensity,
            "activity": activity
        })
        
        self._last_pose_data = pose_data
        
        return VitalSignReading(
            timestamp=timestamp,
            heart_rate=heart_rate,
            respiratory_rate=respiratory_rate,
            activity_level=activity_level,
            source="pose_estimated"
        )
    
    def _calculate_motion_intensity(self, pose_data: Any) -> float:
        if pose_data is None or self._last_pose_data is None:
            return 0.0
        
        try:
            landmarks = pose_data.landmarks
            last_landmarks = self._last_pose_data.landmarks
            
            if len(landmarks) != len(last_landmarks):
                return 0.0
            
            total_distance = 0.0
            count = 0
            
            for i, (current, last) in enumerate(zip(landmarks, last_landmarks)):
                if current.visibility > 0.5 and last.visibility > 0.5:
                    dx = current.x - last.x
                    dy = current.y - last.y
                    distance = (dx ** 2 + dy ** 2) ** 0.5
                    total_distance += distance
                    count += 1
            
            if count > 0:
                return total_distance / count
            
        except Exception as e:
            logger.debug(f"运动强度计算失败: {e}")
        
        return 0.0
    
    def _estimate_heart_rate(
        self,
        motion_intensity: float,
        activity: str
    ) -> float:
        base_rate = self._resting_heart_rate_base
        
        activity_factors = {
            "躺着": 0.95,
            "坐着": 1.0,
            "站立": 1.05,
            "行走": 1.2,
            "抬手": 1.1,
            "转身": 1.15,
            "跌倒": 1.4,
            "剧烈摇晃": 1.5,
            "长时间静止": 0.98
        }
        
        factor = activity_factors.get(activity, 1.0)
        
        motion_factor = 1.0 + (motion_intensity * 10)
        
        estimated_rate = base_rate * factor * motion_factor
        
        return min(max(estimated_rate, 50.0), 180.0)
    
    def _estimate_respiratory_rate(
        self,
        motion_intensity: float,
        activity: str
    ) -> float:
        base_rate = self._respiratory_rate_base
        
        activity_factors = {
            "躺着": 0.9,
            "坐着": 1.0,
            "站立": 1.05,
            "行走": 1.25,
            "跌倒": 1.6,
            "剧烈摇晃": 1.7,
            "长时间静止": 0.95
        }
        
        factor = activity_factors.get(activity, 1.0)
        
        motion_factor = 1.0 + (motion_intensity * 8)
        
        estimated_rate = base_rate * factor * motion_factor
        
        return min(max(estimated_rate, 8.0), 40.0)
    
    def _calculate_activity_level(
        self,
        motion_intensity: float,
        activity: str
    ) -> float:
        activity_levels = {
            "躺着": 0.1,
            "坐着": 0.2,
            "站立": 0.3,
            "行走": 0.6,
            "抬手": 0.4,
            "转身": 0.45,
            "跌倒": 0.8,
            "剧烈摇晃": 0.9,
            "长时间静止": 0.05,
            "无人": 0.0
        }
        
        base_level = activity_levels.get(activity, 0.3)
        
        adjusted_level = base_level + (motion_intensity * 2)
        
        return min(max(adjusted_level, 0.0), 1.0)
    
    def get_motion_stats(self) -> Dict[str, Any]:
        if not self._motion_history:
            return {}
        
        intensities = [h["motion_intensity"] for h in self._motion_history]
        
        return {
            "history_length": len(self._motion_history),
            "avg_intensity": sum(intensities) / len(intensities),
            "max_intensity": max(intensities) if intensities else 0.0,
            "min_intensity": min(intensities) if intensities else 0.0
        }


class HealthMonitor(metaclass=SingletonMeta):
    def __init__(self, monitoring_config: Optional[Dict] = None):
        self.config = monitoring_config or config.monitoring
        self._estimator = VitalSignsEstimator()
        self._thresholds = HealthThresholds()
        
        self._readings: deque = deque(maxlen=1440)
        self._alerts: deque = deque(maxlen=100)
        self._active_alerts: Dict[str, HealthAlert] = {}
        
        self._monitoring_thread: Optional[threading.Thread] = None
        self._is_running = False
        self._monitoring_interval = self.config.health_monitoring_interval
        
        self._alert_callbacks: List[Callable] = []
        
        self._data_dir = config.data_dir / "health"
        self._data_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("初始化健康监测器")
    
    def initialize(self) -> None:
        self._is_running = True
        self._start_monitoring()
        logger.info("健康监测器已初始化")
    
    def _start_monitoring(self) -> None:
        def monitor_loop():
            while self._is_running:
                time.sleep(self._monitoring_interval)
        
        self._monitoring_thread = threading.Thread(target=monitor_loop, daemon=True)
        self._monitoring_thread.start()
        logger.debug("健康监测循环已启动")
    
    def record_reading(
        self,
        heart_rate: Optional[float] = None,
        respiratory_rate: Optional[float] = None,
        blood_oxygen: Optional[float] = None,
        blood_pressure_systolic: Optional[float] = None,
        blood_pressure_diastolic: Optional[float] = None,
        temperature: Optional[float] = None,
        activity_level: Optional[float] = None,
        source: str = "manual"
    ) -> VitalSignReading:
        reading = VitalSignReading(
            timestamp=time.time(),
            heart_rate=heart_rate,
            respiratory_rate=respiratory_rate,
            blood_oxygen=blood_oxygen,
            blood_pressure_systolic=blood_pressure_systolic,
            blood_pressure_diastolic=blood_pressure_diastolic,
            temperature=temperature,
            activity_level=activity_level,
            source=source
        )
        
        self._readings.append(reading)
        
        self._check_thresholds(reading)
        
        return reading
    
    def estimate_from_activity(
        self,
        activity: str,
        pose_data: Optional[Any] = None
    ) -> VitalSignReading:
        reading = self._estimator.estimate_from_pose(pose_data, activity)
        self._readings.append(reading)
        
        self._check_thresholds(reading)
        
        return reading
    
    def _check_thresholds(self, reading: VitalSignReading) -> None:
        if reading.heart_rate is not None:
            if reading.heart_rate < self._thresholds.heart_rate_min:
                self._create_alert(
                    "heart_rate",
                    reading.heart_rate,
                    self._thresholds.heart_rate_min,
                    "low",
                    f"心率过低: {reading.heart_rate:.0f} bpm"
                )
            elif reading.heart_rate > self._thresholds.heart_rate_max:
                self._create_alert(
                    "heart_rate",
                    reading.heart_rate,
                    self._thresholds.heart_rate_max,
                    "high",
                    f"心率过高: {reading.heart_rate:.0f} bpm"
                )
        
        if reading.respiratory_rate is not None:
            if reading.respiratory_rate < self._thresholds.respiratory_rate_min:
                self._create_alert(
                    "respiratory_rate",
                    reading.respiratory_rate,
                    self._thresholds.respiratory_rate_min,
                    "warning",
                    f"呼吸频率过低: {reading.respiratory_rate:.0f} 次/分钟"
                )
            elif reading.respiratory_rate > self._thresholds.respiratory_rate_max:
                self._create_alert(
                    "respiratory_rate",
                    reading.respiratory_rate,
                    self._thresholds.respiratory_rate_max,
                    "warning",
                    f"呼吸频率过高: {reading.respiratory_rate:.0f} 次/分钟"
                )
        
        if reading.blood_oxygen is not None:
            if reading.blood_oxygen < self._thresholds.blood_oxygen_min:
                self._create_alert(
                    "blood_oxygen",
                    reading.blood_oxygen,
                    self._thresholds.blood_oxygen_min,
                    "critical",
                    f"血氧过低: {reading.blood_oxygen:.1f}%"
                )
        
        if reading.temperature is not None:
            if reading.temperature < self._thresholds.temperature_min:
                self._create_alert(
                    "temperature",
                    reading.temperature,
                    self._thresholds.temperature_min,
                    "warning",
                    f"体温过低: {reading.temperature:.1f}°C"
                )
            elif reading.temperature > self._thresholds.temperature_max:
                self._create_alert(
                    "temperature",
                    reading.temperature,
                    self._thresholds.temperature_max,
                    "warning",
                    f"体温过高: {reading.temperature:.1f}°C"
                )
    
    def _create_alert(
        self,
        metric: str,
        current_value: float,
        threshold: float,
        severity: str,
        message: str
    ) -> HealthAlert:
        alert_id = f"health_{int(time.time())}"
        
        alert = HealthAlert(
            alert_id=alert_id,
            metric=metric,
            current_value=current_value,
            threshold=threshold,
            severity=severity,
            message=message,
            timestamp=time.time()
        )
        
        self._alerts.append(alert)
        self._active_alerts[alert_id] = alert
        
        for callback in self._alert_callbacks:
            try:
                callback(alert)
            except Exception as e:
                logger.error(f"健康告警回调执行失败: {e}")
        
        logger.warning(f"健康告警: {message}")
        return alert
    
    def get_recent_readings(self, count: int = 60) -> List[VitalSignReading]:
        return list(self._readings)[-count:]
    
    def get_daily_summary(self) -> Dict[str, Any]:
        from datetime import datetime, timedelta
        
        now = time.time()
        day_ago = now - 86400
        
        today_readings = [r for r in self._readings if r.timestamp >= day_ago]
        
        if not today_readings:
            return {"message": "今日暂无数据"}
        
        heart_rates = [r.heart_rate for r in today_readings if r.heart_rate is not None]
        respiratory_rates = [r.respiratory_rate for r in today_readings if r.respiratory_rate is not None]
        activity_levels = [r.activity_level for r in today_readings if r.activity_level is not None]
        
        return {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "total_readings": len(today_readings),
            "heart_rate": {
                "avg": sum(heart_rates) / len(heart_rates) if heart_rates else None,
                "min": min(heart_rates) if heart_rates else None,
                "max": max(heart_rates) if heart_rates else None
            },
            "respiratory_rate": {
                "avg": sum(respiratory_rates) / len(respiratory_rates) if respiratory_rates else None,
                "min": min(respiratory_rates) if respiratory_rates else None,
                "max": max(respiratory_rates) if respiratory_rates else None
            },
            "activity_level": {
                "avg": sum(activity_levels) / len(activity_levels) if activity_levels else None
            },
            "alerts_count": len([a for a in self._alerts if a.timestamp >= day_ago])
        }
    
    def get_active_alerts(self) -> List[HealthAlert]:
        return [a for a in self._active_alerts.values() if not a.is_acknowledged]
    
    def acknowledge_alert(self, alert_id: str) -> bool:
        if alert_id in self._active_alerts:
            self._active_alerts[alert_id].is_acknowledged = True
            del self._active_alerts[alert_id]
            logger.info(f"健康告警已确认: {alert_id}")
            return True
        return False
    
    def set_thresholds(self, thresholds: Dict[str, float]) -> None:
        for key, value in thresholds.items():
            if hasattr(self._thresholds, key):
                setattr(self._thresholds, key, value)
                logger.info(f"已更新阈值: {key} = {value}")
    
    def get_thresholds(self) -> Dict[str, float]:
        return {
            "heart_rate_min": self._thresholds.heart_rate_min,
            "heart_rate_max": self._thresholds.heart_rate_max,
            "respiratory_rate_min": self._thresholds.respiratory_rate_min,
            "respiratory_rate_max": self._thresholds.respiratory_rate_max,
            "blood_oxygen_min": self._thresholds.blood_oxygen_min,
            "temperature_min": self._thresholds.temperature_min,
            "temperature_max": self._thresholds.temperature_max
        }
    
    def register_alert_callback(self, callback: Callable) -> None:
        self._alert_callbacks.append(callback)
        logger.debug("已注册健康告警回调")
    
    def save_data(self, filepath: Optional[str] = None) -> None:
        filepath = filepath or str(self._data_dir / f"health_{int(time.time())}.json")
        
        data = {
            "readings": [
                {
                    "timestamp": r.timestamp,
                    "heart_rate": r.heart_rate,
                    "respiratory_rate": r.respiratory_rate,
                    "blood_oxygen": r.blood_oxygen,
                    "blood_pressure_systolic": r.blood_pressure_systolic,
                    "blood_pressure_diastolic": r.blood_pressure_diastolic,
                    "temperature": r.temperature,
                    "activity_level": r.activity_level,
                    "source": r.source
                }
                for r in self._readings
            ],
            "thresholds": self.get_thresholds()
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"健康数据已保存到: {filepath}")
    
    def get_estimator(self) -> VitalSignsEstimator:
        return self._estimator
    
    def stop(self) -> None:
        self._is_running = False
        if self._monitoring_thread:
            self._monitoring_thread.join(timeout=2.0)
        logger.info("健康监测器已停止")
