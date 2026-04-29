from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
import numpy as np
import math
from collections import deque
import time

from src.vision.vision_engine import PoseData, PoseLandmark
from src.config import config
from loguru import logger


@dataclass
class ActivityRecognitionResult:
    activity: str
    confidence: float
    duration: float
    is_abnormal: bool
    metadata: Dict[str, Any]


class ActivityRecognizer:
    NORMAL_ACTIVITIES = ["站立", "行走", "坐着", "躺着", "抬手", "转身"]
    ABNORMAL_ACTIVITIES = ["跌倒", "长时间静止", "异常步态", "剧烈摇晃", "突然倒地"]
    
    def __init__(self):
        self._pose_history: deque = deque(maxlen=120)
        self._activity_history: deque = deque(maxlen=30)
        self._current_activity = "未知"
        self._activity_start_time = time.time()
        
        self._fall_threshold = 0.7
        self._static_threshold = 30.0
        self._movement_smoothing = 0.3
        
        self._last_position = None
        self._static_start_time = None
        
        logger.info("活动识别器初始化完成")
    
    def update(self, pose_data: Optional[PoseData]) -> ActivityRecognitionResult:
        if pose_data is None or len(pose_data.landmarks) == 0:
            return ActivityRecognitionResult(
                activity="无人",
                confidence=0.5,
                duration=0.0,
                is_abnormal=False,
                metadata={}
            )
        
        self._pose_history.append(pose_data)
        
        activity, confidence = self._recognize_activity(pose_data)
        
        if activity != self._current_activity:
            duration = time.time() - self._activity_start_time
            self._activity_history.append({
                "activity": self._current_activity,
                "duration": duration,
                "timestamp": time.time()
            })
            self._current_activity = activity
            self._activity_start_time = time.time()
        
        current_duration = time.time() - self._activity_start_time
        
        is_abnormal = activity in self.ABNORMAL_ACTIVITIES
        
        return ActivityRecognitionResult(
            activity=activity,
            confidence=confidence,
            duration=current_duration,
            is_abnormal=is_abnormal,
            metadata={
                "pose_history_length": len(self._pose_history),
                "history_activities": [h["activity"] for h in self._activity_history]
            }
        )
    
    def _recognize_activity(self, pose_data: PoseData) -> Tuple[str, float]:
        landmarks = pose_data.landmarks
        
        posture = self._analyze_posture(landmarks)
        
        movement = self._analyze_movement(pose_data)
        
        if self._detect_fall(landmarks, movement):
            return "跌倒", 0.9
        
        if self._detect_static(landmarks, movement):
            return "长时间静止", 0.8
        
        if posture == "躺着":
            return "躺着", 0.7
        elif posture == "坐着":
            return "坐着", 0.7
        elif posture == "站立":
            if movement["is_moving"]:
                return "行走", 0.6
            return "站立", 0.6
        
        return posture, 0.5
    
    def _analyze_posture(self, landmarks: List[PoseLandmark]) -> str:
        if len(landmarks) < 33:
            return "未知"
        
        nose = landmarks[0]
        left_hip = landmarks[23]
        right_hip = landmarks[24]
        left_knee = landmarks[25]
        right_knee = landmarks[26]
        left_ankle = landmarks[27]
        right_ankle = landmarks[28]
        
        hip_y = (left_hip.y + right_hip.y) / 2
        knee_y = (left_knee.y + right_knee.y) / 2
        ankle_y = (left_ankle.y + right_ankle.y) / 2
        
        hip_knee_ratio = abs(hip_y - knee_y)
        knee_ankle_ratio = abs(knee_y - ankle_y)
        
        nose_hip_vertical = nose.y < hip_y
        
        if hip_knee_ratio < 0.1 or knee_ankle_ratio < 0.1:
            return "坐着"
        
        if nose.y > hip_y + 0.2:
            return "躺着"
        
        if nose_hip_vertical and hip_knee_ratio > 0.1 and knee_ankle_ratio > 0.1:
            return "站立"
        
        return "未知"
    
    def _analyze_movement(self, pose_data: PoseData) -> Dict[str, Any]:
        landmarks = pose_data.landmarks
        
        if len(landmarks) < 33:
            return {"is_moving": False, "velocity": 0.0}
        
        nose = landmarks[0]
        left_hip = landmarks[23]
        right_hip = landmarks[24]
        
        current_position = np.array([
            nose.x, nose.y,
            (left_hip.x + right_hip.x) / 2,
            (left_hip.y + right_hip.y) / 2
        ])
        
        velocity = 0.0
        is_moving = False
        
        if self._last_position is not None:
            velocity = np.linalg.norm(current_position - self._last_position)
            is_moving = velocity > 0.01
        
        self._last_position = current_position
        
        return {
            "is_moving": is_moving,
            "velocity": float(velocity),
            "position": current_position.tolist()
        }
    
    def _detect_fall(self, landmarks: List[PoseLandmark], movement: Dict) -> bool:
        if len(landmarks) < 33:
            return False
        
        nose = landmarks[0]
        left_hip = landmarks[23]
        right_hip = landmarks[24]
        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]
        
        hip_y = (left_hip.y + right_hip.y) / 2
        shoulder_y = (left_shoulder.y + right_shoulder.y) / 2
        
        vertical_ratio = abs(nose.y - hip_y)
        
        if vertical_ratio < 0.2 and movement.get("velocity", 0) > 0.05:
            return True
        
        if nose.y > hip_y and shoulder_y > hip_y:
            return True
        
        return False
    
    def _detect_static(self, landmarks: List[PoseLandmark], movement: Dict) -> bool:
        if movement.get("is_moving", False):
            if self._static_start_time is not None:
                self._static_start_time = None
            return False
        
        if self._static_start_time is None:
            self._static_start_time = time.time()
            return False
        
        static_duration = time.time() - self._static_start_time
        
        return static_duration > self._static_threshold
    
    def get_current_activity(self) -> str:
        return self._current_activity
    
    def get_activity_duration(self) -> float:
        return time.time() - self._activity_start_time
    
    def get_activity_history(self) -> List[Dict]:
        return list(self._activity_history)
    
    def reset(self) -> None:
        self._pose_history.clear()
        self._activity_history.clear()
        self._current_activity = "未知"
        self._activity_start_time = time.time()
        self._last_position = None
        self._static_start_time = None
        logger.info("活动识别器已重置")


class GestureRecognizer:
    GESTURES = [
        "挥手", "指向", "点赞", "OK手势", "招手", "握拳",
        "抬手", "放下", "双手举起"
    ]
    
    def __init__(self):
        self._gesture_history: deque = deque(maxlen=10)
        self._current_gesture = "无手势"
        
        logger.info("手势识别器初始化完成")
    
    def recognize(self, pose_data: Optional[PoseData]) -> Tuple[str, float]:
        if pose_data is None or len(pose_data.landmarks) < 33:
            return "无手势", 0.0
        
        landmarks = pose_data.landmarks
        
        left_wrist = landmarks[15]
        right_wrist = landmarks[16]
        left_elbow = landmarks[13]
        right_elbow = landmarks[14]
        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]
        nose = landmarks[0]
        
        left_arm_raised = self._is_arm_raised(left_wrist, left_elbow, left_shoulder, nose)
        right_arm_raised = self._is_arm_raised(right_wrist, right_elbow, right_shoulder, nose)
        
        if left_arm_raised and right_arm_raised:
            return "双手举起", 0.7
        
        if left_arm_raised or right_arm_raised:
            return "抬手", 0.6
        
        left_pointing = self._is_pointing(left_wrist, left_elbow, nose)
        right_pointing = self._is_pointing(right_wrist, right_elbow, nose)
        
        if left_pointing or right_pointing:
            return "指向", 0.5
        
        return "无手势", 0.3
    
    def _is_arm_raised(
        self,
        wrist: PoseLandmark,
        elbow: PoseLandmark,
        shoulder: PoseLandmark,
        nose: PoseLandmark
    ) -> bool:
        if wrist.visibility < 0.5 or elbow.visibility < 0.5 or shoulder.visibility < 0.5:
            return False
        
        if wrist.y < nose.y:
            return True
        
        if wrist.y < shoulder.y and elbow.y < shoulder.y:
            return True
        
        return False
    
    def _is_pointing(
        self,
        wrist: PoseLandmark,
        elbow: PoseLandmark,
        nose: PoseLandmark
    ) -> bool:
        if wrist.visibility < 0.5 or elbow.visibility < 0.5:
            return False
        
        horizontal_distance = abs(wrist.x - nose.x)
        vertical_distance = abs(wrist.y - nose.y)
        
        if vertical_distance < 0.3 and horizontal_distance < 0.5:
            return True
        
        return False
    
    def get_current_gesture(self) -> str:
        return self._current_gesture
    
    def get_gesture_history(self) -> List[str]:
        return list(self._gesture_history)
