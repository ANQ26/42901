from typing import Optional, List, Dict, Any, Tuple, Generator
from dataclasses import dataclass
import numpy as np
import time
from collections import deque

from src.config import config
from src.utils.helpers import SingletonMeta, timer
from loguru import logger


@dataclass
class PoseLandmark:
    x: float
    y: float
    z: float
    visibility: float


@dataclass
class PoseData:
    landmarks: List[PoseLandmark]
    timestamp: float
    confidence: float
    frame_width: int
    frame_height: int


@dataclass
class FaceData:
    landmarks: Optional[List[Tuple[float, float]]]
    bounding_box: Optional[Tuple[float, float, float, float]]
    confidence: float
    expression: Optional[str]


@dataclass
class ObjectData:
    class_name: str
    confidence: float
    bounding_box: Tuple[float, float, float, float]


@dataclass
class VisionOutput:
    pose: Optional[PoseData]
    face: Optional[FaceData]
    objects: List[ObjectData]
    timestamp: float
    frame_id: int


class PoseEstimator:
    def __init__(self, vision_config: Optional[Dict] = None):
        self.config = vision_config or config.vision
        self._pose = None
        self._is_initialized = False
        
        self._pose_history: deque = deque(maxlen=30)
        self._smoothing_alpha = 0.7
        
        logger.info(f"初始化姿态估计器，模型: {self.config.pose_model}")
    
    def _initialize(self) -> None:
        if self._is_initialized:
            return
        
        try:
            import mediapipe as mp
            
            mp_pose = mp.solutions.pose
            self._pose = mp_pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                smooth_landmarks=True,
                min_detection_confidence=self.config.confidence_threshold,
                min_tracking_confidence=self.config.confidence_threshold
            )
            
            self._mp_drawing = mp.solutions.drawing_utils
            self._mp_pose = mp_pose
            
            self._is_initialized = True
            logger.info("MediaPipe Pose 初始化完成")
            
        except ImportError:
            logger.warning("MediaPipe 未安装，使用模拟姿态估计")
            self._is_initialized = True
    
    @timer
    def estimate(self, frame: np.ndarray) -> Optional[PoseData]:
        if not self._is_initialized:
            self._initialize()
        
        if frame is None:
            return None
        
        frame_height, frame_width = frame.shape[:2]
        
        if self._pose is not None:
            rgb_frame = frame[:, :, ::-1].copy()
            results = self._pose.process(rgb_frame)
            
            if results.pose_landmarks:
                landmarks = []
                for landmark in results.pose_landmarks.landmark:
                    landmarks.append(PoseLandmark(
                        x=landmark.x,
                        y=landmark.y,
                        z=landmark.z,
                        visibility=landmark.visibility
                    ))
                
                smoothed_landmarks = self._smooth_landmarks(landmarks)
                
                pose_data = PoseData(
                    landmarks=smoothed_landmarks,
                    timestamp=time.time(),
                    confidence=min(l.visibility for l in landmarks) if landmarks else 0.5,
                    frame_width=frame_width,
                    frame_height=frame_height
                )
                
                self._pose_history.append(pose_data)
                return pose_data
        
        return None
    
    def _smooth_landmarks(self, current_landmarks: List[PoseLandmark]) -> List[PoseLandmark]:
        if not self._pose_history:
            return current_landmarks
        
        previous = self._pose_history[-1]
        
        smoothed = []
        for i, current in enumerate(current_landmarks):
            if i < len(previous.landmarks):
                prev = previous.landmarks[i]
                smoothed.append(PoseLandmark(
                    x=prev.x * (1 - self._smoothing_alpha) + current.x * self._smoothing_alpha,
                    y=prev.y * (1 - self._smoothing_alpha) + current.y * self._smoothing_alpha,
                    z=prev.z * (1 - self._smoothing_alpha) + current.z * self._smoothing_alpha,
                    visibility=current.visibility
                ))
            else:
                smoothed.append(current)
        
        return smoothed
    
    def draw_landmarks(self, frame: np.ndarray, pose_data: PoseData) -> np.ndarray:
        if self._pose is None or pose_data is None:
            return frame
        
        try:
            from mediapipe.framework.formats import landmark_pb2
            
            landmark_list = landmark_pb2.NormalizedLandmarkList()
            for lm in pose_data.landmarks:
                landmark = landmark_list.landmark.add()
                landmark.x = lm.x
                landmark.y = lm.y
                landmark.z = lm.z
                landmark.visibility = lm.visibility
            
            self._mp_drawing.draw_landmarks(
                frame,
                landmark_list,
                self._mp_pose.POSE_CONNECTIONS,
                self._mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
                self._mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2)
            )
        except Exception as e:
            logger.debug(f"绘制骨骼点失败: {e}")
        
        return frame
    
    def release(self) -> None:
        if self._pose is not None:
            self._pose.close()
            self._pose = None
        self._is_initialized = False
        logger.info("姿态估计器已释放")


class FaceDetector:
    def __init__(self, vision_config: Optional[Dict] = None):
        self.config = vision_config or config.vision
        self._detector = None
        self._is_initialized = False
        
        logger.info("初始化人脸检测器")
    
    def _initialize(self) -> None:
        if self._is_initialized:
            return
        
        try:
            import mediapipe as mp
            
            mp_face_detection = mp.solutions.face_detection
            self._detector = mp_face_detection.FaceDetection(
                min_detection_confidence=self.config.confidence_threshold
            )
            
            self._is_initialized = True
            logger.info("MediaPipe Face Detection 初始化完成")
            
        except ImportError:
            logger.warning("MediaPipe 未安装，使用模拟人脸检测")
            self._is_initialized = True
    
    @timer
    def detect(self, frame: np.ndarray) -> Optional[FaceData]:
        if not self._is_initialized:
            self._initialize()
        
        if frame is None:
            return None
        
        if self._detector is not None:
            rgb_frame = frame[:, :, ::-1].copy()
            results = self._detector.process(rgb_frame)
            
            if results.detections:
                detection = results.detections[0]
                
                bbox = detection.location_data.relative_bounding_box
                bounding_box = (bbox.xmin, bbox.ymin, bbox.width, bbox.height)
                
                confidence = detection.score[0] if detection.score else 0.5
                
                return FaceData(
                    landmarks=None,
                    bounding_box=bounding_box,
                    confidence=confidence,
                    expression=None
                )
        
        return None
    
    def release(self) -> None:
        if self._detector is not None:
            self._detector.close()
            self._detector = None
        self._is_initialized = False
        logger.info("人脸检测器已释放")


class ObjectDetector:
    def __init__(self, vision_config: Optional[Dict] = None):
        self.config = vision_config or config.vision
        self._detector = None
        self._is_initialized = False
        self._model_loaded = False
        
        self._class_names = [
            'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
            'train', 'truck', 'boat', 'traffic light', 'fire hydrant',
            'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog',
            'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe',
            'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
            'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat',
            'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
            'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl',
            'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot',
            'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
            'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
            'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven',
            'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase',
            'scissors', 'teddy bear', 'hair drier', 'toothbrush'
        ]
        
        logger.info("初始化物体检测器")
    
    def _initialize(self) -> None:
        if self._is_initialized:
            return
        
        try:
            import torch
            
            self._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self._is_initialized = True
            logger.info(f"物体检测器初始化完成，设备: {self._device}")
            
        except ImportError:
            logger.warning("PyTorch 未安装，使用模拟物体检测")
            self._is_initialized = True
    
    def _load_model(self) -> None:
        if self._model_loaded:
            return
        
        try:
            import torch
            
            self._detector = torch.hub.load(
                'ultralytics/yolov5',
                'yolov5n',
                pretrained=True
            )
            self._detector.to(self._device)
            self._detector.eval()
            self._model_loaded = True
            logger.info("YOLOv5n 模型加载完成")
            
        except Exception as e:
            logger.warning(f"YOLOv5 加载失败: {e}，将使用模拟检测")
            self._model_loaded = True
    
    @timer
    def detect(self, frame: np.ndarray) -> List[ObjectData]:
        if not self._is_initialized:
            self._initialize()
        
        if frame is None:
            return []
        
        if not self._model_loaded:
            self._load_model()
        
        detections = []
        
        if self._detector is not None and self._model_loaded:
            try:
                results = self._detector(frame)
                
                for det in results.xyxy[0]:
                    x1, y1, x2, y2, conf, cls = det.cpu().numpy()
                    
                    if conf >= self.config.confidence_threshold:
                        class_name = self._class_names[int(cls)] if int(cls) < len(self._class_names) else "unknown"
                        
                        h, w = frame.shape[:2]
                        detections.append(ObjectData(
                            class_name=class_name,
                            confidence=float(conf),
                            bounding_box=(x1/w, y1/h, (x2-x1)/w, (y2-y1)/h)
                        ))
            except Exception as e:
                logger.debug(f"物体检测失败: {e}")
        
        return detections
    
    def release(self) -> None:
        if self._detector is not None:
            del self._detector
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._detector = None
        self._model_loaded = False
        self._is_initialized = False
        logger.info("物体检测器已释放")


class VisionEngine(metaclass=SingletonMeta):
    def __init__(self, vision_config: Optional[Dict] = None):
        self.config = vision_config or config.vision
        self._pose_estimator: Optional[PoseEstimator] = None
        self._face_detector: Optional[FaceDetector] = None
        self._object_detector: Optional[ObjectDetector] = None
        
        self._frame_count = 0
        self._is_running = False
        
        logger.info("视觉引擎初始化完成")
    
    def initialize(self) -> None:
        if self.config.enable_pose_tracking:
            self._pose_estimator = PoseEstimator(self.config)
            self._pose_estimator._initialize()
        
        if self.config.enable_face_detection:
            self._face_detector = FaceDetector(self.config)
            self._face_detector._initialize()
        
        if self.config.enable_object_detection:
            self._object_detector = ObjectDetector(self.config)
            self._object_detector._initialize()
        
        self._is_running = True
        logger.info("视觉引擎已初始化")
    
    @timer
    def process_frame(self, frame: np.ndarray) -> VisionOutput:
        self._frame_count += 1
        
        pose_data = None
        face_data = None
        objects = []
        
        if self._pose_estimator is not None and self.config.enable_pose_tracking:
            pose_data = self._pose_estimator.estimate(frame)
        
        if self._face_detector is not None and self.config.enable_face_detection:
            face_data = self._face_detector.detect(frame)
        
        if self._object_detector is not None and self.config.enable_object_detection:
            objects = self._object_detector.detect(frame)
        
        return VisionOutput(
            pose=pose_data,
            face=face_data,
            objects=objects,
            timestamp=time.time(),
            frame_id=self._frame_count
        )
    
    def get_pose_estimator(self) -> Optional[PoseEstimator]:
        return self._pose_estimator
    
    def get_face_detector(self) -> Optional[FaceDetector]:
        return self._face_detector
    
    def get_object_detector(self) -> Optional[ObjectDetector]:
        return self._object_detector
    
    def release(self) -> None:
        if self._pose_estimator is not None:
            self._pose_estimator.release()
        
        if self._face_detector is not None:
            self._face_detector.release()
        
        if self._object_detector is not None:
            self._object_detector.release()
        
        self._is_running = False
        logger.info("视觉引擎已释放")
