from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass
import numpy as np

from src.models.multimodal_model import LightweightMultimodalModel, ModelOutput
from src.config import config
from src.utils.helpers import SingletonMeta


@dataclass
class MultimodalInput:
    text: Optional[str] = None
    images: Optional[List[np.ndarray]] = None
    audio_features: Optional[np.ndarray] = None
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class FusionOutput:
    primary_output: str
    emotion_state: str
    action_suggestion: Optional[str]
    confidence: float
    metadata: Dict[str, Any]


class MultimodalFusionEngine(metaclass=SingletonMeta):
    def __init__(self):
        self.model = LightweightMultimodalModel()
        self._emotion_labels = ["开心", "悲伤", "焦虑", "孤独", "疲惫", "平静"]
        self._action_labels = ["正常", "需要帮助", "紧急情况", "需要陪伴"]
        
        self._emotion_context: Dict[str, float] = {e: 0.0 for e in self._emotion_labels}
        self._context_decay = 0.8
        
        logger.info("多模态融合引擎初始化完成")
    
    def load_models(self) -> None:
        self.model.load_model()
    
    def process(
        self,
        text_input: Optional[str] = None,
        images: Optional[List] = None,
        audio_features: Optional[np.ndarray] = None,
        history: Optional[List[Tuple[str, str]]] = None,
        **kwargs
    ) -> FusionOutput:
        multimodal_input = MultimodalInput(
            text=text_input,
            images=images,
            audio_features=audio_features
        )
        
        emotion_state = self._detect_emotion(multimodal_input)
        self._update_emotion_context(emotion_state)
        
        response = self._generate_response(multimodal_input, emotion_state, history, **kwargs)
        
        action_suggestion = self._suggest_action(emotion_state, multimodal_input)
        
        return FusionOutput(
            primary_output=response.text,
            emotion_state=emotion_state,
            action_suggestion=action_suggestion,
            confidence=response.confidence,
            metadata={
                "emotion_context": self._emotion_context.copy(),
                "model_metadata": response.metadata
            }
        )
    
    def _detect_emotion(self, input_data: MultimodalInput) -> str:
        all_features = []
        
        if input_data.text:
            text_emotion = self._analyze_text_emotion(input_data.text)
            all_features.append(text_emotion)
        
        if input_data.images:
            visual_emotion = self._analyze_visual_emotion(input_data.images)
            all_features.append(visual_emotion)
        
        if input_data.audio_features is not None:
            audio_emotion = self._analyze_audio_emotion(input_data.audio_features)
            all_features.append(audio_emotion)
        
        if not all_features:
            return "平静"
        
        emotion_scores = {}
        for emotion in self._emotion_labels:
            scores = [feat.get(emotion, 0.0) for feat in all_features]
            if scores:
                emotion_scores[emotion] = sum(scores) / len(scores)
        
        if not emotion_scores:
            return "平静"
        
        for emotion, score in emotion_scores.items():
            self._emotion_context[emotion] = (
                self._emotion_context[emotion] * self._context_decay +
                score * (1 - self._context_decay)
            )
        
        dominant_emotion = max(self._emotion_context.items(), key=lambda x: x[1])
        return dominant_emotion[0] if dominant_emotion[1] > 0.3 else "平静"
    
    def _analyze_text_emotion(self, text: str) -> Dict[str, float]:
        emotion_keywords = {
            "开心": ["开心", "高兴", "快乐", "愉快", "好", "棒", "喜欢"],
            "悲伤": ["难过", "伤心", "悲伤", "痛苦", "难受", "孤独"],
            "焦虑": ["担心", "焦虑", "紧张", "害怕", "不安", "心慌"],
            "孤独": ["孤单", "孤独", "寂寞", "没人", "无聊"],
            "疲惫": ["累", "疲惫", "困", "乏力", "没力气"],
            "平静": ["正常", "还好", "一般", "普通"]
        }
        
        text_lower = text.lower()
        scores = {}
        
        for emotion, keywords in emotion_keywords.items():
            score = sum(1 for kw in keywords if kw in text_lower)
            scores[emotion] = min(score / 2.0, 1.0)
        
        return scores
    
    def _analyze_visual_emotion(self, images: List) -> Dict[str, float]:
        return {"平静": 0.5}
    
    def _analyze_audio_emotion(self, features: np.ndarray) -> Dict[str, float]:
        return {"平静": 0.5}
    
    def _update_emotion_context(self, current_emotion: str) -> None:
        for emotion in self._emotion_labels:
            if emotion == current_emotion:
                self._emotion_context[emotion] = min(
                    self._emotion_context[emotion] + 0.2, 1.0
                )
            else:
                self._emotion_context[emotion] *= self._context_decay
    
    def _generate_response(
        self,
        input_data: MultimodalInput,
        emotion_state: str,
        history: Optional[List[Tuple[str, str]]],
        **kwargs
    ) -> ModelOutput:
        enhanced_prompt = self._build_enhanced_prompt(
            input_data.text or "",
            emotion_state
        )
        
        return self.model.chat(
            user_message=enhanced_prompt,
            history=history,
            images=input_data.images,
            **kwargs
        )
    
    def _build_enhanced_prompt(self, user_message: str, emotion_state: str) -> str:
        emotion_guidance = {
            "开心": "用户现在很开心，请用愉快的语气回应，分享这份快乐。",
            "悲伤": "用户现在感到悲伤，请用温暖、共情的语气，给予安慰和支持。",
            "焦虑": "用户现在有些焦虑，请用平静、 reassuring 的语气，帮助他们放松。",
            "孤独": "用户现在感到孤独，请表现出关心和陪伴，让他们感到被重视。",
            "疲惫": "用户现在感到疲惫，请用温和的语气，建议他们好好休息。",
            "平静": "用户情绪平稳，请继续保持亲切、自然的交流。"
        }
        
        guidance = emotion_guidance.get(emotion_state, emotion_guidance["平静"])
        
        return f"""[情绪上下文: {emotion_state}]
{guidance}

用户说: {user_message}"""
    
    def _suggest_action(
        self,
        emotion_state: str,
        input_data: MultimodalInput
    ) -> Optional[str]:
        action_triggers = {
            "悲伤": "建议: 陪伴用户，倾听他们的感受，必要时联系家人",
            "焦虑": "建议: 帮助用户放松，询问是否需要协助",
            "孤独": "建议: 主动与用户聊天，可以推荐一些有趣的活动",
            "疲惫": "建议: 询问用户是否需要休息，提醒他们按时作息"
        }
        
        return action_triggers.get(emotion_state)
    
    def get_emotion_context(self) -> Dict[str, float]:
        return self._emotion_context.copy()
    
    def reset_context(self) -> None:
        self._emotion_context = {e: 0.0 for e in self._emotion_labels}
        logger.info("情感上下文已重置")


from loguru import logger
