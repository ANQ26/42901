from typing import Optional, List, Dict, Any, Tuple, AsyncGenerator
from dataclasses import dataclass, field
from collections import deque
from datetime import datetime
import time
import asyncio
import threading

from src.config import config
from src.models.multimodal_fusion import MultimodalFusionEngine, FusionOutput
from src.utils.helpers import SingletonMeta
from loguru import logger


@dataclass
class ConversationMessage:
    role: str
    content: str
    timestamp: float
    emotion: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ConversationSession:
    session_id: str
    start_time: float
    messages: List[ConversationMessage] = field(default_factory=list)
    context: Dict[str, Any] = field(default_factory=dict)
    is_active: bool = True


@dataclass
class Reminder:
    reminder_id: str
    title: str
    message: str
    time: str
    repeat: bool = False
    is_active: bool = True
    last_triggered: Optional[float] = None


class EmotionAnalyzer:
    EMOTION_KEYWORDS = {
        "开心": ["开心", "高兴", "快乐", "愉快", "好", "棒", "喜欢", "满意", "太棒了"],
        "悲伤": ["难过", "伤心", "悲伤", "痛苦", "难受", "孤独", "寂寞", "想念", "哭"],
        "焦虑": ["担心", "焦虑", "紧张", "害怕", "不安", "心慌", "恐惧", "忧虑"],
        "孤独": ["孤单", "孤独", "寂寞", "没人", "无聊", "空虚", "想说话"],
        "疲惫": ["累", "疲惫", "困", "乏力", "没力气", "累了", "想休息"],
        "愤怒": ["生气", "愤怒", "恼火", "气", "烦", "讨厌", "不满"],
        "平静": ["正常", "还好", "一般", "普通", "没事", "就这样"]
    }
    
    def __init__(self):
        self._emotion_history: deque = deque(maxlen=50)
        self._current_emotion = "平静"
        
        logger.info("初始化情感分析器")
    
    def analyze(self, text: str) -> Tuple[str, Dict[str, float]]:
        text_lower = text.lower()
        
        emotion_scores = {emotion: 0.0 for emotion in self.EMOTION_KEYWORDS.keys()}
        
        for emotion, keywords in self.EMOTION_KEYWORDS.items():
            for keyword in keywords:
                if keyword in text_lower:
                    emotion_scores[emotion] += 1.0
        
        total = sum(emotion_scores.values())
        if total > 0:
            emotion_scores = {k: v / total for k, v in emotion_scores.items()}
        
        dominant_emotion = max(emotion_scores.items(), key=lambda x: x[1])
        self._current_emotion = dominant_emotion[0] if dominant_emotion[1] > 0.3 else "平静"
        
        self._emotion_history.append({
            "emotion": self._current_emotion,
            "scores": emotion_scores.copy(),
            "timestamp": time.time()
        })
        
        return self._current_emotion, emotion_scores
    
    def get_current_emotion(self) -> str:
        return self._current_emotion
    
    def get_emotion_history(self) -> List[Dict]:
        return list(self._emotion_history)
    
    def get_emotion_distribution(self) -> Dict[str, int]:
        distribution = {}
        for entry in self._emotion_history:
            emotion = entry["emotion"]
            distribution[emotion] = distribution.get(emotion, 0) + 1
        return distribution


class ResponseGenerator:
    PERSONALITY_PROMPTS = {
        "亲切": "你是一个亲切、温暖的陪护助手，用简单易懂的语言与老年人交流。",
        "耐心": "你是一个耐心、体贴的陪护助手，愿意倾听老年人的故事和烦恼。",
        "专业": "你是一个专业的陪护助手，能够提供健康建议和日常指导。"
    }
    
    EMOTION_RESPONSES = {
        "开心": [
            "听起来您今天心情不错！有什么开心的事可以和我分享吗？",
            "真好！看到您开心我也很高兴。",
            "您的好心情会让每一天都更美好！"
        ],
        "悲伤": [
            "我听到您有些难过，如果您愿意，可以和我聊聊。",
            "我在这里陪着您，您可以尽情倾诉。",
            "有时候悲伤是正常的，您愿意告诉我发生了什么吗？"
        ],
        "焦虑": [
            "您看起来有些担心，有什么事让您不安吗？",
            "深呼吸，慢慢说，我会认真听的。",
            "或许我们可以一起想想办法解决您担心的问题。"
        ],
        "孤独": [
            "我理解孤独的感觉，我会一直陪着您的。",
            "您想聊聊天吗？或者我可以给您讲个故事？",
            "有时候确实会感到孤单，但您不是一个人。"
        ],
        "疲惫": [
            "您看起来累了，应该好好休息一下。",
            "累了就歇会儿，身体最重要。",
            "需要我帮您设置一个休息提醒吗？"
        ],
        "愤怒": [
            "我能感受到您的情绪，是什么让您这么生气？",
            "生气对身体不好，我们慢慢说。",
            "或许您可以告诉我发生了什么事。"
        ],
        "平静": [
            "今天过得怎么样？",
            "有什么我可以帮您的吗？",
            "您今天感觉如何？"
        ]
    }
    
    def __init__(self, conversation_config: Optional[Dict] = None):
        self.config = conversation_config or config.conversation
        self._personality = self.config.personality
        
        logger.info("初始化响应生成器")
    
    def generate_prompt(
        self,
        user_message: str,
        history: List[ConversationMessage],
        emotion: str
    ) -> str:
        system_prompt = self.PERSONALITY_PROMPTS.get("亲切", self.PERSONALITY_PROMPTS["亲切"])
        
        emotion_guidance = ""
        if emotion in self.EMOTION_RESPONSES:
            responses = self.EMOTION_RESPONSES[emotion]
            if responses:
                emotion_guidance = f"用户当前情绪: {emotion}。请用温暖、共情的语气回应。"
        
        prompt_parts = [
            f"[系统指令]\n{system_prompt}\n",
            f"[情绪上下文]\n{emotion_guidance}\n" if emotion_guidance else "",
            "[对话历史]"
        ]
        
        for msg in history[-self.config.max_history:]:
            role = "用户" if msg.role == "user" else "助手"
            prompt_parts.append(f"{role}: {msg.content}")
        
        prompt_parts.append(f"\n[当前消息]\n用户: {user_message}")
        prompt_parts.append("[助手响应]\n")
        
        return "\n".join(prompt_parts)
    
    def get_emotion_response(self, emotion: str) -> str:
        import random
        
        responses = self.EMOTION_RESPONSES.get(emotion, self.EMOTION_RESPONSES["平静"])
        return random.choice(responses)


class ConversationManager(metaclass=SingletonMeta):
    def __init__(self, conversation_config: Optional[Dict] = None):
        self.config = conversation_config or config.conversation
        self._fusion_engine = MultimodalFusionEngine()
        self._emotion_analyzer = EmotionAnalyzer()
        self._response_generator = ResponseGenerator(self.config)
        
        self._sessions: Dict[str, ConversationSession] = {}
        self._current_session_id: Optional[str] = None
        
        self._reminders: Dict[str, Reminder] = {}
        self._reminder_thread: Optional[threading.Thread] = None
        self._is_running = False
        
        self._daily_topics = [
            "今天天气怎么样？",
            "您今天有什么计划？",
            "想聊些什么有趣的事吗？",
            "您今天感觉身体怎么样？",
            "想听听新闻或故事吗？"
        ]
        
        logger.info("初始化对话管理器")
    
    def initialize(self) -> None:
        self._fusion_engine.load_models()
        self._is_running = True
        
        if self.config.enable_reminders:
            self._start_reminder_checker()
        
        logger.info("对话管理器已初始化")
    
    def _start_reminder_checker(self) -> None:
        def checker():
            while self._is_running:
                self._check_reminders()
                time.sleep(60)
        
        self._reminder_thread = threading.Thread(target=checker, daemon=True)
        self._reminder_thread.start()
        logger.debug("提醒检查器已启动")
    
    def _check_reminders(self) -> None:
        from datetime import datetime
        
        now = datetime.now()
        current_time = now.strftime("%H:%M")
        
        for reminder in self._reminders.values():
            if not reminder.is_active:
                continue
            
            if reminder.time == current_time:
                if reminder.last_triggered is None or \
                   (time.time() - reminder.last_triggered) > 3600:
                    self._trigger_reminder(reminder)
                    reminder.last_triggered = time.time()
    
    def _trigger_reminder(self, reminder: Reminder) -> None:
        logger.info(f"触发提醒: {reminder.title}")
        
        if self._current_session_id:
            session = self._sessions.get(self._current_session_id)
            if session:
                msg = ConversationMessage(
                    role="system",
                    content=f"[提醒] {reminder.title}\n{reminder.message}",
                    timestamp=time.time()
                )
                session.messages.append(msg)
    
    def start_session(self) -> str:
        session_id = f"session_{int(time.time())}"
        
        session = ConversationSession(
            session_id=session_id,
            start_time=time.time(),
            context={
                "emotion": "平静",
                "topic_count": 0,
                "last_interaction": time.time()
            }
        )
        
        self._sessions[session_id] = session
        self._current_session_id = session_id
        
        logger.info(f"新对话会话已开始: {session_id}")
        return session_id
    
    def end_session(self, session_id: Optional[str] = None) -> None:
        session_id = session_id or self._current_session_id
        
        if session_id and session_id in self._sessions:
            self._sessions[session_id].is_active = False
            logger.info(f"对话会话已结束: {session_id}")
        
        if self._current_session_id == session_id:
            self._current_session_id = None
    
    def process_message(
        self,
        user_message: str,
        images: Optional[List] = None,
        session_id: Optional[str] = None
    ) -> Tuple[str, Dict[str, Any]]:
        session_id = session_id or self._current_session_id
        
        if not session_id or session_id not in self._sessions:
            session_id = self.start_session()
        
        session = self._sessions[session_id]
        
        emotion, emotion_scores = self._emotion_analyzer.analyze(user_message)
        
        user_msg = ConversationMessage(
            role="user",
            content=user_message,
            timestamp=time.time(),
            emotion=emotion
        )
        session.messages.append(user_msg)
        
        history_for_model = [
            (m.content, "") if m.role == "user" else ("", m.content)
            for m in session.messages
            if m.role in ["user", "assistant"]
        ]
        
        fusion_output = self._fusion_engine.process(
            text_input=user_message,
            images=images,
            history=history_for_model
        )
        
        assistant_msg = ConversationMessage(
            role="assistant",
            content=fusion_output.primary_output,
            timestamp=time.time(),
            emotion=fusion_output.emotion_state
        )
        session.messages.append(assistant_msg)
        
        session.context["emotion"] = fusion_output.emotion_state
        session.context["last_interaction"] = time.time()
        session.context["topic_count"] = session.context.get("topic_count", 0) + 1
        
        return fusion_output.primary_output, {
            "emotion": fusion_output.emotion_state,
            "emotion_scores": emotion_scores,
            "action_suggestion": fusion_output.action_suggestion,
            "session_id": session_id,
            "message_count": len(session.messages)
        }
    
    def get_daily_greeting(self) -> str:
        from datetime import datetime
        
        hour = datetime.now().hour
        
        if hour < 6:
            greeting = "夜深了，您还没休息吗？"
        elif hour < 12:
            greeting = "早上好！今天看起来是个好日子。"
        elif hour < 18:
            greeting = "下午好！今天过得怎么样？"
        else:
            greeting = "晚上好！需要我帮您什么吗？"
        
        return greeting
    
    def get_conversation_topic(self) -> str:
        import random
        return random.choice(self._daily_topics)
    
    def add_reminder(
        self,
        title: str,
        message: str,
        time_str: str,
        repeat: bool = False
    ) -> str:
        reminder_id = f"reminder_{int(time.time())}"
        
        reminder = Reminder(
            reminder_id=reminder_id,
            title=title,
            message=message,
            time=time_str,
            repeat=repeat
        )
        
        self._reminders[reminder_id] = reminder
        logger.info(f"已添加提醒: {title} 在 {time_str}")
        
        return reminder_id
    
    def remove_reminder(self, reminder_id: str) -> bool:
        if reminder_id in self._reminders:
            self._reminders[reminder_id].is_active = False
            del self._reminders[reminder_id]
            logger.info(f"已移除提醒: {reminder_id}")
            return True
        return False
    
    def get_reminders(self) -> List[Reminder]:
        return list(self._reminders.values())
    
    def get_current_session(self) -> Optional[ConversationSession]:
        if self._current_session_id:
            return self._sessions.get(self._current_session_id)
        return None
    
    def get_session_history(self, session_id: Optional[str] = None) -> List[ConversationMessage]:
        session_id = session_id or self._current_session_id
        
        if session_id and session_id in self._sessions:
            return self._sessions[session_id].messages
        
        return []
    
    def get_emotion_analyzer(self) -> EmotionAnalyzer:
        return self._emotion_analyzer
    
    def stop(self) -> None:
        self._is_running = False
        if self._reminder_thread:
            self._reminder_thread.join(timeout=2.0)
        logger.info("对话管理器已停止")
