from typing import Optional, List, Dict, Any, Tuple, Generator
from dataclasses import dataclass
import numpy as np
import time
from collections import deque
import threading
import queue

from src.config import config
from src.utils.helpers import SingletonMeta, timer
from loguru import logger


@dataclass
class AudioChunk:
    data: np.ndarray
    timestamp: float
    sample_rate: int


@dataclass
class ASRResult:
    text: str
    confidence: float
    language: str
    is_final: bool
    timestamp: float
    audio_duration: float


@dataclass
class WakeWordResult:
    detected: bool
    wake_word: Optional[str]
    confidence: float
    timestamp: float


class SpeechRecognizer:
    def __init__(self, audio_config: Optional[Dict] = None):
        self.config = audio_config or config.audio
        self._model = None
        self._is_initialized = False
        
        self._audio_buffer: deque = deque(maxlen=100)
        self._recording = False
        self._record_thread: Optional[threading.Thread] = None
        self._audio_queue: queue.Queue = queue.Queue()
        
        logger.info(f"初始化语音识别器，模型: {self.config.asr_model}")
    
    def _initialize(self) -> None:
        if self._is_initialized:
            return
        
        try:
            import whisper
            
            model_name = self.config.asr_model.split("/")[-1] if "/" in self.config.asr_model else "base"
            self._model = whisper.load_model(model_name)
            
            self._is_initialized = True
            logger.info(f"Whisper 模型 '{model_name}' 加载完成")
            
        except ImportError:
            logger.warning("Whisper 未安装，使用模拟语音识别")
            self._is_initialized = True
    
    @timer
    def recognize(
        self,
        audio_data: np.ndarray,
        language: Optional[str] = None,
        task: str = "transcribe"
    ) -> ASRResult:
        if not self._is_initialized:
            self._initialize()
        
        start_time = time.time()
        language = language or self.config.language
        
        if self._model is not None:
            try:
                audio_data = audio_data.astype(np.float32)
                if audio_data.max() > 1.0:
                    audio_data = audio_data / 32768.0
                
                result = self._model.transcribe(
                    audio_data,
                    language=language,
                    task=task,
                    verbose=False
                )
                
                text = result.get("text", "").strip()
                confidence = np.mean([
                    seg.get("avg_logprob", 0.0)
                    for seg in result.get("segments", [])
                ]) if result.get("segments") else 0.5
                
                confidence = np.clip((confidence + 1.0) / 2.0, 0.0, 1.0)
                
                return ASRResult(
                    text=text,
                    confidence=float(confidence),
                    language=language,
                    is_final=True,
                    timestamp=time.time(),
                    audio_duration=len(audio_data) / self.config.sample_rate
                )
                
            except Exception as e:
                logger.error(f"语音识别失败: {e}")
        
        return ASRResult(
            text="",
            confidence=0.0,
            language=language,
            is_final=False,
            timestamp=time.time(),
            audio_duration=0.0
        )
    
    def recognize_stream(
        self,
        audio_generator: Generator[np.ndarray, None, None],
        language: Optional[str] = None
    ) -> Generator[ASRResult, None, None]:
        accumulated_audio = []
        silence_count = 0
        max_silence_frames = 10
        
        for audio_chunk in audio_generator:
            accumulated_audio.append(audio_chunk)
            
            rms = np.sqrt(np.mean(audio_chunk ** 2))
            
            if rms < self.config.silence_threshold / 32768.0:
                silence_count += 1
            else:
                silence_count = 0
            
            if silence_count >= max_silence_frames and len(accumulated_audio) > 5:
                full_audio = np.concatenate(accumulated_audio)
                
                result = self.recognize(full_audio, language)
                if result.text:
                    yield result
                
                accumulated_audio = []
                silence_count = 0
    
    def start_recording(self, device_index: int = None) -> None:
        if self._recording:
            logger.warning("录音已在进行中")
            return
        
        try:
            import sounddevice as sd
            
            self._recording = True
            self._audio_queue = queue.Queue()
            
            def callback(indata, frames, time_info, status):
                if status:
                    logger.warning(f"录音状态: {status}")
                self._audio_queue.put(indata.copy())
            
            self._record_thread = threading.Thread(
                target=self._record_loop,
                args=(device_index, callback),
                daemon=True
            )
            self._record_thread.start()
            
            logger.info("开始录音")
            
        except ImportError:
            logger.warning("sounddevice 未安装，无法录音")
    
    def _record_loop(self, device_index: int, callback) -> None:
        import sounddevice as sd
        
        try:
            with sd.InputStream(
                samplerate=self.config.sample_rate,
                channels=self.config.channels,
                dtype='float32',
                blocksize=self.config.chunk_size,
                device=device_index,
                callback=callback
            ):
                while self._recording:
                    time.sleep(0.1)
        except Exception as e:
            logger.error(f"录音错误: {e}")
            self._recording = False
    
    def stop_recording(self) -> None:
        self._recording = False
        if self._record_thread:
            self._record_thread.join(timeout=2.0)
            self._record_thread = None
        logger.info("已停止录音")
    
    def get_audio_chunk(self, timeout: float = 1.0) -> Optional[AudioChunk]:
        try:
            data = self._audio_queue.get(timeout=timeout)
            return AudioChunk(
                data=data.flatten(),
                timestamp=time.time(),
                sample_rate=self.config.sample_rate
            )
        except queue.Empty:
            return None
    
    def is_recording(self) -> bool:
        return self._recording
    
    def release(self) -> None:
        if self._recording:
            self.stop_recording()
        if self._model is not None:
            del self._model
            self._model = None
        self._is_initialized = False
        logger.info("语音识别器已释放")


class WakeWordDetector:
    def __init__(self, audio_config: Optional[Dict] = None):
        self.config = audio_config or config.audio
        self._wake_word = self.config.wake_word
        self._is_initialized = False
        
        self._detection_history: deque = deque(maxlen=5)
        self._cooldown_period = 2.0
        self._last_detection_time = 0
        
        self._wake_word_variants = [
            self._wake_word,
            self._wake_word + "小护",
            "你好" + self._wake_word,
        ]
        
        logger.info(f"初始化唤醒词检测器，唤醒词: {self._wake_word}")
    
    def _initialize(self) -> None:
        if self._is_initialized:
            return
        
        self._is_initialized = True
        logger.info("唤醒词检测器初始化完成")
    
    def detect_from_text(self, text: str) -> WakeWordResult:
        if not self._is_initialized:
            self._initialize()
        
        current_time = time.time()
        if current_time - self._last_detection_time < self._cooldown_period:
            return WakeWordResult(
                detected=False,
                wake_word=None,
                confidence=0.0,
                timestamp=current_time
            )
        
        text_lower = text.lower()
        
        for variant in self._wake_word_variants:
            if variant in text_lower:
                self._last_detection_time = current_time
                self._detection_history.append(True)
                
                return WakeWordResult(
                    detected=True,
                    wake_word=variant,
                    confidence=0.9,
                    timestamp=current_time
                )
        
        self._detection_history.append(False)
        return WakeWordResult(
            detected=False,
            wake_word=None,
            confidence=0.0,
            timestamp=current_time
        )
    
    def detect_from_audio(
        self,
        audio_data: np.ndarray,
        asr: SpeechRecognizer
    ) -> WakeWordResult:
        result = asr.recognize(audio_data)
        
        if result.text:
            return self.detect_from_text(result.text)
        
        return WakeWordResult(
            detected=False,
            wake_word=None,
            confidence=0.0,
            timestamp=time.time()
        )
    
    def set_wake_word(self, wake_word: str) -> None:
        self._wake_word = wake_word
        self._wake_word_variants = [
            wake_word,
            wake_word + "小护",
            "你好" + wake_word,
        ]
        logger.info(f"唤醒词已更新为: {wake_word}")
    
    def get_wake_word(self) -> str:
        return self._wake_word
    
    def get_detection_history(self) -> List[bool]:
        return list(self._detection_history)
    
    def reset_cooldown(self) -> None:
        self._last_detection_time = 0
        logger.info("唤醒词冷却时间已重置")


class TextToSpeech:
    def __init__(self, audio_config: Optional[Dict] = None):
        self.config = audio_config or config.audio
        self._model = None
        self._is_initialized = False
        
        self._playing = False
        self._play_thread: Optional[threading.Thread] = None
        
        logger.info(f"初始化语音合成器，模型: {self.config.tts_model}")
    
    def _initialize(self) -> None:
        if self._is_initialized:
            return
        
        try:
            from TTS.api import TTS
            
            self._model = TTS(self.config.tts_model, progress_bar=False, gpu=False)
            self._is_initialized = True
            logger.info("TTS 模型加载完成")
            
        except ImportError:
            logger.warning("TTS 未安装，使用模拟语音合成")
            self._is_initialized = True
        except Exception as e:
            logger.warning(f"TTS 初始化失败: {e}，使用模拟语音合成")
            self._is_initialized = True
    
    @timer
    def synthesize(
        self,
        text: str,
        output_path: Optional[str] = None,
        language: Optional[str] = None
    ) -> np.ndarray:
        if not self._is_initialized:
            self._initialize()
        
        language = language or self.config.language
        
        if self._model is not None:
            try:
                if output_path:
                    self._model.tts_to_file(text=text, file_path=output_path)
                    logger.info(f"语音已保存到: {output_path}")
                
                wav = self._model.tts(text=text)
                return np.array(wav, dtype=np.float32)
                
            except Exception as e:
                logger.error(f"语音合成失败: {e}")
        
        duration = len(text) * 0.1
        samples = int(duration * self.config.sample_rate)
        silence = np.zeros(samples, dtype=np.float32)
        return silence
    
    def speak(self, text: str, blocking: bool = True) -> None:
        if not text.strip():
            return
        
        audio = self.synthesize(text)
        
        if blocking:
            self._play_audio(audio)
        else:
            if self._play_thread and self._play_thread.is_alive():
                logger.warning("正在播放中，跳过新语音")
                return
            
            self._play_thread = threading.Thread(
                target=self._play_audio,
                args=(audio,),
                daemon=True
            )
            self._play_thread.start()
    
    def _play_audio(self, audio: np.ndarray) -> None:
        if self._playing:
            logger.warning("正在播放中")
            return
        
        try:
            import sounddevice as sd
            
            self._playing = True
            sd.play(audio, self.config.sample_rate)
            sd.wait()
            
        except ImportError:
            logger.debug("sounddevice 未安装，跳过播放")
        except Exception as e:
            logger.error(f"播放失败: {e}")
        finally:
            self._playing = False
    
    def is_playing(self) -> bool:
        return self._playing
    
    def stop(self) -> None:
        try:
            import sounddevice as sd
            sd.stop()
        except Exception:
            pass
        self._playing = False
    
    def release(self) -> None:
        self.stop()
        if self._play_thread:
            self._play_thread.join(timeout=2.0)
            self._play_thread = None
        if self._model is not None:
            del self._model
            self._model = None
        self._is_initialized = False
        logger.info("语音合成器已释放")


class AudioEngine(metaclass=SingletonMeta):
    def __init__(self, audio_config: Optional[Dict] = None):
        self.config = audio_config or config.audio
        self._asr: Optional[SpeechRecognizer] = None
        self._wake_word: Optional[WakeWordDetector] = None
        self._tts: Optional[TextToSpeech] = None
        
        self._conversation_mode = False
        self._is_initialized = False
        
        logger.info("音频引擎初始化完成")
    
    def initialize(self) -> None:
        if self._is_initialized:
            return
        
        self._asr = SpeechRecognizer(self.config)
        self._asr._initialize()
        
        if self.config.enable_wake_word:
            self._wake_word = WakeWordDetector(self.config)
            self._wake_word._initialize()
        
        self._tts = TextToSpeech(self.config)
        self._tts._initialize()
        
        self._is_initialized = True
        logger.info("音频引擎已初始化")
    
    def transcribe(self, audio_data: np.ndarray) -> ASRResult:
        if self._asr is None:
            return ASRResult(
                text="",
                confidence=0.0,
                language=self.config.language,
                is_final=False,
                timestamp=time.time(),
                audio_duration=0.0
            )
        return self._asr.recognize(audio_data)
    
    def check_wake_word(self, text: str) -> WakeWordResult:
        if self._wake_word is None:
            return WakeWordResult(
                detected=False,
                wake_word=None,
                confidence=0.0,
                timestamp=time.time()
            )
        return self._wake_word.detect_from_text(text)
    
    def speak(self, text: str, blocking: bool = True) -> None:
        if self._tts is not None:
            self._tts.speak(text, blocking)
    
    def start_listening(self) -> None:
        if self._asr is not None:
            self._asr.start_recording()
    
    def stop_listening(self) -> None:
        if self._asr is not None:
            self._asr.stop_recording()
    
    def get_audio_chunk(self, timeout: float = 1.0) -> Optional[AudioChunk]:
        if self._asr is not None:
            return self._asr.get_audio_chunk(timeout)
        return None
    
    def set_conversation_mode(self, enabled: bool) -> None:
        self._conversation_mode = enabled
        logger.info(f"对话模式: {'开启' if enabled else '关闭'}")
    
    def is_in_conversation(self) -> bool:
        return self._conversation_mode
    
    def get_asr(self) -> Optional[SpeechRecognizer]:
        return self._asr
    
    def get_wake_word_detector(self) -> Optional[WakeWordDetector]:
        return self._wake_word
    
    def get_tts(self) -> Optional[TextToSpeech]:
        return self._tts
    
    def release(self) -> None:
        if self._asr is not None:
            self._asr.release()
        if self._wake_word is not None:
            pass
        if self._tts is not None:
            self._tts.release()
        self._is_initialized = False
        logger.info("音频引擎已释放")
