from typing import Optional, List, Dict, Any, Tuple, AsyncGenerator, Callable, Union, TypeVar
from dataclasses import dataclass, field, asdict
from collections import deque
from datetime import datetime
from enum import Enum, auto
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from threading import RLock, Condition, Event, current_thread
import asyncio
import threading
import time
import json
import sys
import traceback
from pathlib import Path
from contextlib import contextmanager
from functools import wraps
import inspect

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


T = TypeVar('T')


class TaskPriority(Enum):
    CRITICAL = 0
    HIGH = 1
    NORMAL = 2
    LOW = 3
    BACKGROUND = 4


class TaskStatus(Enum):
    PENDING = auto()
    RUNNING = auto()
    COMPLETED = auto()
    FAILED = auto()
    TIMEOUT = auto()
    CANCELLED = auto()


class SystemState(Enum):
    INITIALIZING = auto()
    RUNNING = auto()
    PAUSED = auto()
    STOPPING = auto()
    STOPPED = auto()
    ERROR = auto()


@dataclass
class SystemStatus:
    is_running: bool
    state: SystemState
    timestamp: float
    modules: Dict[str, bool]
    active_alerts: int
    conversation_active: bool
    current_activity: str
    current_emotion: str
    device_count: int
    task_queue_size: int
    active_tasks: int
    error_count: int
    uptime_seconds: float


@dataclass
class SystemEvent:
    event_id: str
    event_type: str
    source: str
    data: Dict[str, Any]
    timestamp: float
    priority: TaskPriority = TaskPriority.NORMAL


@dataclass
class ScheduledTask:
    task_id: str
    name: str
    coroutine: Optional[Callable]
    interval_seconds: Optional[float]
    priority: TaskPriority
    max_retries: int = 3
    timeout_seconds: float = 30.0
    last_execution_time: float = 0.0
    execution_count: int = 0
    error_count: int = 0
    is_enabled: bool = True
    is_one_shot: bool = False


@dataclass
class PerformanceMetrics:
    tick_count: int = 0
    total_elapsed_ms: float = 0.0
    avg_tick_ms: float = 0.0
    max_tick_ms: float = 0.0
    min_tick_ms: float = float('inf')
    tasks_executed: int = 0
    tasks_failed: int = 0
    last_report_time: float = 0.0


class ValidationError(Exception):
    def __init__(self, message: str, field: str = None, value: Any = None):
        self.message = message
        self.field = field
        self.value = value
        super().__init__(message)


class InitializationError(Exception):
    def __init__(self, message: str, module: str = None, original_error: Exception = None):
        self.message = message
        self.module = module
        self.original_error = original_error
        super().__init__(message)


class ResourceReleaseError(Exception):
    def __init__(self, message: str, resource: str = None, original_error: Exception = None):
        self.message = message
        self.resource = resource
        self.original_error = original_error
        super().__init__(message)


class InputValidator:
    def __init__(self, validation_config):
        self.config = validation_config
        self._enabled = self.config.enable_input_validation
    
    @contextmanager
    def validate_context(self, operation_name: str):
        if not self._enabled:
            yield
            return
        
        try:
            yield
        except ValidationError as e:
            logger.warning(f"[{operation_name}] 校验失败: {e.message}")
            raise
        except Exception as e:
            logger.error(f"[{operation_name}] 校验过程中发生错误: {e}")
            raise
    
    def validate_string(
        self,
        value: str,
        field_name: str,
        min_length: int = 0,
        max_length: int = None,
        allow_empty: bool = False
    ) -> None:
        if not self._enabled:
            return
        
        if value is None:
            if not allow_empty:
                raise ValidationError(f"{field_name} 不能为 None", field_name, value)
            return
        
        if not isinstance(value, str):
            raise ValidationError(f"{field_name} 必须是字符串类型，实际类型: {type(value)}", field_name, value)
        
        if not allow_empty and not value.strip():
            raise ValidationError(f"{field_name} 不能为空字符串", field_name, value)
        
        if len(value) < min_length:
            raise ValidationError(
                f"{field_name} 长度不能小于 {min_length}，实际长度: {len(value)}",
                field_name, value
            )
        
        if max_length and len(value) > max_length:
            raise ValidationError(
                f"{field_name} 长度不能超过 {max_length}，实际长度: {len(value)}",
                field_name, value
            )
    
    def validate_numeric(
        self,
        value: Union[int, float],
        field_name: str,
        min_value: Union[int, float] = None,
        max_value: Union[int, float] = None,
        allow_none: bool = False
    ) -> None:
        if not self._enabled:
            return
        
        if value is None:
            if not allow_none:
                raise ValidationError(f"{field_name} 不能为 None", field_name, value)
            return
        
        if not isinstance(value, (int, float)):
            raise ValidationError(
                f"{field_name} 必须是数值类型，实际类型: {type(value)}",
                field_name, value
            )
        
        if min_value is not None and value < min_value:
            raise ValidationError(
                f"{field_name} 不能小于 {min_value}，实际值: {value}",
                field_name, value
            )
        
        if max_value is not None and value > max_value:
            raise ValidationError(
                f"{field_name} 不能大于 {max_value}，实际值: {value}",
                field_name, value
            )
    
    def validate_list(
        self,
        value: List,
        field_name: str,
        min_length: int = 0,
        max_length: int = None,
        element_type: Optional[Type] = None
    ) -> None:
        if not self._enabled:
            return
        
        if not isinstance(value, list):
            raise ValidationError(
                f"{field_name} 必须是列表类型，实际类型: {type(value)}",
                field_name, value
            )
        
        if len(value) < min_length:
            raise ValidationError(
                f"{field_name} 长度不能小于 {min_length}，实际长度: {len(value)}",
                field_name, value
            )
        
        if max_length and len(value) > max_length:
            raise ValidationError(
                f"{field_name} 长度不能超过 {max_length}，实际长度: {len(value)}",
                field_name, value
            )
        
        if element_type:
            for i, elem in enumerate(value):
                if not isinstance(elem, element_type):
                    raise ValidationError(
                        f"{field_name}[{i}] 必须是 {element_type} 类型，实际类型: {type(elem)}",
                        f"{field_name}[{i}]", elem
                    )
    
    def validate_dict(
        self,
        value: Dict,
        field_name: str,
        required_keys: Optional[List[str]] = None
    ) -> None:
        if not self._enabled:
            return
        
        if not isinstance(value, dict):
            raise ValidationError(
                f"{field_name} 必须是字典类型，实际类型: {type(value)}",
                field_name, value
            )
        
        if required_keys:
            for key in required_keys:
                if key not in value:
                    raise ValidationError(
                        f"{field_name} 缺少必需的键: {key}",
                        field_name, value
                    )


class ThreadSafeResource:
    def __init__(self, lock_timeout: float = 5.0):
        self._lock = RLock()
        self._lock_timeout = lock_timeout
        self._is_released = False
    
    @contextmanager
    def acquire(self, timeout: Optional[float] = None):
        if self._is_released:
            raise ResourceReleaseError("资源已被释放")
        
        timeout = timeout or self._lock_timeout
        acquired = self._lock.acquire(timeout=timeout)
        
        if not acquired:
            raise TimeoutError(f"获取锁超时 ({timeout}秒)")
        
        try:
            yield
        finally:
            self._lock.release()
    
    def is_locked(self) -> bool:
        return self._lock.acquire(blocking=False)
    
    def mark_released(self) -> None:
        self._is_released = True


class EventBus:
    def __init__(self):
        self._subscribers: Dict[str, List[Tuple[Callable, TaskPriority]]] = {}
        self._event_history: deque = deque(maxlen=1000)
        self._lock = RLock()
        
        logger.info("初始化事件总线")
    
    def subscribe(
        self,
        event_type: str,
        callback: Callable,
        priority: TaskPriority = TaskPriority.NORMAL
    ) -> None:
        with self._lock:
            if event_type not in self._subscribers:
                self._subscribers[event_type] = []
            self._subscribers[event_type].append((callback, priority))
            logger.debug(f"已订阅事件类型: {event_type} (优先级: {priority.name})")
    
    def unsubscribe(self, event_type: str, callback: Callable) -> None:
        with self._lock:
            if event_type in self._subscribers:
                self._subscribers[event_type] = [
                    (cb, p) for cb, p in self._subscribers[event_type]
                    if cb != callback
                ]
                logger.debug(f"已取消订阅事件类型: {event_type}")
    
    def publish(self, event: SystemEvent) -> None:
        with self._lock:
            self._event_history.append(event)
        
        subscribers = []
        with self._lock:
            if event.event_type in self._subscribers:
                subscribers.extend(self._subscribers[event.event_type])
            if "*" in self._subscribers:
                subscribers.extend(self._subscribers["*"])
        
        subscribers.sort(key=lambda x: x[1].value)
        
        for callback, priority in subscribers:
            try:
                callback(event)
            except Exception as e:
                logger.error(f"事件回调执行失败 [{priority.name}]: {e}")
                logger.debug(traceback.format_exc())
        
        logger.debug(f"已发布事件: {event.event_type} (优先级: {event.priority.name})")
    
    def get_event_history(
        self,
        event_type: Optional[str] = None,
        limit: int = 100
    ) -> List[SystemEvent]:
        with self._lock:
            events = list(self._event_history)
        
        if event_type:
            events = [e for e in events if e.event_type == event_type]
        
        return events[-limit:]


class TaskScheduler:
    def __init__(self, scheduler_config, validator: InputValidator):
        self.config = scheduler_config
        self.validator = validator
        
        self._tasks: Dict[str, ScheduledTask] = {}
        self._pending_tasks: List[Tuple[float, str]] = []
        self._lock = RLock()
        self._condition = Condition(self._lock)
        
        self._executor: Optional[ThreadPoolExecutor] = None
        self._running = False
        self._async_loop: Optional[asyncio.AbstractEventLoop] = None
        
        self._active_futures: Dict[str, Future] = {}
        self._task_results: Dict[str, Any] = {}
        
        logger.info(f"初始化任务调度器 (最大并发: {self.config.max_concurrent_tasks})")
    
    def start(self) -> None:
        with self._lock:
            if self._running:
                logger.warning("任务调度器已在运行中")
                return
            
            self._running = True
            self._executor = ThreadPoolExecutor(
                max_workers=self.config.max_concurrent_tasks,
                thread_name_prefix="task_worker"
            )
            
            logger.info("任务调度器已启动")
    
    def stop(self, wait: bool = True) -> None:
        with self._lock:
            if not self._running:
                return
            
            self._running = False
            self._condition.notify_all()
        
        if self._executor:
            logger.info("正在停止任务调度器...")
            self._executor.shutdown(wait=wait)
            self._executor = None
        
        with self._lock:
            self._active_futures.clear()
        
        logger.info("任务调度器已停止")
    
    def schedule_task(
        self,
        name: str,
        coroutine: Callable,
        interval_seconds: Optional[float] = None,
        priority: TaskPriority = TaskPriority.NORMAL,
        max_retries: int = 3,
        timeout_seconds: float = 30.0,
        is_one_shot: bool = False,
        delay_seconds: float = 0.0
    ) -> str:
        with self.validator.validate_context("schedule_task"):
            self.validator.validate_string(name, "task_name", min_length=1)
            
            if interval_seconds is not None:
                self.validator.validate_numeric(
                    interval_seconds, "interval_seconds", min_value=0.001
                )
        
        task_id = f"task_{int(time.time() * 1000)}_{name.replace(' ', '_')}"
        
        with self._lock:
            task = ScheduledTask(
                task_id=task_id,
                name=name,
                coroutine=coroutine,
                interval_seconds=interval_seconds,
                priority=priority,
                max_retries=max_retries,
                timeout_seconds=timeout_seconds,
                is_one_shot=is_one_shot
            )
            
            self._tasks[task_id] = task
            
            scheduled_time = time.time() + delay_seconds
            self._pending_tasks.append((scheduled_time, task_id))
            self._pending_tasks.sort(key=lambda x: x[0])
            
            self._condition.notify()
        
        logger.info(f"已调度任务: {name} (ID: {task_id}, 间隔: {interval_seconds}秒)")
        return task_id
    
    def cancel_task(self, task_id: str) -> bool:
        with self._lock:
            if task_id not in self._tasks:
                return False
            
            self._tasks[task_id].is_enabled = False
            self._pending_tasks = [
                (t, tid) for t, tid in self._pending_tasks
                if tid != task_id
            ]
            
            if task_id in self._active_futures:
                self._active_futures[task_id].cancel()
            
            logger.info(f"已取消任务: {task_id}")
            return True
    
    def get_pending_tasks(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                {
                    "task_id": task_id,
                    "name": self._tasks[task_id].name,
                    "scheduled_time": scheduled_time,
                    "priority": self._tasks[task_id].priority.name
                }
                for scheduled_time, task_id in self._pending_tasks
            ]
    
    def _execute_task(self, task: ScheduledTask) -> Any:
        start_time = time.time()
        task.execution_count += 1
        
        try:
            logger.debug(f"执行任务: {task.name}")
            
            if inspect.iscoroutinefunction(task.coroutine):
                if self._async_loop and self.config.enable_coroutine_tasks:
                    result = asyncio.run_coroutine_threadsafe(
                        task.coroutine(),
                        self._async_loop
                    ).result(timeout=task.timeout_seconds)
                else:
                    result = asyncio.run(task.coroutine())
            else:
                result = task.coroutine()
            
            task.error_count = 0
            
            elapsed = (time.time() - start_time) * 1000
            logger.debug(f"任务完成: {task.name} ({elapsed:.2f}ms)")
            
            return result
            
        except Exception as e:
            task.error_count += 1
            elapsed = (time.time() - start_time) * 1000
            
            should_retry = task.error_count < task.max_retries
            
            logger.error(
                f"任务执行失败: {task.name} "
                f"(错误次数: {task.error_count}/{task.max_retries}, "
                f"耗时: {elapsed:.2f}ms, "
                f"重试: {'是' if should_retry else '否'})"
            )
            logger.debug(traceback.format_exc())
            
            if should_retry:
                raise
            
            return None
    
    def tick(self) -> int:
        if not self._running or not self._executor:
            return 0
        
        executed_count = 0
        current_time = time.time()
        
        with self._lock:
            tasks_to_execute = []
            remaining_tasks = []
            
            for scheduled_time, task_id in self._pending_tasks:
                if scheduled_time <= current_time:
                    if task_id in self._tasks:
                        task = self._tasks[task_id]
                        if task.is_enabled and task_id not in self._active_futures:
                            tasks_to_execute.append(task)
                            
                            if task.interval_seconds and not task.is_one_shot:
                                next_scheduled = current_time + task.interval_seconds
                                remaining_tasks.append((next_scheduled, task_id))
                            elif not task.is_one_shot:
                                remaining_tasks.append((scheduled_time, task_id))
                else:
                    remaining_tasks.append((scheduled_time, task_id))
            
            self._pending_tasks = sorted(remaining_tasks, key=lambda x: x[0])
        
        for task in tasks_to_execute:
            try:
                future = self._executor.submit(self._execute_task, task)
                future.add_done_callback(
                    lambda f, tid=task.task_id: self._on_task_complete(f, tid)
                )
                
                with self._lock:
                    self._active_futures[task.task_id] = future
                
                executed_count += 1
                
            except Exception as e:
                logger.error(f"提交任务失败: {task.name}, 错误: {e}")
        
        return executed_count
    
    def _on_task_complete(self, future: Future, task_id: str) -> None:
        with self._lock:
            if task_id in self._active_futures:
                del self._active_futures[task_id]
        
        try:
            result = future.result(timeout=0.1)
            self._task_results[task_id] = result
        except Exception as e:
            logger.debug(f"任务结果获取失败: {task_id}, 错误: {e}")
    
    def get_queue_size(self) -> int:
        with self._lock:
            return len(self._pending_tasks)
    
    def get_active_task_count(self) -> int:
        with self._lock:
            return len(self._active_futures)


class MainLoop:
    def __init__(
        self,
        system: 'SmartCareSystem',
        loop_config,
        scheduler: TaskScheduler,
        validator: InputValidator
    ):
        self._system = system
        self._config = loop_config
        self._scheduler = scheduler
        self._validator = validator
        
        self._running = False
        self._paused = False
        self._tick_count = 0
        self._start_time = 0.0
        
        self._consecutive_errors = 0
        self._last_error_time = 0.0
        
        self._performance = PerformanceMetrics()
        self._tick_times: deque = deque(maxlen=1000)
        
        self._lock = RLock()
        self._pause_condition = Condition(self._lock)
        
        self._health_report_task_id: Optional[str] = None
        self._performance_report_task_id: Optional[str] = None
        
        logger.info("初始化主循环")
    
    def start(self) -> bool:
        with self._lock:
            if self._running:
                logger.warning("主循环已在运行中")
                return True
            
            self._running = True
            self._start_time = time.time()
            self._tick_count = 0
            self._consecutive_errors = 0
            self._performance = PerformanceMetrics()
            self._performance.last_report_time = self._start_time
        
        self._setup_scheduled_tasks()
        
        logger.info("主循环已启动")
        return True
    
    def _setup_scheduled_tasks(self) -> None:
        if self._config.enable_health_task:
            self._health_report_task_id = self._scheduler.schedule_task(
                name="health_report",
                coroutine=self._health_report_task,
                interval_seconds=self._config.health_report_interval,
                priority=TaskPriority.LOW,
                timeout_seconds=30.0
            )
        
        if self._config.enable_performance_monitoring:
            self._performance_report_task_id = self._scheduler.schedule_task(
                name="performance_report",
                coroutine=self._performance_report_task,
                interval_seconds=self._config.performance_report_interval,
                priority=TaskPriority.BACKGROUND,
                timeout_seconds=10.0
            )
        
        if self._config.daily_check_in_enabled:
            self._scheduler.schedule_task(
                name="daily_check_in",
                coroutine=self._daily_check_in_task,
                interval_seconds=86400.0,
                priority=TaskPriority.NORMAL,
                timeout_seconds=60.0
            )
    
    def stop(self) -> None:
        with self._lock:
            if not self._running:
                return
            
            self._running = False
            self._pause_condition.notify_all()
        
        if self._health_report_task_id:
            self._scheduler.cancel_task(self._health_report_task_id)
        
        if self._performance_report_task_id:
            self._scheduler.cancel_task(self._performance_report_task_id)
        
        logger.info("主循环已停止")
    
    def pause(self) -> None:
        with self._lock:
            if not self._running or self._paused:
                return
            
            self._paused = True
            logger.info("主循环已暂停")
    
    def resume(self) -> None:
        with self._lock:
            if not self._paused:
                return
            
            self._paused = False
            self._pause_condition.notify_all()
            logger.info("主循环已恢复")
    
    def run(self) -> None:
        logger.info("主循环开始执行")
        
        while self._running:
            try:
                with self._lock:
                    while self._paused and self._running:
                        self._pause_condition.wait(timeout=1.0)
                    
                    if not self._running:
                        break
                
                tick_start = time.perf_counter()
                
                self._pre_tick()
                
                executed = self._scheduler.tick()
                
                self._process_pending_events()
                
                tick_end = time.perf_counter()
                tick_elapsed = (tick_end - tick_start) * 1000
                
                self._update_performance(tick_elapsed)
                
                sleep_time = self._config.tick_interval - (tick_elapsed / 1000.0)
                if sleep_time > 0:
                    time.sleep(sleep_time)
                
                self._consecutive_errors = 0
                
            except Exception as e:
                self._handle_loop_error(e)
        
        logger.info("主循环执行结束")
    
    def _pre_tick(self) -> None:
        self._tick_count += 1
    
    def _process_pending_events(self) -> None:
        pass
    
    def _update_performance(self, tick_elapsed_ms: float) -> None:
        self._tick_times.append(tick_elapsed_ms)
        
        self._performance.tick_count += 1
        self._performance.total_elapsed_ms += tick_elapsed_ms
        self._performance.avg_tick_ms = (
            self._performance.total_elapsed_ms / self._performance.tick_count
        )
        self._performance.max_tick_ms = max(self._performance.max_tick_ms, tick_elapsed_ms)
        self._performance.min_tick_ms = min(self._performance.min_tick_ms, tick_elapsed_ms)
    
    def _handle_loop_error(self, error: Exception) -> None:
        current_time = time.time()
        
        if current_time - self._last_error_time < self._config.error_cooldown_seconds:
            self._consecutive_errors += 1
        else:
            self._consecutive_errors = 1
        
        self._last_error_time = current_time
        
        error_type = type(error).__name__
        logger.error(
            f"主循环错误 ({self._consecutive_errors}/{self._config.max_consecutive_errors}): "
            f"{error_type}: {error}"
        )
        logger.debug(traceback.format_exc())
        
        if self._consecutive_errors >= self._config.max_consecutive_errors:
            logger.critical(
                f"连续错误次数超过阈值 ({self._config.max_consecutive_errors})，"
                f"系统将进入错误状态"
            )
            self._system._state = SystemState.ERROR
            self._system._publish_event(
                "system.error",
                "main_loop",
                {
                    "error_type": error_type,
                    "error_message": str(error),
                    "consecutive_errors": self._consecutive_errors
                }
            )
        
        sleep_time = min(
            self._config.error_cooldown_seconds,
            2 ** self._consecutive_errors
        )
        logger.debug(f"错误冷却，等待 {sleep_time} 秒...")
        time.sleep(sleep_time)
    
    def _health_report_task(self) -> Dict[str, Any]:
        try:
            summary = self._system.get_health_summary()
            
            logger.info(f"健康报告: {json.dumps(summary, ensure_ascii=False, default=str)}")
            
            return summary
        except Exception as e:
            logger.error(f"健康报告任务失败: {e}")
            raise
    
    def _performance_report_task(self) -> Dict[str, Any]:
        with self._lock:
            if self._tick_times:
                recent_ticks = list(self._tick_times)[-100:]
                p95 = sorted(recent_ticks)[int(len(recent_ticks) * 0.95)]
            else:
                p95 = 0.0
            
            report = {
                "uptime_seconds": time.time() - self._start_time,
                "tick_count": self._performance.tick_count,
                "avg_tick_ms": round(self._performance.avg_tick_ms, 2),
                "max_tick_ms": round(self._performance.max_tick_ms, 2),
                "min_tick_ms": round(self._performance.min_tick_ms, 2),
                "p95_tick_ms": round(p95, 2),
                "task_queue_size": self._scheduler.get_queue_size(),
                "active_tasks": self._scheduler.get_active_task_count(),
                "tasks_executed": self._performance.tasks_executed,
                "tasks_failed": self._performance.tasks_failed
            }
        
        logger.info(f"性能报告: {json.dumps(report, indent=2)}")
        
        return report
    
    def _daily_check_in_task(self) -> None:
        from datetime import datetime
        
        now = datetime.now()
        check_in_time = self._config.daily_check_in_time
        
        try:
            check_in_hour, check_in_minute = map(int, check_in_time.split(':'))
            
            if now.hour == check_in_hour and abs(now.minute - check_in_minute) < 5:
                if self._system._conversation_manager:
                    greeting = self._system._conversation_manager.get_daily_greeting()
                    
                    response, metadata = self._system._conversation_manager.process_message(
                        f"早上好！{greeting}"
                    )
                    
                    logger.info(f"每日问候: {response}")
                    
                    if self._system._audio_engine and self._system._audio_engine._tts:
                        self._system._audio_engine.speak(response, blocking=False)
        except Exception as e:
            logger.error(f"每日问候任务失败: {e}")
    
    def get_performance_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "tick_count": self._performance.tick_count,
                "avg_tick_ms": self._performance.avg_tick_ms,
                "max_tick_ms": self._performance.max_tick_ms,
                "min_tick_ms": self._performance.min_tick_ms,
                "uptime_seconds": time.time() - self._start_time if self._start_time > 0 else 0
            }
    
    def get_uptime(self) -> float:
        with self._lock:
            if self._start_time == 0:
                return 0.0
            return time.time() - self._start_time


class SmartCareSystem(metaclass=SingletonMeta):
    def __init__(self):
        self._state = SystemState.STOPPED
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
        self._validator: InputValidator = InputValidator(config.validation)
        self._scheduler: Optional[TaskScheduler] = None
        self._main_loop: Optional[MainLoop] = None
        
        self._main_thread: Optional[threading.Thread] = None
        self._async_loop: Optional[asyncio.AbstractEventLoop] = None
        
        self._current_activity: str = "未知"
        self._current_emotion: str = "平静"
        self._last_vision_output: Optional[VisionOutput] = None
        self._last_audio_result: Optional[ASRResult] = None
        
        self._modules_status: Dict[str, bool] = {}
        self._module_init_errors: Dict[str, str] = {}
        
        self._state_lock = RLock()
        self._resource_lock = ThreadSafeResource(config.thread_safety.lock_timeout_seconds)
        
        self._data_dir = config.data_dir
        self._data_dir.mkdir(parents=True, exist_ok=True)
        
        self._start_time: float = 0.0
        
        logger.info("初始化智能陪护系统")
    
    def initialize(self) -> bool:
        with self._state_lock:
            if self._is_initialized:
                logger.info("系统已初始化，跳过")
                return True
            
            self._state = SystemState.INITIALIZING
        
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
            self._module_init_errors.clear()
            
            self._scheduler = TaskScheduler(config.task_scheduler, self._validator)
            self._main_loop = MainLoop(
                self,
                config.main_loop,
                self._scheduler,
                self._validator
            )
            
            module_order = [
                ("vision", self._init_vision_module),
                ("audio", self._init_audio_module),
                ("fusion", self._init_fusion_module),
                ("alert", self._init_alert_module),
                ("health", self._init_health_module),
                ("conversation", self._init_conversation_module),
                ("smart_home", self._init_smart_home_module),
                ("edge", self._init_edge_module),
                ("federated", self._init_federated_module),
            ]
            
            for module_name, init_func in module_order:
                try:
                    init_func()
                    self._modules_status[module_name] = True
                    logger.info(f"{module_name} 模块初始化完成")
                except Exception as e:
                    error_msg = f"{module_name} 模块初始化失败: {e}"
                    logger.warning(error_msg)
                    logger.debug(traceback.format_exc())
                    self._module_init_errors[module_name] = str(e)
            
            self._subscribe_to_events()
            
            with self._state_lock:
                self._is_initialized = True
                self._state = SystemState.RUNNING
            
            initialized_modules = sum(self._modules_status.values())
            total_modules = len(self._modules_status)
            
            if self._module_init_errors:
                logger.warning(
                    f"智能陪护系统初始化完成，{initialized_modules}/{total_modules} 模块可用，"
                    f"失败模块: {list(self._module_init_errors.keys())}"
                )
            else:
                logger.info(
                    f"智能陪护系统初始化完成，{initialized_modules}/{total_modules} 模块可用"
                )
            
            self._publish_event("system", "initialized", {
                "modules_status": self._modules_status.copy(),
                "module_errors": self._module_init_errors.copy()
            })
            
            return True
            
        except Exception as e:
            with self._state_lock:
                self._state = SystemState.ERROR
            
            error_msg = f"系统初始化失败: {e}"
            logger.critical(error_msg)
            logger.debug(traceback.format_exc())
            
            self._publish_event("system", "initialization_failed", {
                "error": error_msg,
                "traceback": traceback.format_exc()
            })
            
            raise InitializationError(
                message=error_msg,
                module="system",
                original_error=e
            )
    
    def _init_vision_module(self) -> None:
        if not config.main_loop.enable_vision_task:
            logger.info("视觉任务未启用，跳过初始化")
            return
        
        self._vision_engine = VisionEngine(config.vision)
        self._vision_engine.initialize()
        self._activity_recognizer = ActivityRecognizer()
        self._gesture_recognizer = GestureRecognizer()
    
    def _init_audio_module(self) -> None:
        if not config.main_loop.enable_audio_task:
            logger.info("音频任务未启用，跳过初始化")
            return
        
        self._audio_engine = AudioEngine(config.audio)
        self._audio_engine.initialize()
    
    def _init_fusion_module(self) -> None:
        self._fusion_engine = MultimodalFusionEngine()
    
    def _init_alert_module(self) -> None:
        self._alert_system = AlertSystem(config.monitoring)
        self._alert_system.initialize()
    
    def _init_health_module(self) -> None:
        if not config.main_loop.enable_health_task:
            logger.info("健康任务未启用，跳过初始化")
            return
        
        self._health_monitor = HealthMonitor(config.monitoring)
        self._health_monitor.initialize()
    
    def _init_conversation_module(self) -> None:
        if not config.main_loop.enable_conversation_task:
            logger.info("对话任务未启用，跳过初始化")
            return
        
        self._conversation_manager = ConversationManager(config.conversation)
        self._conversation_manager.initialize()
    
    def _init_smart_home_module(self) -> None:
        self._smart_home_hub = SmartHomeHub(config.smart_home)
        self._smart_home_hub.initialize()
    
    def _init_edge_module(self) -> None:
        self._edge_engine = EdgeInferenceEngine(config.edge)
        self._edge_engine.initialize()
    
    def _init_federated_module(self) -> None:
        if not config.main_loop.enable_federated_task:
            logger.info("联邦学习任务未启用，跳过初始化")
            return
        
        if not config.federated.enable_federated_learning:
            logger.info("联邦学习配置未启用，跳过初始化")
            return
        
        self._federated_manager = FederatedLearningManager(config.federated)
        self._federated_manager.initialize()
    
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
        data: Dict[str, Any],
        priority: TaskPriority = TaskPriority.NORMAL
    ) -> None:
        event = SystemEvent(
            event_id=f"evt_{int(time.time() * 1000)}",
            event_type=event_type,
            source=source,
            data=data,
            timestamp=time.time(),
            priority=priority
        )
        self._event_bus.publish(event)
    
    def _on_alert_event(self, event: SystemEvent) -> None:
        logger.warning(f"收到告警事件: {event.event_type}")
        
        if self._smart_home_hub and event.event_type == "alert.critical":
            try:
                self._smart_home_hub.activate_scene("emergency_mode")
                logger.info("已激活紧急场景模式")
            except Exception as e:
                logger.error(f"激活紧急场景失败: {e}")
    
    def _on_health_event(self, event: SystemEvent) -> None:
        logger.debug(f"收到健康事件: {event.event_type}")
    
    def _on_activity_event(self, event: SystemEvent) -> None:
        activity = event.data.get("activity", "未知")
        self._current_activity = activity
        
        logger.debug(f"活动变更: {activity}")
        
        if self._health_monitor:
            try:
                self._health_monitor.estimate_from_activity(
                    activity,
                    self._last_vision_output.pose if self._last_vision_output else None
                )
            except Exception as e:
                logger.error(f"健康监测更新失败: {e}")
    
    def _on_conversation_event(self, event: SystemEvent) -> None:
        logger.debug(f"收到对话事件: {event.event_type}")
        
        emotion = event.data.get("emotion")
        if emotion:
            self._current_emotion = emotion
    
    def _on_gesture_event(self, event: SystemEvent) -> None:
        gesture = event.data.get("gesture", "")
        
        if self._smart_home_hub:
            try:
                self._smart_home_hub.process_gesture(gesture)
            except Exception as e:
                logger.error(f"手势处理失败: {e}")
        
        logger.debug(f"识别到手势: {gesture}")
    
    def start(self) -> bool:
        with self._state_lock:
            if not self._is_initialized:
                logger.error("系统未初始化，无法启动")
                return False
            
            if self._is_running:
                logger.info("系统已在运行中")
                return True
        
        try:
            self._scheduler.start()
            self._main_loop.start()
            
            def run_loop():
                try:
                    self._main_loop.run()
                except Exception as e:
                    logger.critical(f"主循环异常退出: {e}")
                    logger.debug(traceback.format_exc())
            
            self._main_thread = threading.Thread(
                target=run_loop,
                daemon=True,
                name="main_loop_thread"
            )
            self._main_thread.start()
            
            with self._state_lock:
                self._is_running = True
                self._start_time = time.time()
                self._state = SystemState.RUNNING
            
            logger.info("智能陪护系统已启动")
            self._publish_event("system", "start", {"status": "running"})
            
            return True
            
        except Exception as e:
            with self._state_lock:
                self._state = SystemState.ERROR
            
            error_msg = f"系统启动失败: {e}"
            logger.error(error_msg)
            logger.debug(traceback.format_exc())
            
            self._publish_event("system", "start_failed", {
                "error": error_msg
            })
            
            return False
    
    def process_frame(self, frame: Any) -> Dict[str, Any]:
        with self._validator.validate_context("process_frame"):
            if frame is None:
                raise ValidationError("帧数据不能为 None", "frame", frame)
            
            if hasattr(frame, "shape"):
                if len(frame.shape) < 2:
                    raise ValidationError("帧数据格式无效", "frame_shape", frame.shape)
                
                max_dim = config.validation.max_image_dimension
                if frame.shape[0] > max_dim or frame.shape[1] > max_dim:
                    raise ValidationError(
                        f"帧尺寸超过最大限制 {max_dim}",
                        "frame_dimension",
                        frame.shape
                    )
        
        if not self._vision_engine:
            return {"error": "视觉模块不可用", "success": False}
        
        try:
            vision_output = self._vision_engine.process_frame(frame)
            self._last_vision_output = vision_output
            
            result = {
                "frame_id": vision_output.frame_id,
                "timestamp": vision_output.timestamp,
                "pose_detected": vision_output.pose is not None,
                "face_detected": vision_output.face is not None,
                "objects_detected": len(vision_output.objects) if vision_output.objects else 0,
                "success": True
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
                    }, priority=TaskPriority.HIGH if activity_result.is_abnormal else TaskPriority.NORMAL)
                    
                    if activity_result.is_abnormal and self._alert_system:
                        try:
                            self._alert_system.process_activity(
                                activity_result.activity,
                                activity_result.confidence,
                                activity_result.duration,
                                vision_output.pose
                            )
                        except Exception as e:
                            logger.error(f"告警处理失败: {e}")
                    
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
            
        except ValidationError:
            raise
        except Exception as e:
            logger.error(f"处理帧失败: {e}")
            logger.debug(traceback.format_exc())
            return {"error": str(e), "success": False}
    
    def process_audio(self, audio_data: Any) -> Dict[str, Any]:
        with self._validator.validate_context("process_audio"):
            if audio_data is None:
                raise ValidationError("音频数据不能为 None", "audio_data", audio_data)
        
        if not self._audio_engine:
            return {"error": "音频模块不可用", "success": False}
        
        try:
            asr_result = self._audio_engine.transcribe(audio_data)
            self._last_audio_result = asr_result
            
            result = {
                "text": asr_result.text,
                "confidence": asr_result.confidence,
                "language": asr_result.language,
                "is_final": asr_result.is_final,
                "success": True
            }
            
            if asr_result.text and self._audio_engine._wake_word:
                with self._validator.validate_context("wake_word_check"):
                    self._validator.validate_string(
                        asr_result.text,
                        "asr_text",
                        max_length=config.validation.max_message_length
                    )
                
                wake_result = self._audio_engine.check_wake_word(asr_result.text)
                
                if wake_result.detected:
                    self._publish_event("wake_word.detected", "audio", {
                        "wake_word": wake_result.wake_word,
                        "confidence": wake_result.confidence
                    }, priority=TaskPriority.HIGH)
                    
                    result["wake_word_detected"] = True
                    result["wake_word"] = wake_result.wake_word
                    
                    if self._conversation_manager:
                        self._audio_engine.set_conversation_mode(True)
            
            if asr_result.text and self._audio_engine.is_in_conversation():
                if self._conversation_manager:
                    with self._validator.validate_context("conversation_process"):
                        self._validator.validate_string(
                            asr_result.text,
                            "conversation_text",
                            max_length=config.validation.max_message_length
                        )
                    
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
                        try:
                            self._audio_engine.speak(response, blocking=False)
                        except Exception as e:
                            logger.error(f"语音合成失败: {e}")
            
            if self._smart_home_hub and asr_result.text:
                try:
                    smart_home_result = self._smart_home_hub.process_voice_command(asr_result.text)
                    if smart_home_result.get("success"):
                        result["smart_home_action"] = smart_home_result
                except Exception as e:
                    logger.error(f"智能家居语音命令处理失败: {e}")
            
            return result
            
        except ValidationError:
            raise
        except Exception as e:
            logger.error(f"处理音频失败: {e}")
            logger.debug(traceback.format_exc())
            return {"error": str(e), "success": False}
    
    def send_message(self, message: str) -> Dict[str, Any]:
        with self._validator.validate_context("send_message"):
            self._validator.validate_string(
                message,
                "message",
                min_length=1,
                max_length=config.validation.max_message_length
            )
        
        if not self._conversation_manager:
            return {"error": "对话模块不可用", "success": False}
        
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
            logger.debug(traceback.format_exc())
            return {"error": str(e), "success": False}
    
    def get_status(self) -> SystemStatus:
        active_alerts = 0
        if self._alert_system:
            try:
                active_alerts = len(self._alert_system.get_active_alerts())
            except Exception as e:
                logger.error(f"获取活跃告警失败: {e}")
        
        conversation_active = False
        if self._audio_engine:
            try:
                conversation_active = self._audio_engine.is_in_conversation()
            except Exception as e:
                logger.error(f"获取对话状态失败: {e}")
        
        device_count = 0
        if self._smart_home_hub:
            try:
                device_count = len(self._smart_home_hub.get_device_states())
            except Exception as e:
                logger.error(f"获取设备数量失败: {e}")
        
        task_queue_size = 0
        active_tasks = 0
        if self._scheduler:
            try:
                task_queue_size = self._scheduler.get_queue_size()
                active_tasks = self._scheduler.get_active_task_count()
            except Exception as e:
                logger.error(f"获取任务调度器状态失败: {e}")
        
        uptime = 0.0
        if self._main_loop:
            try:
                uptime = self._main_loop.get_uptime()
            except Exception as e:
                logger.error(f"获取运行时间失败: {e}")
        
        with self._state_lock:
            return SystemStatus(
                is_running=self._is_running,
                state=self._state,
                timestamp=time.time(),
                modules=self._modules_status.copy(),
                active_alerts=active_alerts,
                conversation_active=conversation_active,
                current_activity=self._current_activity,
                current_emotion=self._current_emotion,
                device_count=device_count,
                task_queue_size=task_queue_size,
                active_tasks=active_tasks,
                error_count=len(self._module_init_errors),
                uptime_seconds=uptime
            )
    
    def get_health_summary(self) -> Dict[str, Any]:
        if not self._health_monitor:
            return {"error": "健康监测模块不可用", "success": False}
        
        try:
            summary = self._health_monitor.get_daily_summary()
            return {**summary, "success": True}
        except Exception as e:
            logger.error(f"获取健康摘要失败: {e}")
            return {"error": str(e), "success": False}
    
    def get_devices_status(self) -> List[Dict[str, Any]]:
        if not self._smart_home_hub:
            return []
        
        try:
            return self._smart_home_hub.get_device_states()
        except Exception as e:
            logger.error(f"获取设备状态失败: {e}")
            return []
    
    def get_scenes(self) -> List[Dict[str, Any]]:
        if not self._smart_home_hub:
            return []
        
        try:
            return self._smart_home_hub.get_scenes()
        except Exception as e:
            logger.error(f"获取场景列表失败: {e}")
            return []
    
    def activate_scene(self, scene_id: str) -> bool:
        with self._validator.validate_context("activate_scene"):
            self._validator.validate_string(scene_id, "scene_id", min_length=1)
        
        if not self._smart_home_hub:
            logger.warning("智能家居模块不可用")
            return False
        
        try:
            result = self._smart_home_hub.activate_scene(scene_id)
            
            if result:
                self._publish_event("smart_home.scene_activated", "smart_home", {
                    "scene_id": scene_id
                })
            
            return result
        except Exception as e:
            logger.error(f"激活场景失败: {e}")
            return False
    
    def control_device(
        self,
        device_id: str,
        action: str,
        parameters: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        with self._validator.validate_context("control_device"):
            self._validator.validate_string(device_id, "device_id", min_length=1)
            self._validator.validate_string(action, "action", min_length=1)
            if parameters is not None:
                self._validator.validate_dict(parameters, "parameters")
        
        if not self._smart_home_hub:
            return {"error": "智能家居模块不可用", "success": False}
        
        try:
            command = self._smart_home_hub.control_device(device_id, action, parameters)
            
            self._publish_event("smart_home.device_control", "smart_home", {
                "device_id": device_id,
                "action": action,
                "status": command.status
            })
            
            return {
                "command_id": command.command_id,
                "device_id": command.device_id,
                "action": command.action,
                "status": command.status,
                "success": command.status == "success"
            }
        except Exception as e:
            logger.error(f"控制设备失败: {e}")
            return {"error": str(e), "success": False}
    
    def acknowledge_alert(self, alert_id: str) -> bool:
        with self._validator.validate_context("acknowledge_alert"):
            self._validator.validate_string(alert_id, "alert_id", min_length=1)
        
        if not self._alert_system:
            return False
        
        try:
            result = self._alert_system.acknowledge_alert(alert_id)
            
            if result:
                self._publish_event("alert.acknowledged", "alert_system", {
                    "alert_id": alert_id
                })
            
            return result
        except Exception as e:
            logger.error(f"确认告警失败: {e}")
            return False
    
    def get_active_alerts(self) -> List[Dict[str, Any]]:
        if not self._alert_system:
            return []
        
        try:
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
        except Exception as e:
            logger.error(f"获取活跃告警失败: {e}")
            return []
    
    def get_conversation_history(self) -> List[Dict[str, Any]]:
        if not self._conversation_manager:
            return []
        
        try:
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
        except Exception as e:
            logger.error(f"获取对话历史失败: {e}")
            return []
    
    def start_federated_training(self) -> bool:
        if not self._federated_manager:
            logger.warning("联邦学习模块不可用")
            return False
        
        try:
            result = self._federated_manager.start_local_training()
            
            if result:
                self._publish_event("federated.training_started", "federated", {})
            
            return result
        except Exception as e:
            logger.error(f"启动联邦学习训练失败: {e}")
            return False
    
    def stop_federated_training(self) -> None:
        if self._federated_manager:
            try:
                self._federated_manager.stop_training()
                self._publish_event("federated.training_stopped", "federated", {})
            except Exception as e:
                logger.error(f"停止联邦学习训练失败: {e}")
    
    def get_federated_status(self) -> Dict[str, Any]:
        if not self._federated_manager:
            return {"enabled": False, "success": False}
        
        try:
            status = self._federated_manager.get_training_status()
            return {
                "enabled": True,
                **status,
                "success": True
            }
        except Exception as e:
            logger.error(f"获取联邦学习状态失败: {e}")
            return {"enabled": False, "error": str(e), "success": False}
    
    def subscribe_to_events(
        self,
        event_type: str,
        callback: Callable,
        priority: TaskPriority = TaskPriority.NORMAL
    ) -> None:
        with self._validator.validate_context("subscribe_to_events"):
            self._validator.validate_string(event_type, "event_type", min_length=1)
            if not callable(callback):
                raise ValidationError("callback 必须是可调用对象", "callback", callback)
        
        self._event_bus.subscribe(event_type, callback, priority)
    
    def stop(self) -> None:
        with self._state_lock:
            if not self._is_running and not self._is_initialized:
                return
            
            if self._state == SystemState.STOPPED:
                return
            
            self._state = SystemState.STOPPING
        
        logger.info("正在停止智能陪护系统...")
        
        stop_errors = []
        
        try:
            if self._main_loop:
                self._main_loop.stop()
        except Exception as e:
            stop_errors.append(f"主循环: {e}")
            logger.error(f"停止主循环失败: {e}")
        
        try:
            if self._main_thread and self._main_thread.is_alive():
                self._main_thread.join(timeout=5.0)
        except Exception as e:
            stop_errors.append(f"主线程: {e}")
            logger.error(f"等待主线程退出失败: {e}")
        
        try:
            if self._scheduler:
                self._scheduler.stop(wait=True)
        except Exception as e:
            stop_errors.append(f"任务调度器: {e}")
            logger.error(f"停止任务调度器失败: {e}")
        
        module_stop_order = [
            ("联邦学习", lambda: self._federated_manager.stop() if self._federated_manager else None),
            ("智能家居", lambda: self._smart_home_hub.stop() if self._smart_home_hub else None),
            ("对话管理", lambda: self._conversation_manager.stop() if self._conversation_manager else None),
            ("健康监测", lambda: self._health_monitor.stop() if self._health_monitor else None),
            ("告警系统", lambda: self._alert_system.stop() if self._alert_system else None),
            ("音频引擎", lambda: self._audio_engine.release() if self._audio_engine else None),
            ("视觉引擎", lambda: self._vision_engine.release() if self._vision_engine else None),
            ("边缘计算", lambda: self._edge_engine.release() if self._edge_engine else None),
        ]
        
        for module_name, stop_func in module_stop_order:
            try:
                stop_func()
                logger.debug(f"{module_name} 已停止")
            except Exception as e:
                error_msg = f"{module_name}: {e}"
                stop_errors.append(error_msg)
                logger.error(f"停止 {module_name} 失败: {e}")
                logger.debug(traceback.format_exc())
        
        with self._state_lock:
            self._is_running = False
            self._is_initialized = False
            self._state = SystemState.STOPPED
        
        self._publish_event("system", "stop", {
            "status": "stopped",
            "stop_errors": stop_errors
        })
        
        if stop_errors:
            logger.warning(
                f"智能陪护系统已停止，但以下模块停止时出现错误: {stop_errors}"
            )
        else:
            logger.info("智能陪护系统已正常停止")


def create_system() -> SmartCareSystem:
    return SmartCareSystem()


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="智能陪护系统")
    parser.add_argument(
        "--config",
        type=str,
        help="配置文件路径 (YAML格式)"
    )
    parser.add_argument(
        "--api",
        action="store_true",
        help="启动API服务器"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=config.api_port,
        help=f"API端口 (默认: {config.api_port})"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="调试模式 (启用DEBUG级别日志)"
    )
    parser.add_argument(
        "--no-vision",
        action="store_true",
        help="禁用视觉任务"
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="禁用音频任务"
    )
    parser.add_argument(
        "--tick-interval",
        type=float,
        default=config.main_loop.tick_interval,
        help=f"主循环tick间隔 (秒, 默认: {config.main_loop.tick_interval})"
    )
    
    args = parser.parse_args()
    
    setup_logger(
        log_level="DEBUG" if args.debug else config.log_level
    )
    
    if args.config:
        config_path = Path(args.config)
        if config_path.exists():
            logger.info(f"加载配置文件: {config_path}")
            from src.config import load_config
            global config
            config = load_config(str(config_path))
        else:
            logger.error(f"配置文件不存在: {config_path}")
            return 1
    
    if args.no_vision:
        config.main_loop.enable_vision_task = False
        logger.info("视觉任务已禁用")
    
    if args.no_audio:
        config.main_loop.enable_audio_task = False
        logger.info("音频任务已禁用")
    
    if args.tick_interval != config.main_loop.tick_interval:
        config.main_loop.tick_interval = args.tick_interval
        logger.info(f"主循环tick间隔已设置为: {args.tick_interval}秒")
    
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
    except InitializationError as e:
        logger.critical(f"初始化错误: {e.message}")
        if e.original_error:
            logger.debug(f"原始错误: {e.original_error}")
        system.stop()
        return 1
    except Exception as e:
        logger.critical(f"主程序错误: {e}")
        logger.debug(traceback.format_exc())
        system.stop()
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
