import time
import asyncio
import functools
from typing import Callable, Any, Optional, TypeVar, Union
from loguru import logger

T = TypeVar('T')


def timer(func: Callable[..., T]) -> Callable[..., T]:
    @functools.wraps(func)
    def wrapper(*args, **kwargs) -> T:
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        end_time = time.perf_counter()
        elapsed_ms = (end_time - start_time) * 1000
        logger.debug(f"{func.__name__} 执行耗时: {elapsed_ms:.2f}ms")
        return result
    return wrapper


def async_timer(func: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(func)
    async def wrapper(*args, **kwargs) -> Any:
        start_time = time.perf_counter()
        result = await func(*args, **kwargs)
        end_time = time.perf_counter()
        elapsed_ms = (end_time - start_time) * 1000
        logger.debug(f"{func.__name__} 执行耗时: {elapsed_ms:.2f}ms")
        return result
    return wrapper


def retry(
    max_attempts: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: tuple = (Exception,)
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> T:
            _delay = delay
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    if attempt == max_attempts:
                        logger.error(f"{func.__name__} 在 {max_attempts} 次尝试后失败: {e}")
                        raise
                    logger.warning(f"{func.__name__} 第 {attempt} 次尝试失败: {e}, {_delay}秒后重试...")
                    time.sleep(_delay)
                    _delay *= backoff
            raise RuntimeError("Should never reach here")
        return wrapper
    return decorator


def async_retry(
    max_attempts: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: tuple = (Exception,)
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(func)
        async def wrapper(*args, **kwargs) -> Any:
            _delay = delay
            for attempt in range(1, max_attempts + 1):
                try:
                    return await func(*args, **kwargs)
                except exceptions as e:
                    if attempt == max_attempts:
                        logger.error(f"{func.__name__} 在 {max_attempts} 次尝试后失败: {e}")
                        raise
                    logger.warning(f"{func.__name__} 第 {attempt} 次尝试失败: {e}, {_delay}秒后重试...")
                    await asyncio.sleep(_delay)
                    _delay *= backoff
            raise RuntimeError("Should never reach here")
        return wrapper
    return decorator


class SingletonMeta(type):
    _instances: dict = {}
    
    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            cls._instances[cls] = super().__call__(*args, **kwargs)
        return cls._instances[cls]


class PerformanceMonitor:
    def __init__(self, name: str = "monitor"):
        self.name = name
        self.metrics: list = []
    
    def __enter__(self):
        self.start_time = time.perf_counter()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed_ms = (time.perf_counter() - self.start_time) * 1000
        self.metrics.append(elapsed_ms)
        logger.debug(f"[{self.name}] 块执行耗时: {elapsed_ms:.2f}ms")
        
        if len(self.metrics) >= 100:
            avg = sum(self.metrics) / len(self.metrics)
            logger.info(f"[{self.name}] 最近100次平均耗时: {avg:.2f}ms")
            self.metrics = []
    
    def record(self, elapsed_ms: float):
        self.metrics.append(elapsed_ms)
