import sys
import logging
from pathlib import Path
from loguru import logger
from typing import Optional


class InterceptHandler(logging.Handler):
    def emit(self, record):
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        frame, depth = logging.currentframe(), 2
        while frame and frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(
            level, record.getMessage()
        )


def setup_logger(
    log_level: str = "INFO",
    log_format: Optional[str] = None,
    log_file: Optional[str] = None,
    rotation: str = "10 MB",
    retention: str = "7 days"
) -> None:
    from src.config import config
    
    log_level = log_level.upper()
    log_format = log_format or config.log_format
    
    logger.remove()
    
    logger.add(
        sys.stdout,
        format=log_format,
        level=log_level,
        colorize=True
    )
    
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.add(
            log_path,
            format=log_format,
            level=log_level,
            rotation=rotation,
            retention=retention,
            compression="zip",
            encoding="utf-8"
        )
    
    logging.basicConfig(handlers=[InterceptHandler()], level=0)
    
    for name in ["uvicorn", "fastapi", "transformers", "torch"]:
        module_logger = logging.getLogger(name)
        module_logger.handlers = [InterceptHandler()]
        module_logger.propagate = False

    logger.info(f"日志系统初始化完成，日志级别: {log_level}")


def get_logger(name: Optional[str] = None):
    return logger.bind(name=name) if name else logger
