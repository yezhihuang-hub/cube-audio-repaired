import json
import logging
import os
import sys
from typing import Callable, Any, Union

from loguru import logger
from audio.conf.app_config import app_config

# 初始化路径
os.makedirs(app_config.LOG_DIR, exist_ok=True)
APP_LOG_FILE = os.path.join(app_config.LOG_DIR, f"cube-audio-app.log")
WORKER_LOG_FILE = os.path.join(app_config.LOG_DIR, f"cube-audio-worker.log")

# --- 常量定义 ---
NORMAL_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
    "<level>{message}</level>"
)


# --- 格式化工具 ---

def escape(text: str) -> str:
    return text.replace("<", "< ").replace(">", " >")


def json_formatter(record: Any) -> str:
    log = {
        "host_no": os.getenv("HOST_NO", "unknown"),
        "app_name": "cube-audio",
        "@timestamp": record["time"].isoformat(),
        "level": record["level"].name,
        "module": escape(record["module"]),
        "function": escape(record["function"]),
        "line": record["line"],
        "message": escape(record["message"]),
    }
    json_string = json.dumps(log, ensure_ascii=False)
    # 转义花括号以兼容 Loguru 的 format 系统
    return json_string.replace("{", "{{").replace("}", "}}") + "\n"


def get_format() -> Union[str, Callable[[Any], str]]:
    """根据配置动态选择格式"""
    if app_config.LOG_FORMAT.lower() == "json":
        return json_formatter
    return NORMAL_FORMAT


# --- 核心辅助函数：减少重复代码 ---

def _add_sink(destination: Any, filter_type: str, colorize: bool = False):
    """
    统一添加日志出口的辅助函数
    :param destination: 输出目标 (sys.stdout 或 文件路径)
    :param filter_type: 'app' (非 worker 日志) 或 'worker' (仅 worker 日志)
    :param colorize: 是否开启颜色 (仅在 Normal 模式且输出到控制台时建议开启)
    """
    is_json = app_config.LOG_FORMAT.lower() == "json"

    # 逻辑过滤：根据 source 标签分流
    if filter_type == "worker":
        def filter_func(r):
            return r["extra"].get("source") == "worker"
    else:
        def filter_func(r):
            return r["extra"].get("source") != "worker"

    kwargs = {
        "level": app_config.LOG_LEVEL,
        "format": get_format(),
        "enqueue": True,
        "colorize": colorize if not is_json else False,
        "filter": filter_func,
    }
    if isinstance(destination, str):
        kwargs["rotation"] = "10 MB"
        kwargs["retention"] = "10 days"
        kwargs["encoding"] = "utf-8"

    logger.add(destination, **kwargs)


# --- 标准库拦截器 ---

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

        logger.opt(depth=depth, exception=record.exc_info, colors=False).log(level, record.getMessage())


# --- 设置函数 ---

def setup_global_logger():
    """拦截所有标准 logging 日志"""
    intercept_handler = InterceptHandler()
    # 设置拦截器的最低级别为0，确保所有日志都能被拦截
    intercept_handler.setLevel(0)

    # 将所有 logging 输出交给 InterceptHandler
    # 强制将根日志级别设为 INFO，屏蔽第三方库的 DEBUG 日志
    logging.basicConfig(handlers=[intercept_handler], level=logging.INFO, force=True)

    # 将本项目(audio)的日志级别设为 DEBUG (或配置级别)
    # 这样只有本项目的 DEBUG 日志会被处理，其他库的 DEBUG 日志在根级别被过滤
    logging.getLogger("audio").setLevel(app_config.LOG_LEVEL)
    
    silence_loggers = [
        "multipart", 
        "python-multipart",
        "multipart.multipart", 
        "uvicorn", 
        "uvicorn.error", 
        "uvicorn.access",
        "httpcore",
        "httpx",
        "h11",
        "starlette",
        "watchfiles.main",
        "watchfiles"
    ]
    for name in silence_loggers:
        logger_obj = logging.getLogger(name)
        logger_obj.setLevel(logging.INFO)  # 强制设为 WARNING，屏蔽其 INFO/DEBUG 日志
        logger_obj.propagate = False  
        logger_obj.handlers = [intercept_handler] # 强制使用拦截器
     
    # 如果你想禁用 sqlalchemy 重复输出，也可关闭 propagate
    for name in logging.root.manager.loggerDict.keys():
        if name not in silence_loggers:
            logging.getLogger(name).propagate = True
            logging.getLogger(name).colorize = False
            logging.getLogger(name).handlers = []


def setup_logger():
    """主入口：初始化所有日志配置"""
    logger.remove()  # 清除默认配置

    # 1. 设置全局拦截
    setup_global_logger()

    # 2. 配置 APP 日志 (控制台 + 文件)
    # 控制台在 Normal 模式下开启颜色
    _add_sink(sys.stdout, filter_type="app", colorize=True)
    _add_sink(APP_LOG_FILE, filter_type="app", colorize=False)

    # 3. 配置 WORKER 日志 (控制台 + 文件)
    _add_sink(sys.stdout, filter_type="worker", colorize=True)
    _add_sink(WORKER_LOG_FILE, filter_type="worker", colorize=False)

    logger.info(f"日志系统初始化完成，当前模式: {app_config.LOG_FORMAT}")
