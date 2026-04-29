import functools
import json
import logging
import sys
import time
import traceback
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Union

from ml_service.config import settings


class MaskingFormatter(logging.Formatter):
    """
    Log formatter with data masking support
    """
    
    def __init__(
        self,
        fmt: str = None,
        datefmt: str = None,
        style: str = '%',
        json_format: bool = False,
        include_timestamp: bool = True,
        include_level: bool = True,
        include_module: bool = True,
        include_function: bool = False,
        include_line: bool = False
    ):
        super().__init__(fmt, datefmt, style)
        
        self.json_format = json_format
        self.include_timestamp = include_timestamp
        self.include_level = include_level
        self.include_module = include_module
        self.include_function = include_function
        self.include_line = include_line
        
        self._masking_enabled = getattr(
            settings, 'PRIVACY_LOG_MASKING_ENABLED', True
        )
    
    def _mask_message(self, msg: str) -> str:
        """
        Mask sensitive information in log message
        
        Args:
            msg: Original message
            
        Returns:
            Masked message
        """
        if not self._masking_enabled:
            return msg
        
        try:
            from ml_service.security.masking import mask_string
            return mask_string(msg)
        except (ImportError, Exception):
            return msg
    
    def _mask_args(self, args: tuple) -> tuple:
        """
        Mask sensitive information in log arguments
        
        Args:
            args: Original arguments
            
        Returns:
            Masked arguments
        """
        if not self._masking_enabled:
            return args
        
        try:
            from ml_service.security.masking import mask_string, mask_dict
            
            masked_args = []
            
            for arg in args:
                if isinstance(arg, str):
                    masked_args.append(mask_string(arg))
                elif isinstance(arg, dict):
                    masked_args.append(mask_dict(arg))
                elif isinstance(arg, (list, tuple)):
                    masked_args.append(
                        tuple(
                            mask_string(str(item)) if isinstance(item, str) else item
                            for item in arg
                        )
                    )
                else:
                    masked_args.append(arg)
            
            return tuple(masked_args)
            
        except (ImportError, Exception):
            return args
    
    def format(self, record: logging.LogRecord) -> str:
        """
        Format log record with masking
        
        Args:
            record: Log record
            
        Returns:
            Formatted log string
        """
        if hasattr(record, 'exc_info') and record.exc_info:
            record.exc_text = self.formatException(record.exc_info)
        
        if self._masking_enabled and isinstance(record.msg, str):
            record.msg = self._mask_message(record.msg)
        
        if self._masking_enabled and record.args:
            record.args = self._mask_args(record.args)
        
        if self.json_format:
            return self._format_json(record)
        
        return super().format(record)
    
    def _format_json(self, record: logging.LogRecord) -> str:
        """
        Format log record as JSON
        
        Args:
            record: Log record
            
        Returns:
            JSON formatted string
        """
        log_data: Dict[str, Any] = {}
        
        if self.include_timestamp:
            log_data['timestamp'] = datetime.fromtimestamp(
                record.created
            ).isoformat()
        
        if self.include_level:
            log_data['level'] = record.levelname
        
        if self.include_module:
            log_data['module'] = record.module
        
        if self.include_function:
            log_data['function'] = record.funcName
        
        if self.include_line:
            log_data['line'] = record.lineno
        
        log_data['message'] = record.getMessage()
        
        if record.exc_info:
            log_data['exception'] = {
                'type': record.exc_info[0].__name__ if record.exc_info[0] else None,
                'message': str(record.exc_info[1]) if record.exc_info[1] else None,
                'traceback': self.formatException(record.exc_info)
            }
        
        if hasattr(record, 'extra'):
            log_data['extra'] = record.extra
        
        try:
            return json.dumps(log_data, ensure_ascii=False)
        except (TypeError, ValueError):
            return str(log_data)
    
    def formatException(self, exc_info) -> str:
        """
        Format exception with masking
        
        Args:
            exc_info: Exception info tuple
            
        Returns:
            Formatted exception string
        """
        tb_str = super().formatException(exc_info)
        
        if self._masking_enabled:
            try:
                from ml_service.security.masking import mask_string
                tb_str = mask_string(tb_str)
            except (ImportError, Exception):
                pass
        
        return tb_str


class StructuredLogger:
    """
    Structured logger wrapper with masking support
    """
    
    def __init__(self, logger: logging.Logger):
        self._logger = logger
        self._masking_enabled = getattr(
            settings, 'PRIVACY_LOG_MASKING_ENABLED', True
        )
    
    def _mask_kwargs(self, **kwargs) -> Dict[str, Any]:
        """
        Mask keyword arguments
        
        Args:
            **kwargs: Keyword arguments
            
        Returns:
            Masked keyword arguments
        """
        if not self._masking_enabled:
            return kwargs
        
        try:
            from ml_service.security.masking import mask_string, mask_dict
            
            masked = {}
            
            for key, value in kwargs.items():
                if key in ['exc_info', 'stack_info']:
                    masked[key] = value
                elif isinstance(value, str):
                    masked[key] = mask_string(value, key)
                elif isinstance(value, dict):
                    masked[key] = mask_dict(value)
                else:
                    masked[key] = value
            
            return masked
            
        except (ImportError, Exception):
            return kwargs
    
    def _log(
        self,
        level: int,
        msg: str,
        *args,
        exc_info: bool = False,
        stack_info: bool = False,
        **kwargs
    ) -> None:
        """
        Internal log method
        
        Args:
            level: Log level
            msg: Log message
            *args: Positional arguments
            exc_info: Include exception info
            stack_info: Include stack info
            **kwargs: Additional keyword arguments
        """
        if self._masking_enabled:
            try:
                from ml_service.security.masking import mask_string
                msg = mask_string(msg)
            except (ImportError, Exception):
                pass
        
        extra = {
            'extra': self._mask_kwargs(**{k: v for k, v in kwargs.items() if k not in ['exc_info', 'stack_info']})
        } if kwargs else {}
        
        self._logger.log(
            level,
            msg,
            *args,
            exc_info=exc_info,
            stack_info=stack_info,
            **extra
        )
    
    def debug(self, msg: str, *args, **kwargs) -> None:
        self._log(logging.DEBUG, msg, *args, **kwargs)
    
    def info(self, msg: str, *args, **kwargs) -> None:
        self._log(logging.INFO, msg, *args, **kwargs)
    
    def warning(self, msg: str, *args, **kwargs) -> None:
        self._log(logging.WARNING, msg, *args, **kwargs)
    
    def warn(self, msg: str, *args, **kwargs) -> None:
        self.warning(msg, *args, **kwargs)
    
    def error(self, msg: str, *args, **kwargs) -> None:
        self._log(logging.ERROR, msg, *args, **kwargs)
    
    def critical(self, msg: str, *args, **kwargs) -> None:
        self._log(logging.CRITICAL, msg, *args, **kwargs)
    
    def exception(self, msg: str, *args, exc_info: bool = True, **kwargs) -> None:
        self._log(logging.ERROR, msg, *args, exc_info=exc_info, **kwargs)
    
    @property
    def logger(self) -> logging.Logger:
        return self._logger


def setup_logger(
    name: str = "kg-recsys-ml",
    level: Optional[int] = None
) -> StructuredLogger:
    """
    Set up and configure logger with masking support
    
    Args:
        name: Logger name
        level: Log level (optional)
        
    Returns:
        StructuredLogger instance
    """
    base_logger = logging.getLogger(name)
    
    if level is None:
        level = logging.DEBUG if settings.DEBUG else logging.INFO
        
        log_level_str = getattr(settings, 'LOG_LEVEL', 'INFO').upper()
        level = getattr(logging, log_level_str, logging.INFO)
    
    base_logger.setLevel(level)
    
    if base_logger.handlers:
        base_logger.handlers.clear()
    
    json_format = getattr(settings, 'LOG_FORMAT', 'json') == 'json'
    include_timestamp = getattr(settings, 'LOG_INCLUDE_TIMESTAMP', True)
    include_level = getattr(settings, 'LOG_INCLUDE_LEVEL', True)
    include_module = getattr(settings, 'LOG_INCLUDE_MODULE', True)
    include_function = getattr(settings, 'LOG_INCLUDE_FUNCTION', False)
    include_line = getattr(settings, 'LOG_INCLUDE_LINE', False)
    
    datefmt = "%Y-%m-%d %H:%M:%S"
    
    if json_format:
        fmt = None
    else:
        fmt_parts = []
        if include_timestamp:
            fmt_parts.append("%(asctime)s")
        if include_level:
            fmt_parts.append("%(levelname)s")
        if include_module:
            fmt_parts.append("%(module)s")
        fmt_parts.append("- %(message)s")
        fmt = " ".join(fmt_parts)
    
    formatter = MaskingFormatter(
        fmt=fmt,
        datefmt=datefmt,
        json_format=json_format,
        include_timestamp=include_timestamp,
        include_level=include_level,
        include_module=include_module,
        include_function=include_function,
        include_line=include_line
    )
    
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    base_logger.addHandler(console_handler)
    
    if getattr(settings, 'LOG_FILE_ENABLED', False):
        try:
            from logging.handlers import RotatingFileHandler
            import os
            
            log_file_path = getattr(settings, 'LOG_FILE_PATH', './logs/ml_service.log')
            log_dir = os.path.dirname(log_file_path)
            
            if log_dir and not os.path.exists(log_dir):
                os.makedirs(log_dir, exist_ok=True)
            
            max_bytes = getattr(settings, 'LOG_FILE_MAX_SIZE_MB', 100) * 1024 * 1024
            backup_count = getattr(settings, 'LOG_FILE_BACKUP_COUNT', 10)
            
            file_handler = RotatingFileHandler(
                log_file_path,
                maxBytes=max_bytes,
                backupCount=backup_count,
                encoding='utf-8'
            )
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            base_logger.addHandler(file_handler)
            
        except Exception as e:
            base_logger.warning(f"Failed to set up file logging: {e}")
    
    return StructuredLogger(base_logger)


def log_request_id(
    func: Callable[..., Any]
) -> Callable[..., Any]:
    """
    Decorator to include request ID in logs
    
    Args:
        func: Function to decorate
        
    Returns:
        Decorated function
    """
    @functools.wraps(func)
    async def async_wrapper(*args, **kwargs):
        request_id = kwargs.get('request_id') or 'unknown'
        
        old_factory = logging.getLogRecordFactory()
        
        def record_factory(*args, **kwargs_):
            record = old_factory(*args, **kwargs_)
            record.request_id = request_id
            return record
        
        logging.setLogRecordFactory(record_factory)
        
        try:
            return await func(*args, **kwargs)
        finally:
            logging.setLogRecordFactory(old_factory)
    
    @functools.wraps(func)
    def sync_wrapper(*args, **kwargs):
        request_id = kwargs.get('request_id') or 'unknown'
        
        old_factory = logging.getLogRecordFactory()
        
        def record_factory(*args, **kwargs_):
            record = old_factory(*args, **kwargs_)
            record.request_id = request_id
            return record
        
        logging.setLogRecordFactory(record_factory)
        
        try:
            return func(*args, **kwargs)
        finally:
            logging.setLogRecordFactory(old_factory)
    
    import inspect
    if inspect.iscoroutinefunction(func):
        return async_wrapper
    else:
        return sync_wrapper


class Timer:
    """
    Context manager for timing operations
    """
    
    def __init__(self, name: str, logger_: StructuredLogger = None):
        self.name = name
        self.logger = logger_ or logger
        self.start_time: float = 0.0
    
    def __enter__(self) -> 'Timer':
        self.start_time = time.perf_counter()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        duration_ms = (time.perf_counter() - self.start_time) * 1000
        
        if exc_type is None:
            self.logger.debug(
                f"Operation '{self.name}' completed",
                duration_ms=f"{duration_ms:.2f}"
            )
        else:
            self.logger.warning(
                f"Operation '{self.name}' failed with exception",
                duration_ms=f"{duration_ms:.2f}",
                exc_info=(exc_type, exc_val, exc_tb)
            )


logger = setup_logger()
