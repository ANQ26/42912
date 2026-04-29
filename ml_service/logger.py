import logging
import sys
from typing import Optional
from ml_service.config import settings


def setup_logger(
    name: str = "kg-recsys-ml",
    level: Optional[int] = None
) -> logging.Logger:
    logger = logging.getLogger(name)
    
    if level is None:
        level = logging.DEBUG if settings.DEBUG else logging.INFO
    
    logger.setLevel(level)
    
    if logger.handlers:
        logger.handlers.clear()
    
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    console_handler.setFormatter(formatter)
    
    logger.addHandler(console_handler)
    
    return logger


logger = setup_logger()
