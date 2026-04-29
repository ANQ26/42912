import os
from typing import Any, Dict, Optional
from pydantic import BaseSettings


class Settings(BaseSettings):
    APP_NAME: str = "kg-recsys-ml"
    APP_VERSION: str = "0.1.0"
    DEBUG: bool = True
    
    HOST: str = "0.0.0.0"
    PORT: int = 5000
    
    DATABASE_URL: str = "sqlite:///./data/recsys.db"
    
    REDIS_URL: str = "redis://localhost:6379/0"
    
    NEO4J_URI: str = "bolt://localhost:7687"
    NEO4J_USER: str = "neo4j"
    NEO4J_PASSWORD: str = "password"
    NEO4J_DATABASE: str = "neo4j"
    
    EMBEDDING_DIM: int = 128
    KG_EMBEDDING_DIM: int = 128
    
    MAX_HOPS: int = 3
    REASONING_THRESHOLD: float = 0.6
    
    USER_PROFILE_UPDATE_INTERVAL: int = 300
    INTEREST_DECAY_RATE: float = 0.05
    LONG_TERM_WEIGHT: float = 0.7
    SHORT_TERM_WEIGHT: float = 0.3
    
    RECOMMENDATION_TOP_K: int = 20
    DIVERSITY_WEIGHT: float = 0.3
    FRESHNESS_WEIGHT: float = 0.2
    PERSONALIZATION_WEIGHT: float = 0.5
    
    MODEL_PATH: str = "./ml_service/models/"
    OFFLINE_MODEL_PATH: str = "./models/offline/"
    
    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()
