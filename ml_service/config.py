import os
from typing import Any, Dict, List, Optional
from pydantic import BaseSettings


class Settings(BaseSettings):
    APP_NAME: str = "kg-recsys-ml"
    APP_VERSION: str = "0.1.0"
    DEBUG: bool = False
    ENVIRONMENT: str = "production"
    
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
    
    SECURITY_REQUIRE_API_KEY: bool = True
    SECURITY_REQUIRE_TOKEN: bool = False
    SECURITY_TOKEN_SECRET: str = "your-super-secret-jwt-key-change-in-production"
    SECURITY_TOKEN_TTL_HOURS: int = 24
    
    SECURITY_API_KEYS: List[Dict[str, Any]] = [
        {
            "key": "ml-service-key-prod-001",
            "name": "Production Service Key",
            "permissions": ["read", "write", "admin"],
            "rate_limit": 10000,
            "enabled": True
        },
        {
            "key": "ml-service-key-dev-001",
            "name": "Development Service Key",
            "permissions": ["read", "write"],
            "rate_limit": 5000,
            "enabled": True
        }
    ]
    
    CORS_ENABLED: bool = True
    CORS_ALLOW_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://localhost:8080",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:8080"
    ]
    CORS_ALLOW_METHODS: List[str] = ["GET", "POST", "PUT", "DELETE", "OPTIONS", "PATCH"]
    CORS_ALLOW_HEADERS: List[str] = [
        "Content-Type",
        "Authorization",
        "X-API-Key",
        "X-Request-ID",
        "Accept",
        "Origin"
    ]
    CORS_ALLOW_CREDENTIALS: bool = True
    CORS_EXPOSE_HEADERS: List[str] = [
        "X-Request-ID",
        "X-RateLimit-Limit",
        "X-RateLimit-Remaining",
        "X-RateLimit-Reset"
    ]
    CORS_MAX_AGE: int = 86400
    
    ALLOWED_ORIGINS: List[str] = CORS_ALLOW_ORIGINS
    ALLOWED_METHODS: List[str] = CORS_ALLOW_METHODS
    ALLOWED_HEADERS: List[str] = CORS_ALLOW_HEADERS
    ALLOW_CREDENTIALS: bool = CORS_ALLOW_CREDENTIALS
    
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_DEFAULT_LIMIT: int = 100
    RATE_LIMIT_DEFAULT_WINDOW_SECONDS: int = 60
    RATE_LIMIT_STRATEGIES: List[Dict[str, Any]] = [
        {
            "type": "ip",
            "enabled": True,
            "limit": 60,
            "window_seconds": 60
        },
        {
            "type": "api_key",
            "enabled": True,
            "limit": 1000,
            "window_seconds": 60
        },
        {
            "type": "user",
            "enabled": True,
            "limit": 500,
            "window_seconds": 60
        }
    ]
    RATE_LIMIT_BYPASS_IPS: List[str] = ["127.0.0.1", "::1"]
    RATE_LIMIT_HEADERS: Dict[str, str] = {
        "limit": "X-RateLimit-Limit",
        "remaining": "X-RateLimit-Remaining",
        "reset": "X-RateLimit-Reset",
        "retry_after": "Retry-After"
    }
    
    RATE_LIMIT_REQUESTS_PER_SECOND: float = 10.0
    RATE_LIMIT_BURST: int = 20
    RATE_LIMIT_WINDOW_SECONDS: int = 60
    RATE_LIMIT_MAX_REQUESTS: int = 600
    
    CIRCUIT_BREAKER_ENABLED: bool = True
    CIRCUIT_BREAKER_FAILURE_THRESHOLD: int = 5
    CIRCUIT_BREAKER_TIMEOUT_MS: int = 30000
    CIRCUIT_BREAKER_MAX_HALF_OPEN_REQUESTS: int = 1
    CIRCUIT_BREAKER_MIN_REQUESTS: int = 10
    CIRCUIT_BREAKER_FAILURE_RATE_THRESHOLD: float = 0.5
    CIRCUIT_BREAKER_SLOW_REQUEST_THRESHOLD_MS: int = 1000
    CIRCUIT_BREAKER_SLOW_REQUEST_RATE_THRESHOLD: float = 0.8
    CIRCUIT_BREAKER_SERVICES: Dict[str, Dict[str, Any]] = {
        "recommendation": {
            "failure_threshold": 3,
            "timeout_ms": 5000,
            "fallback_enabled": True
        },
        "user_profile": {
            "failure_threshold": 5,
            "timeout_ms": 3000,
            "fallback_enabled": True
        },
        "knowledge_graph": {
            "failure_threshold": 10,
            "timeout_ms": 10000,
            "fallback_enabled": False
        }
    }
    
    CIRCUIT_BREAKER_TIMEOUT_SECONDS: float = 30.0
    CIRCUIT_BREAKER_RECOVERY_TIMEOUT_SECONDS: float = 60.0
    CIRCUIT_BREAKER_SUCCESS_THRESHOLD: int = 3
    
    RETRY_MAX_ATTEMPTS: int = 3
    RETRY_INITIAL_DELAY_MS: int = 100
    RETRY_MAX_DELAY_MS: int = 5000
    RETRY_MULTIPLIER: float = 2.0
    RETRY_EXPONENTIAL_ENABLED: bool = True
    RETRY_JITTER_ENABLED: bool = True
    
    RETRY_INITIAL_DELAY_SECONDS: float = 1.0
    RETRY_MAX_DELAY_SECONDS: float = 30.0
    RETRY_BACKOFF_MULTIPLIER: float = 2.0
    RETRY_JITTER: bool = True
    
    PRIVACY_LOG_MASKING_ENABLED: bool = True
    PRIVACY_LOG_MASKING_PRESERVE_PREFIX_LENGTH: int = 3
    PRIVACY_LOG_MASKING_PRESERVE_SUFFIX_LENGTH: int = 2
    PRIVACY_LOG_MASKING_MAX_MASK_LENGTH: int = 20
    PRIVACY_LOG_MASKING_MASK_CHAR: str = "*"
    PRIVACY_SENSITIVE_FIELDS: List[str] = [
        "ip", "ip_address", "email", "email_address",
        "phone", "phone_number", "mobile", "tel", "telephone",
        "id_card", "id_number", "identity_card",
        "password", "pwd", "secret", "private_key", "public_key",
        "api_key", "api-key", "apikey", "token", "access_token", "refresh_token",
        "authorization", "proxy-authorization", "cookie", "set-cookie",
        "location", "location_data", "address", "full_address",
        "gps", "latitude", "longitude", "lat", "lng", "geo", "geolocation",
        "credit_card", "card_number", "bank_card", "debit_card",
        "cvv", "cvc", "expiry", "expiration",
        "ssn", "social_security", "tax_id", "passport",
        "zip_code", "postal_code", "zip"
    ]
    
    DATA_MASKING_ENABLED: bool = True
    MASK_LOGS: bool = True
    MASK_API_RESPONSES: bool = False
    SENSITIVE_FIELDS: List[str] = PRIVACY_SENSITIVE_FIELDS
    
    MONITORING_ENABLED: bool = True
    HEALTH_CHECK_ENABLED: bool = True
    MAX_MODEL_SIZE_MB: int = 100
    MEMORY_THRESHOLD_PERCENT: float = 85.0
    CPU_THRESHOLD_PERCENT: float = 90.0
    DISK_THRESHOLD_PERCENT: float = 90.0
    
    OFFLINE_ENGINE_HEALTH_CHECK_INTERVAL: int = 60
    OFFLINE_ENGINE_MAX_CONSECUTIVE_ERRORS: int = 5
    OFFLINE_ENGINE_RECOVERY_ATTEMPTS: int = 3
    OFFLINE_ENGINE_MEMORY_LIMIT_MB: int = 512
    OFFLINE_ENGINE_GPU_MEMORY_LIMIT_MB: int = 2048
    OFFLINE_ENGINE_AUTO_RESTART: bool = True
    
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "json"
    LOG_SENSITIVE_DATA: bool = False
    LOG_REQUEST_ID: bool = True
    LOG_CLIENT_IP: bool = False
    LOG_INCLUDE_TIMESTAMP: bool = True
    LOG_INCLUDE_LEVEL: bool = True
    LOG_INCLUDE_MODULE: bool = True
    LOG_INCLUDE_FUNCTION: bool = False
    LOG_INCLUDE_LINE: bool = False
    LOG_FILE_ENABLED: bool = False
    LOG_FILE_PATH: str = "./logs/ml_service.log"
    LOG_FILE_MAX_SIZE_MB: int = 100
    LOG_FILE_BACKUP_COUNT: int = 10
    
    REQUIRE_AUTH: bool = SECURITY_REQUIRE_API_KEY
    DEFAULT_API_KEY: Optional[str] = None
    JWT_SECRET: str = SECURITY_TOKEN_SECRET
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_SECONDS: int = SECURITY_TOKEN_TTL_HOURS * 3600
    
    CUSTOM_FIELDS_ENABLED: bool = True
    CUSTOM_FIELDS_MAX_COUNT: int = 10
    CUSTOM_FIELDS_BLACKLIST: List[str] = [
        "password", "secret", "token", "api_key", "private_key"
    ]
    
    PRIVACY_DIFFERENTIAL_PRIVACY_ENABLED: bool = True
    PRIVACY_DEFAULT_EPSILON: float = 1.0
    PRIVACY_DEFAULT_DELTA: float = 1e-5
    
    PRIVACY_USER_ATTRIBUTE_PROTECTION_ENABLED: bool = True
    PRIVACY_UTILITY_PRESERVING_ENABLED: bool = True
    PRIVACY_UTILITY_TOLERANCE: float = 0.1
    
    COLD_START_EXPLORATION_RATIO: float = 0.3
    
    COLD_START_MAX_HISTORY: int = 50
    COLD_START_THRESHOLD_INTERACTIONS: int = 20
    COLD_START_THRESHOLD_DAYS: int = 7
    COLD_START_INITIAL_LEARNING_RATE: float = 0.15
    COLD_START_MIN_LEARNING_RATE: float = 0.02
    COLD_START_MIN_EXPLORATION_RATIO: float = 0.1
    COLD_START_POSITIVE_BOOST: float = 1.5
    COLD_START_NEGATIVE_PENALTY: float = 0.7
    
    CROSS_SCENE_SYNC_STRATEGY: str = "real_time"
    CROSS_SCENE_MIN_TRANSFER_THRESHOLD: float = 0.1
    CROSS_SCENE_MAX_TRANSFER_STRENGTH: float = 0.5
    CROSS_SCENE_USE_KNOWLEDGE_GRAPH: bool = False
    CROSS_SCENE_MAX_HISTORY_EVENTS: int = 100
    
    REAL_TIME_SYNC_MAX_QUEUE_SIZE: int = 1000
    REAL_TIME_SYNC_MAX_RETRIES: int = 3
    REAL_TIME_SYNC_BATCH_SIZE: int = 10
    
    CACHE_PREFETCH_ENABLED: bool = True
    CACHE_PREFETCH_THRESHOLD: float = 0.7
    CACHE_INCREMENTAL_UPDATE_ENABLED: bool = True
    
    INTEREST_DECAY_STRATEGY: str = "hybrid"
    INTEREST_DECAY_BASE_RATE: float = 0.05
    INTEREST_DECAY_MIN_RATE: float = 0.005
    INTEREST_DECAY_MAX_RATE: float = 0.3
    INTEREST_DECAY_ACTIVITY_WEIGHT: float = 0.3
    INTEREST_DECAY_STRENGTH_WEIGHT: float = 0.3
    INTEREST_DECAY_FEEDBACK_WEIGHT: float = 0.4
    INTEREST_DECAY_PERIODIC_AMPLITUDE: float = 0.2
    INTEREST_DECAY_PERIODIC_PERIOD_DAYS: float = 7.0
    
    class Config:
        env_file = ".env"
        case_sensitive = True
        
        @classmethod
        def parse_env_var(cls, field_name: str, raw_val: str) -> Any:
            if field_name in [
                'CORS_ALLOW_ORIGINS', 'CORS_ALLOW_METHODS', 'CORS_ALLOW_HEADERS',
                'ALLOWED_ORIGINS', 'ALLOWED_METHODS', 'ALLOWED_HEADERS',
                'PRIVACY_SENSITIVE_FIELDS', 'SENSITIVE_FIELDS',
                'RATE_LIMIT_BYPASS_IPS', 'CUSTOM_FIELDS_BLACKLIST'
            ]:
                if raw_val.startswith('[') and raw_val.endswith(']'):
                    import json
                    return json.loads(raw_val)
                return [s.strip() for s in raw_val.split(',')]
            return cls.json_loads(raw_val)


settings = Settings()
