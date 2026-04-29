"""
ML Service API - FastAPI 入口
提供用户画像、意图识别、推荐算法、知识图谱等服务
包含安全增强：全局异常处理、API Key鉴权、限流、CORS、数据脱敏
"""

import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Union

from fastapi import FastAPI, HTTPException, Query, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ml_service.config import settings
from ml_service.logger import logger, Timer
from ml_service.feature_engineering import feature_pipeline, BehaviorFeature
from ml_service.intent_recognition import intent_service, IntentType, UserIntent
from ml_service.user_profile import profile_service, DynamicUserProfile, UserInterest
from ml_service.kg_embedding import kg_service, KGEntity, KGRelation, KGPath
from ml_service.recommendation import recommender, RecommendationItem, UserItemInteraction
from ml_service.offline_engine import offline_engine, LightweightModel
from ml_service.security.masking import (
    init_sensitive_fields,
    mask_string,
    mask_dict,
    is_sensitive_field
)
from ml_service.security.auth import (
    init_auth,
    validate_api_key,
    extract_api_key,
    check_permission,
    get_api_key_info
)
from ml_service.security.rate_limit import (
    init_rate_limiter,
    stop_rate_limiter,
    check_rate_limit,
    check_ip_rate_limit,
    check_api_key_rate_limit,
    get_client_ip,
    set_rate_limit_headers,
    set_rate_limit_exceeded_headers
)
from ml_service.security.circuit_breaker import (
    init_circuit_breaker,
    retry_with_config,
    execute_with_circuit_breaker_async,
    get_circuit_breaker
)


class APIError(Exception):
    """
    Base API error exception
    """
    
    def __init__(
        self,
        status_code: int,
        error_code: str,
        message: str,
        details: Dict[str, Any] = None
    ):
        self.status_code = status_code
        self.error_code = error_code
        self.message = message
        self.details = details or {}
        super().__init__(self.message)


class AuthenticationError(APIError):
    """
    Authentication error
    """
    
    def __init__(self, message: str = "Authentication failed", details: Dict[str, Any] = None):
        super().__init__(
            status_code=401,
            error_code="AUTHENTICATION_ERROR",
            message=message,
            details=details
        )


class AuthorizationError(APIError):
    """
    Authorization error
    """
    
    def __init__(self, message: str = "Permission denied", details: Dict[str, Any] = None):
        super().__init__(
            status_code=403,
            error_code="AUTHORIZATION_ERROR",
            message=message,
            details=details
        )


class RateLimitExceededError(APIError):
    """
    Rate limit exceeded error
    """
    
    def __init__(
        self,
        message: str = "Rate limit exceeded",
        retry_after: int = 60,
        details: Dict[str, Any] = None
    ):
        super().__init__(
            status_code=429,
            error_code="RATE_LIMIT_EXCEEDED",
            message=message,
            details=details
        )
        self.retry_after = retry_after


class ValidationError(APIError):
    """
    Validation error
    """
    
    def __init__(self, message: str = "Validation error", details: Dict[str, Any] = None):
        super().__init__(
            status_code=400,
            error_code="VALIDATION_ERROR",
            message=message,
            details=details
        )


class ServiceUnavailableError(APIError):
    """
    Service unavailable error
    """
    
    def __init__(self, message: str = "Service unavailable", details: Dict[str, Any] = None):
        super().__init__(
            status_code=503,
            error_code="SERVICE_UNAVAILABLE",
            message=message,
            details=details
        )


class ErrorResponse(BaseModel):
    """
    Standard error response model
    """
    error_code: str
    message: str
    details: Dict[str, Any] = Field(default_factory=dict)
    request_id: Optional[str] = None
    timestamp: str


class SuccessResponse(BaseModel):
    """
    Standard success response model
    """
    status: str = "success"
    request_id: Optional[str] = None
    timestamp: str
    data: Any


app = FastAPI(
    title="KG-RecSys ML Service",
    description="基于知识图谱语义推理的智能推荐系统机器学习服务",
    version=settings.APP_VERSION
)

_cors_enabled = getattr(settings, 'CORS_ENABLED', True)
if _cors_enabled:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=getattr(settings, 'CORS_ALLOW_ORIGINS', ["*"]),
        allow_credentials=getattr(settings, 'CORS_ALLOW_CREDENTIALS', True),
        allow_methods=getattr(settings, 'CORS_ALLOW_METHODS', ["*"]),
        allow_headers=getattr(settings, 'CORS_ALLOW_HEADERS', ["*"]),
        expose_headers=getattr(settings, 'CORS_EXPOSE_HEADERS', []),
        max_age=getattr(settings, 'CORS_MAX_AGE', 86400)
    )


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    """
    Middleware to add request ID to each request
    """
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id
    
    start_time = time.perf_counter()
    
    response = await call_next(request)
    
    duration_ms = (time.perf_counter() - start_time) * 1000
    
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Response-Time"] = f"{duration_ms:.2f}ms"
    
    return response


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    """
    Middleware for rate limiting
    """
    if not getattr(settings, 'RATE_LIMIT_ENABLED', True):
        return await call_next(request)
    
    if request.url.path in ["/health", "/docs", "/openapi.json"]:
        return await call_next(request)
    
    ip = get_client_ip(request)
    
    allowed, remaining, limit, reset_time = check_ip_rate_limit(request)
    
    if not allowed:
        retry_after = int(reset_time - time.time())
        if retry_after < 1:
            retry_after = 1
        
        error_response = ErrorResponse(
            error_code="RATE_LIMIT_EXCEEDED",
            message=f"Rate limit exceeded for IP: {mask_string(ip, 'ip')}",
            details={"limit": limit, "retry_after": retry_after},
            request_id=getattr(request.state, 'request_id', None),
            timestamp=datetime.now().isoformat()
        )
        
        response = JSONResponse(
            status_code=429,
            content=error_response.dict()
        )
        
        headers: Dict[str, str] = {}
        set_rate_limit_exceeded_headers(headers, limit, retry_after)
        
        for key, value in headers.items():
            response.headers[key] = str(value)
        
        logger.warning(f"Rate limit exceeded for IP: {mask_string(ip, 'ip')}")
        
        return response
    
    api_key = extract_api_key(request)
    if api_key:
        api_key_info = get_api_key_info(api_key)
        allowed, remaining, limit, reset_time = check_api_key_rate_limit(api_key, api_key_info)
        
        if not allowed:
            retry_after = int(reset_time - time.time())
            if retry_after < 1:
                retry_after = 1
            
            error_response = ErrorResponse(
                error_code="RATE_LIMIT_EXCEEDED",
                message="Rate limit exceeded for API Key",
                details={"limit": limit, "retry_after": retry_after},
                request_id=getattr(request.state, 'request_id', None),
                timestamp=datetime.now().isoformat()
            )
            
            response = JSONResponse(
                status_code=429,
                content=error_response.dict()
            )
            
            headers: Dict[str, str] = {}
            set_rate_limit_exceeded_headers(headers, limit, retry_after)
            
            for key, value in headers.items():
                response.headers[key] = str(value)
            
            logger.warning("Rate limit exceeded for API Key")
            
            return response
    
    response = await call_next(request)
    
    headers: Dict[str, str] = {}
    set_rate_limit_headers(headers, remaining, limit, reset_time)
    
    for key, value in headers.items():
        response.headers[key] = str(value)
    
    return response


@app.middleware("http")
async def api_key_auth_middleware(request: Request, call_next):
    """
    Middleware for API Key authentication
    """
    if not getattr(settings, 'SECURITY_REQUIRE_API_KEY', False):
        request.state.api_key_info = None
        return await call_next(request)
    
    if request.url.path in ["/health", "/docs", "/openapi.json", "/"]:
        request.state.api_key_info = None
        return await call_next(request)
    
    api_key = extract_api_key(request)
    
    if not api_key:
        error_response = ErrorResponse(
            error_code="MISSING_API_KEY",
            message="API Key is required",
            details={"hint": "Provide X-API-Key header or api_key query parameter"},
            request_id=getattr(request.state, 'request_id', None),
            timestamp=datetime.now().isoformat()
        )
        
        return JSONResponse(
            status_code=401,
            content=error_response.dict()
        )
    
    api_key_info = validate_api_key(api_key)
    
    if not api_key_info:
        error_response = ErrorResponse(
            error_code="INVALID_API_KEY",
            message="Invalid or expired API Key",
            request_id=getattr(request.state, 'request_id', None),
            timestamp=datetime.now().isoformat()
        )
        
        logger.warning(f"Invalid API Key attempt: {mask_string(api_key, 'api_key')}")
        
        return JSONResponse(
            status_code=401,
            content=error_response.dict()
        )
    
    request.state.api_key_info = api_key_info
    
    return await call_next(request)


@app.exception_handler(APIError)
async def api_error_handler(request: Request, exc: APIError) -> JSONResponse:
    """
    Handler for custom API errors
    """
    error_response = ErrorResponse(
        error_code=exc.error_code,
        message=exc.message,
        details=exc.details,
        request_id=getattr(request.state, 'request_id', None),
        timestamp=datetime.now().isoformat()
    )
    
    logger.error(f"API Error [{exc.error_code}]: {exc.message}")
    
    response = JSONResponse(
        status_code=exc.status_code,
        content=error_response.dict()
    )
    
    if isinstance(exc, RateLimitExceededError):
        response.headers["Retry-After"] = str(exc.retry_after)
    
    return response


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """
    Handler for HTTP exceptions
    """
    error_response = ErrorResponse(
        error_code=f"HTTP_{exc.status_code}",
        message=exc.detail,
        request_id=getattr(request.state, 'request_id', None),
        timestamp=datetime.now().isoformat()
    )
    
    logger.error(f"HTTP Exception [{exc.status_code}]: {exc.detail}")
    
    return JSONResponse(
        status_code=exc.status_code,
        content=error_response.dict()
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """
    Global exception handler
    """
    error_response = ErrorResponse(
        error_code="INTERNAL_ERROR",
        message="An unexpected error occurred",
        request_id=getattr(request.state, 'request_id', None),
        timestamp=datetime.now().isoformat()
    )
    
    logger.exception(f"Unhandled exception: {str(exc)}")
    
    return JSONResponse(
        status_code=500,
        content=error_response.dict()
    )


def get_required_permission(endpoint: str, method: str) -> str:
    """
    Get required permission for an endpoint
    
    Args:
        endpoint: API endpoint path
        method: HTTP method
        
    Returns:
        Required permission string
    """
    write_methods = {'POST', 'PUT', 'DELETE', 'PATCH'}
    
    if method.upper() in write_methods:
        return "write"
    
    return "read"


async def require_permission(request: Request):
    """
    Dependency to check permission
    """
    if not getattr(settings, 'SECURITY_REQUIRE_API_KEY', False):
        return None
    
    api_key_info = getattr(request.state, 'api_key_info', None)
    
    if not api_key_info:
        raise AuthorizationError("API Key info not found")
    
    required_permission = get_required_permission(
        str(request.url.path),
        request.method
    )
    
    if not check_permission(api_key_info, required_permission):
        raise AuthorizationError(
            f"Insufficient permissions. Required: {required_permission}"
        )
    
    return api_key_info


def filter_response_fields(
    data: Any,
    fields: Optional[List[str]] = None,
    exclude_fields: Optional[List[str]] = None
) -> Any:
    """
    Filter response data to include or exclude specific fields
    
    Args:
        data: Original data
        fields: Fields to include (if None, include all)
        exclude_fields: Fields to exclude
        
    Returns:
        Filtered data
    """
    if not fields and not exclude_fields:
        return data
    
    if isinstance(data, dict):
        result = {}
        
        for key, value in data.items():
            if exclude_fields and key in exclude_fields:
                continue
            
            if fields and key not in fields:
                continue
            
            if is_sensitive_field(key):
                if isinstance(value, str):
                    result[key] = mask_string(value, key)
                elif isinstance(value, dict):
                    result[key] = mask_dict(value)
                else:
                    result[key] = value
            else:
                result[key] = filter_response_fields(value, fields, exclude_fields)
        
        return result
    
    elif isinstance(data, list):
        return [filter_response_fields(item, fields, exclude_fields) for item in data]
    
    else:
        return data


def create_success_response(
    data: Any,
    request_id: Optional[str] = None,
    fields: Optional[List[str]] = None,
    exclude_fields: Optional[List[str]] = None
) -> SuccessResponse:
    """
    Create a standard success response
    
    Args:
        data: Response data
        request_id: Request ID
        fields: Fields to include
        exclude_fields: Fields to exclude
        
    Returns:
        SuccessResponse
    """
    filtered_data = filter_response_fields(data, fields, exclude_fields)
    
    return SuccessResponse(
        request_id=request_id,
        timestamp=datetime.now().isoformat(),
        data=filtered_data
    )


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    timestamp: str


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="ok",
        service=settings.APP_NAME,
        version=settings.APP_VERSION,
        timestamp=datetime.now().isoformat()
    )


@app.get("/")
async def root():
    return {
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "endpoints": {
            "health": "/health",
            "docs": "/docs",
            "user_profile": "/api/v1/profile/{user_id}",
            "behavior": "/api/v1/behavior/log",
            "intent": "/api/v1/intent/{user_id}",
            "recommend": "/api/v1/recommend/{user_id}",
            "kg": "/api/v1/kg/entity/{entity_id}"
        }
    }


class BehaviorLogRequest(BaseModel):
    user_id: str
    session_id: Optional[str] = None
    action: str
    action_type: Optional[str] = None
    category: Optional[str] = None
    item_id: Optional[str] = None
    item_type: Optional[str] = None
    item_title: Optional[str] = None
    item_categories: Optional[List[str]] = None
    time_spent: int = 0
    scroll_depth: float = 0.0
    source: Optional[str] = None
    referrer: Optional[str] = None
    page_url: Optional[str] = None
    device: Optional[str] = None
    os: Optional[str] = None
    browser: Optional[str] = None
    ip: Optional[str] = None
    location: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    kg_entities: Optional[List[str]] = None
    timestamp: Optional[datetime] = None


class BehaviorLogResponse(BaseModel):
    log_id: str
    status: str
    profile_updated: bool
    features_extracted: int


@app.post("/api/v1/behavior/log", response_model=SuccessResponse)
async def log_behavior(
    request: Request,
    behavior_request: BehaviorLogRequest,
    _=Depends(require_permission),
    fields: Optional[List[str]] = Query(None, description="Fields to include in response"),
    exclude_fields: Optional[List[str]] = Query(None, description="Fields to exclude from response")
):
    request_id = getattr(request.state, 'request_id', None)
    
    logger.info(
        f"Logging behavior for user {behavior_request.user_id}: {behavior_request.action}",
        request_id=request_id
    )
    
    masked_ip = mask_string(behavior_request.ip, 'ip') if behavior_request.ip else None
    masked_location = mask_string(behavior_request.location, 'location') if behavior_request.location else None
    
    behavior_data = {
        "user_id": behavior_request.user_id,
        "session_id": behavior_request.session_id,
        "action": behavior_request.action,
        "action_type": behavior_request.action_type,
        "category": behavior_request.category,
        "item_id": behavior_request.item_id,
        "item_type": behavior_request.item_type,
        "item_title": behavior_request.item_title,
        "item_categories": behavior_request.item_categories,
        "time_spent": behavior_request.time_spent,
        "scroll_depth": behavior_request.scroll_depth,
        "source": behavior_request.source,
        "referrer": behavior_request.referrer,
        "page_url": behavior_request.page_url,
        "device": behavior_request.device,
        "os": behavior_request.os,
        "browser": behavior_request.browser,
        "ip": masked_ip,
        "location": masked_location,
        "metadata": mask_dict(behavior_request.metadata) if behavior_request.metadata else None,
        "kg_entities": behavior_request.kg_entities,
        "created_at": behavior_request.timestamp or datetime.now()
    }
    
    async def execute_behavior_update():
        with Timer("behavior_update"):
            profile = profile_service.update_profile_with_behavior(
                behavior_request.user_id,
                behavior_data
            )
            
            behavior_logs = [behavior_data]
            features = feature_pipeline.process(behavior_logs, behavior_request.user_id)
            
            intent_service.recognize(behavior_request.user_id, behavior_logs)
            
            return profile, features
    
    try:
        profile, features = await execute_with_circuit_breaker_async(
            "user_profile",
            execute_behavior_update
        )
    except Exception as e:
        logger.error(f"Failed to log behavior: {str(e)}")
        raise ServiceUnavailableError("Failed to process behavior log")
    
    response_data = BehaviorLogResponse(
        log_id=f"log_{behavior_request.user_id}_{datetime.now().strftime('%Y%m%d%H%M%S')}",
        status="success",
        profile_updated=True,
        features_extracted=features.get("feature_count", 0)
    )
    
    return create_success_response(
        data=response_data.dict(),
        request_id=request_id,
        fields=fields,
        exclude_fields=exclude_fields
    )


class UserProfileResponse(BaseModel):
    user_id: str
    basic_attributes: Dict[str, Any]
    top_interests: List[Dict[str, Any]]
    behavior_statistics: Dict[str, Any]
    last_updated_at: str
    profile_version: int


@app.get("/api/v1/profile/{user_id}", response_model=SuccessResponse)
async def get_user_profile(
    request: Request,
    user_id: str,
    _=Depends(require_permission),
    fields: Optional[List[str]] = Query(None, description="Fields to include in response"),
    exclude_fields: Optional[List[str]] = Query(None, description="Fields to exclude from response")
):
    request_id = getattr(request.state, 'request_id', None)
    
    logger.info(
        f"Getting profile for user {user_id}",
        request_id=request_id
    )
    
    async def get_profile():
        with Timer("get_profile"):
            return profile_service.get_profile_snapshot(user_id)
    
    try:
        snapshot = await execute_with_circuit_breaker_async(
            "user_profile",
            get_profile
        )
    except Exception as e:
        logger.error(f"Failed to get profile: {str(e)}")
        raise ServiceUnavailableError("Failed to get user profile")
    
    response_data = UserProfileResponse(
        user_id=snapshot["user_id"],
        basic_attributes=snapshot["basic_attributes"],
        top_interests=snapshot["top_interests"],
        behavior_statistics=snapshot["behavior_statistics"],
        last_updated_at=snapshot["last_updated_at"],
        profile_version=snapshot["profile_version"]
    )
    
    return create_success_response(
        data=response_data.dict(),
        request_id=request_id,
        fields=fields,
        exclude_fields=exclude_fields
    )


class UserInterestResponse(BaseModel):
    user_id: str
    interests: List[Dict[str, Any]]
    count: int


@app.get("/api/v1/profile/{user_id}/interests", response_model=SuccessResponse)
async def get_user_interests(
    request: Request,
    user_id: str,
    category: Optional[str] = Query(None, description="兴趣类别过滤"),
    limit: int = Query(20, ge=1, le=100, description="返回数量限制"),
    _=Depends(require_permission),
    fields: Optional[List[str]] = Query(None, description="Fields to include in response"),
    exclude_fields: Optional[List[str]] = Query(None, description="Fields to exclude from response")
):
    request_id = getattr(request.state, 'request_id', None)
    
    logger.info(
        f"Getting interests for user {user_id}",
        request_id=request_id
    )
    
    async def get_interests():
        with Timer("get_interests"):
            profile = profile_service.get_or_create_profile(user_id)
            return profile.get_top_interests(limit, category)
    
    try:
        top_interests = await execute_with_circuit_breaker_async(
            "user_profile",
            get_interests
        )
    except Exception as e:
        logger.error(f"Failed to get interests: {str(e)}")
        raise ServiceUnavailableError("Failed to get user interests")
    
    current_time = datetime.now()
    interests_list = [
        {
            "category": i.category,
            "sub_category": i.sub_category,
            "entity_id": i.entity_id,
            "score": i.get_decayed_score(current_time),
            "confidence": i.confidence,
            "is_long_term": i.is_long_term,
            "click_count": i.click_count,
            "view_count": i.view_count,
            "last_occurred_at": i.last_occurred_at.isoformat()
        }
        for i in top_interests
    ]
    
    response_data = UserInterestResponse(
        user_id=user_id,
        interests=interests_list,
        count=len(interests_list)
    )
    
    return create_success_response(
        data=response_data.dict(),
        request_id=request_id,
        fields=fields,
        exclude_fields=exclude_fields
    )


class UserIntentResponse(BaseModel):
    user_id: str
    primary_intent: Optional[Dict[str, Any]]
    active_intents: List[Dict[str, Any]]
    timestamp: str


@app.get("/api/v1/intent/{user_id}", response_model=SuccessResponse)
async def get_user_intent(
    request: Request,
    user_id: str,
    _=Depends(require_permission),
    fields: Optional[List[str]] = Query(None, description="Fields to include in response"),
    exclude_fields: Optional[List[str]] = Query(None, description="Fields to exclude from response")
):
    request_id = getattr(request.state, 'request_id', None)
    
    logger.info(
        f"Getting intent for user {user_id}",
        request_id=request_id
    )
    
    primary = intent_service.get_primary_intent(user_id)
    active = intent_service.get_active_intents(user_id)
    
    def intent_to_dict(intent):
        if intent is None:
            return None
        return {
            "intent_type": intent.intent_type.value,
            "confidence": intent.confidence,
            "weighted_score": intent.get_weighted_score(),
            "detected_at": intent.detected_at.isoformat(),
            "context": intent.context,
            "supporting_entities": intent.supporting_entities
        }
    
    response_data = UserIntentResponse(
        user_id=user_id,
        primary_intent=intent_to_dict(primary),
        active_intents=[intent_to_dict(i) for i in active],
        timestamp=datetime.now().isoformat()
    )
    
    return create_success_response(
        data=response_data.dict(),
        request_id=request_id,
        fields=fields,
        exclude_fields=exclude_fields
    )


class RecommendationResponse(BaseModel):
    user_id: str
    recommendations: List[Dict[str, Any]]
    count: int
    timestamp: str


@app.get("/api/v1/recommend/{user_id}", response_model=SuccessResponse)
async def get_recommendations(
    request: Request,
    user_id: str,
    top_k: int = Query(20, ge=1, le=100, description="推荐数量"),
    item_type: Optional[str] = Query(None, description="内容类型过滤: news, course, movie, service"),
    use_offline: bool = Query(False, description="是否使用离线引擎"),
    _=Depends(require_permission),
    fields: Optional[List[str]] = Query(None, description="Fields to include in response"),
    exclude_fields: Optional[List[str]] = Query(None, description="Fields to exclude from response")
):
    request_id = getattr(request.state, 'request_id', None)
    
    logger.info(
        f"Getting recommendations for user {user_id}",
        request_id=request_id
    )
    
    async def get_recs():
        with Timer("recommendation"):
            if use_offline and offline_engine.is_loaded:
                return offline_engine.recommend(user_id, top_k, item_type)
            else:
                context = {"item_type": item_type} if item_type else None
                return recommender.recommend(user_id, top_k, context)
    
    try:
        recs = await execute_with_circuit_breaker_async(
            "recommendation",
            get_recs
        )
    except Exception as e:
        logger.error(f"Failed to get recommendations: {str(e)}")
        raise ServiceUnavailableError("Failed to get recommendations")
    
    recs_list = [
        {
            "id": r.id,
            "item_id": r.item_id,
            "item_type": r.item_type,
            "title": r.title,
            "image_url": r.image_url,
            "score": r.score,
            "rank": r.rank,
            "reason": r.reason,
            "explanation": r.explanation,
            "kg_context": r.kg_context
        }
        for r in recs
    ]
    
    response_data = RecommendationResponse(
        user_id=user_id,
        recommendations=recs_list,
        count=len(recs_list),
        timestamp=datetime.now().isoformat()
    )
    
    return create_success_response(
        data=response_data.dict(),
        request_id=request_id,
        fields=fields,
        exclude_fields=exclude_fields
    )


class KGEntityResponse(BaseModel):
    entity: Dict[str, Any]
    relations: List[Dict[str, Any]]


@app.get("/api/v1/kg/entity/{entity_id}", response_model=SuccessResponse)
async def get_kg_entity(
    request: Request,
    entity_id: str,
    _=Depends(require_permission),
    fields: Optional[List[str]] = Query(None, description="Fields to include in response"),
    exclude_fields: Optional[List[str]] = Query(None, description="Fields to exclude from response")
):
    request_id = getattr(request.state, 'request_id', None)
    
    logger.info(
        f"Getting KG entity: {entity_id}",
        request_id=request_id
    )
    
    async def get_entity():
        with Timer("kg_query"):
            return kg_service.get_entity(entity_id)
    
    try:
        entity = await execute_with_circuit_breaker_async(
            "knowledge_graph",
            get_entity
        )
    except Exception as e:
        logger.error(f"Failed to get KG entity: {str(e)}")
        raise ServiceUnavailableError("Failed to get knowledge graph entity")
    
    if entity is None:
        raise ValidationError(f"Entity {entity_id} not found")
    
    entity_dict = {
        "id": entity.id,
        "name": entity.name,
        "entity_type": entity.entity_type,
        "description": entity.description,
        "aliases": entity.aliases,
        "categories": entity.categories,
        "properties": entity.properties,
        "popularity": entity.popularity
    }
    
    reachable = kg_service.get_reachable_entities(entity_id, max_hop=1)
    relations_list = []
    for obj_id, (path, score) in reachable.items():
        obj_entity = kg_service.get_entity(obj_id)
        relations_list.append({
            "object_id": obj_id,
            "object_name": obj_entity.name if obj_entity else None,
            "path": path,
            "score": score
        })
    
    response_data = KGEntityResponse(
        entity=entity_dict,
        relations=relations_list
    )
    
    return create_success_response(
        data=response_data.dict(),
        request_id=request_id,
        fields=fields,
        exclude_fields=exclude_fields
    )


class KGSearchResponse(BaseModel):
    query: str
    entities: List[Dict[str, Any]]
    count: int


@app.get("/api/v1/kg/search", response_model=SuccessResponse)
async def search_kg(
    request: Request,
    query: str = Query(..., description="搜索查询"),
    entity_type: Optional[str] = Query(None, description="实体类型过滤"),
    limit: int = Query(20, ge=1, le=100, description="返回数量限制"),
    _=Depends(require_permission),
    fields: Optional[List[str]] = Query(None, description="Fields to include in response"),
    exclude_fields: Optional[List[str]] = Query(None, description="Fields to exclude from response")
):
    request_id = getattr(request.state, 'request_id', None)
    
    logger.info(
        f"Searching KG for: {query}",
        request_id=request_id
    )
    
    entities = kg_service.search_entities(query, entity_type, limit)
    
    entities_list = [
        {
            "id": e.id,
            "name": e.name,
            "entity_type": e.entity_type,
            "description": e.description,
            "popularity": e.popularity
        }
        for e in entities
    ]
    
    response_data = KGSearchResponse(
        query=query,
        entities=entities_list,
        count=len(entities_list)
    )
    
    return create_success_response(
        data=response_data.dict(),
        request_id=request_id,
        fields=fields,
        exclude_fields=exclude_fields
    )


class KGReasoningResponse(BaseModel):
    subject_id: str
    predicate: Optional[str]
    results: List[Dict[str, Any]]
    count: int


@app.get("/api/v1/kg/reasoning", response_model=SuccessResponse)
async def kg_reasoning(
    request: Request,
    subject_id: str = Query(..., description="起始实体ID"),
    predicate: Optional[str] = Query(None, description="关系类型过滤"),
    threshold: float = Query(0.6, ge=0.0, le=1.0, description="置信度阈值"),
    _=Depends(require_permission),
    fields: Optional[List[str]] = Query(None, description="Fields to include in response"),
    exclude_fields: Optional[List[str]] = Query(None, description="Fields to exclude from response")
):
    request_id = getattr(request.state, 'request_id', None)
    
    logger.info(
        f"KG reasoning from {subject_id}",
        request_id=request_id
    )
    
    results = kg_service.reason(subject_id, predicate, threshold)
    
    response_data = KGReasoningResponse(
        subject_id=subject_id,
        predicate=predicate,
        results=results,
        count=len(results)
    )
    
    return create_success_response(
        data=response_data.dict(),
        request_id=request_id,
        fields=fields,
        exclude_fields=exclude_fields
    )


class OfflineEngineStatus(BaseModel):
    is_loaded: bool
    model_path: str
    user_count: int
    item_count: int
    model_size_mb: float
    health_status: str
    memory_usage_mb: Optional[float] = None
    last_error: Optional[str] = None
    consecutive_errors: int = 0


@app.get("/api/v1/offline/status", response_model=SuccessResponse)
async def get_offline_engine_status(
    request: Request,
    _=Depends(require_permission),
    fields: Optional[List[str]] = Query(None, description="Fields to include in response"),
    exclude_fields: Optional[List[str]] = Query(None, description="Fields to exclude from response")
):
    request_id = getattr(request.state, 'request_id', None)
    
    health_status = "healthy" if offline_engine.is_loaded else "unloaded"
    if hasattr(offline_engine, 'consecutive_errors'):
        if offline_engine.consecutive_errors >= getattr(settings, 'OFFLINE_ENGINE_MAX_CONSECUTIVE_ERRORS', 5):
            health_status = "degraded"
    
    response_data = OfflineEngineStatus(
        is_loaded=offline_engine.is_loaded,
        model_path=offline_engine.model_path,
        user_count=len(offline_engine.user_embeddings),
        item_count=len(offline_engine.item_embeddings),
        model_size_mb=0.0,
        health_status=health_status,
        memory_usage_mb=getattr(offline_engine, 'memory_usage_mb', None),
        last_error=getattr(offline_engine, 'last_error', None),
        consecutive_errors=getattr(offline_engine, 'consecutive_errors', 0)
    )
    
    return create_success_response(
        data=response_data.dict(),
        request_id=request_id,
        fields=fields,
        exclude_fields=exclude_fields
    )


@app.post("/api/v1/offline/load", response_model=SuccessResponse)
async def load_offline_model(
    request: Request,
    _=Depends(require_permission)
):
    request_id = getattr(request.state, 'request_id', None)
    
    logger.info(
        "Loading offline model",
        request_id=request_id
    )
    
    async def load_model():
        with Timer("load_offline_model"):
            return offline_engine.load_model()
    
    try:
        success = await execute_with_circuit_breaker_async(
            "recommendation",
            load_model
        )
    except Exception as e:
        logger.error(f"Failed to load offline model: {str(e)}")
        raise ServiceUnavailableError("Failed to load offline model")
    
    if success:
        return create_success_response(
            data={"message": "Offline model loaded successfully"},
            request_id=request_id
        )
    else:
        raise ServiceUnavailableError("Failed to load offline model")


@app.post("/api/v1/offline/update-profile", response_model=SuccessResponse)
async def update_offline_profile(
    request: Request,
    user_id: str,
    interactions: List[Dict[str, Any]],
    _=Depends(require_permission)
):
    request_id = getattr(request.state, 'request_id', None)
    
    logger.info(
        f"Updating offline profile for user {user_id}",
        request_id=request_id
    )
    
    success = offline_engine.update_user_profile(user_id, interactions)
    
    if success:
        return create_success_response(
            data={"message": "Profile updated"},
            request_id=request_id
        )
    else:
        raise ServiceUnavailableError("Failed to update profile")


@app.on_event("startup")
async def startup_event():
    """
    Startup event handler
    """
    logger.info("Initializing security components...")
    
    init_sensitive_fields()
    init_auth()
    init_rate_limiter()
    init_circuit_breaker()
    
    logger.info("Security components initialized")
    
    logger.info(f"Starting ML Service on {settings.HOST}:{settings.PORT}")
    logger.info(f"CORS enabled: {_cors_enabled}")
    logger.info(f"API Key auth required: {getattr(settings, 'SECURITY_REQUIRE_API_KEY', False)}")
    logger.info(f"Rate limiting enabled: {getattr(settings, 'RATE_LIMIT_ENABLED', True)}")


@app.on_event("shutdown")
async def shutdown_event():
    """
    Shutdown event handler
    """
    logger.info("Shutting down ML Service...")
    
    stop_rate_limiter()
    
    logger.info("ML Service shut down")


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(app, host=settings.HOST, port=settings.PORT)
