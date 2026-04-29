"""
全局异常处理模块
统一处理所有类型的错误，提供标准化的错误响应
"""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Union
import traceback

from fastapi import HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from ml_service.logger import logger


class ErrorCode(Enum):
    SUCCESS = 0
    INTERNAL_ERROR = 1000
    INVALID_REQUEST = 1001
    VALIDATION_ERROR = 1002
    AUTHENTICATION_FAILED = 1003
    PERMISSION_DENIED = 1004
    RATE_LIMIT_EXCEEDED = 1005
    SERVICE_UNAVAILABLE = 1006
    TIMEOUT = 1007
    
    RESOURCE_NOT_FOUND = 2001
    RESOURCE_ALREADY_EXISTS = 2002
    
    DATABASE_ERROR = 3001
    CACHE_ERROR = 3002
    NETWORK_ERROR = 3003
    
    MODEL_ERROR = 4001
    MODEL_NOT_LOADED = 4002
    MODEL_INFERENCE_ERROR = 4003
    
    USER_NOT_FOUND = 5001
    INVALID_USER_ID = 5002
    PROFILE_NOT_FOUND = 5003
    
    KG_ENTITY_NOT_FOUND = 6001
    KG_REASONING_ERROR = 6002
    
    RECOMMENDATION_ERROR = 7001
    COLD_START_ERROR = 7002


ERROR_MESSAGES = {
    ErrorCode.SUCCESS: "操作成功",
    ErrorCode.INTERNAL_ERROR: "服务器内部错误",
    ErrorCode.INVALID_REQUEST: "无效的请求参数",
    ErrorCode.VALIDATION_ERROR: "请求验证失败",
    ErrorCode.AUTHENTICATION_FAILED: "认证失败",
    ErrorCode.PERMISSION_DENIED: "没有权限执行此操作",
    ErrorCode.RATE_LIMIT_EXCEEDED: "请求频率超限，请稍后重试",
    ErrorCode.SERVICE_UNAVAILABLE: "服务暂时不可用",
    ErrorCode.TIMEOUT: "请求超时",
    ErrorCode.RESOURCE_NOT_FOUND: "资源不存在",
    ErrorCode.RESOURCE_ALREADY_EXISTS: "资源已存在",
    ErrorCode.DATABASE_ERROR: "数据库操作失败",
    ErrorCode.CACHE_ERROR: "缓存操作失败",
    ErrorCode.NETWORK_ERROR: "网络请求失败",
    ErrorCode.MODEL_ERROR: "模型操作失败",
    ErrorCode.MODEL_NOT_LOADED: "模型未加载",
    ErrorCode.MODEL_INFERENCE_ERROR: "模型推理失败",
    ErrorCode.USER_NOT_FOUND: "用户不存在",
    ErrorCode.INVALID_USER_ID: "无效的用户ID",
    ErrorCode.PROFILE_NOT_FOUND: "用户画像不存在",
    ErrorCode.KG_ENTITY_NOT_FOUND: "知识图谱实体不存在",
    ErrorCode.KG_REASONING_ERROR: "知识图谱推理失败",
    ErrorCode.RECOMMENDATION_ERROR: "推荐生成失败",
    ErrorCode.COLD_START_ERROR: "冷启动处理失败",
}


class BaseAppException(Exception):
    def __init__(
        self,
        error_code: ErrorCode,
        message: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        http_status: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    ):
        self.error_code = error_code
        self.message = message or ERROR_MESSAGES.get(error_code, "未知错误")
        self.details = details or {}
        self.http_status = http_status
        super().__init__(self.message)
    
    def to_dict(self, include_traceback: bool = False) -> Dict[str, Any]:
        result = {
            "code": self.error_code.value,
            "message": self.message,
            "details": self.details,
            "timestamp": datetime.now().isoformat()
        }
        
        if include_traceback:
            result["traceback"] = traceback.format_exc()
        
        return result


class ValidationException(BaseAppException):
    def __init__(
        self,
        message: str = "请求验证失败",
        details: Optional[Dict[str, Any]] = None,
        errors: Optional[List[Dict[str, Any]]] = None
    ):
        full_details = details or {}
        if errors:
            full_details["validation_errors"] = errors
        
        super().__init__(
            error_code=ErrorCode.VALIDATION_ERROR,
            message=message,
            details=full_details,
            http_status=status.HTTP_422_UNPROCESSABLE_ENTITY
        )


class AuthenticationException(BaseAppException):
    def __init__(
        self,
        message: str = "认证失败",
        details: Optional[Dict[str, Any]] = None
    ):
        super().__init__(
            error_code=ErrorCode.AUTHENTICATION_FAILED,
            message=message,
            details=details,
            http_status=status.HTTP_401_UNAUTHORIZED
        )


class PermissionDeniedException(BaseAppException):
    def __init__(
        self,
        message: str = "权限不足",
        details: Optional[Dict[str, Any]] = None
    ):
        super().__init__(
            error_code=ErrorCode.PERMISSION_DENIED,
            message=message,
            details=details,
            http_status=status.HTTP_403_FORBIDDEN
        )


class RateLimitExceededException(BaseAppException):
    def __init__(
        self,
        message: str = "请求频率超限",
        retry_after: int = 60,
        details: Optional[Dict[str, Any]] = None
    ):
        full_details = details or {}
        full_details["retry_after"] = retry_after
        
        super().__init__(
            error_code=ErrorCode.RATE_LIMIT_EXCEEDED,
            message=message,
            details=full_details,
            http_status=status.HTTP_429_TOO_MANY_REQUESTS
        )


class ServiceUnavailableException(BaseAppException):
    def __init__(
        self,
        message: str = "服务暂时不可用",
        retry_after: int = 300,
        details: Optional[Dict[str, Any]] = None
    ):
        full_details = details or {}
        full_details["retry_after"] = retry_after
        
        super().__init__(
            error_code=ErrorCode.SERVICE_UNAVAILABLE,
            message=message,
            details=full_details,
            http_status=status.HTTP_503_SERVICE_UNAVAILABLE
        )


class TimeoutException(BaseAppException):
    def __init__(
        self,
        message: str = "请求超时",
        details: Optional[Dict[str, Any]] = None
    ):
        super().__init__(
            error_code=ErrorCode.TIMEOUT,
            message=message,
            details=details,
            http_status=status.HTTP_504_GATEWAY_TIMEOUT
        )


class ResourceNotFoundException(BaseAppException):
    def __init__(
        self,
        resource_type: str,
        resource_id: str,
        message: Optional[str] = None
    ):
        full_message = message or f"{resource_type} 不存在: {resource_id}"
        super().__init__(
            error_code=ErrorCode.RESOURCE_NOT_FOUND,
            message=full_message,
            details={"resource_type": resource_type, "resource_id": resource_id},
            http_status=status.HTTP_404_NOT_FOUND
        )


class ModelNotLoadedException(BaseAppException):
    def __init__(
        self,
        model_name: str,
        message: Optional[str] = None
    ):
        full_message = message or f"模型未加载: {model_name}"
        super().__init__(
            error_code=ErrorCode.MODEL_NOT_LOADED,
            message=full_message,
            details={"model_name": model_name},
            http_status=status.HTTP_503_SERVICE_UNAVAILABLE
        )


class ModelInferenceException(BaseAppException):
    def __init__(
        self,
        model_name: str,
        error: str,
        details: Optional[Dict[str, Any]] = None
    ):
        full_details = details or {}
        full_details["model_name"] = model_name
        full_details["error_details"] = str(error)
        
        super().__init__(
            error_code=ErrorCode.MODEL_INFERENCE_ERROR,
            message=f"模型推理失败: {model_name}",
            details=full_details,
            http_status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


class UserNotFoundException(BaseAppException):
    def __init__(
        self,
        user_id: str,
        message: Optional[str] = None
    ):
        full_message = message or f"用户不存在: {user_id}"
        super().__init__(
            error_code=ErrorCode.USER_NOT_FOUND,
            message=full_message,
            details={"user_id": user_id},
            http_status=status.HTTP_404_NOT_FOUND
        )


class KGEntityNotFoundException(BaseAppException):
    def __init__(
        self,
        entity_id: str,
        message: Optional[str] = None
    ):
        full_message = message or f"知识图谱实体不存在: {entity_id}"
        super().__init__(
            error_code=ErrorCode.KG_ENTITY_NOT_FOUND,
            message=full_message,
            details={"entity_id": entity_id},
            http_status=status.HTTP_404_NOT_FOUND
        )


def create_error_response(
    error_code: ErrorCode,
    message: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
    request: Optional[Request] = None,
    include_traceback: bool = False
) -> Dict[str, Any]:
    response = {
        "code": error_code.value,
        "message": message or ERROR_MESSAGES.get(error_code, "未知错误"),
        "details": details or {},
        "timestamp": datetime.now().isoformat()
    }
    
    if request:
        response["request_id"] = request.state.request_id if hasattr(request.state, "request_id") else None
        response["path"] = request.url.path
    
    if include_traceback:
        response["traceback"] = traceback.format_exc()
    
    return response


async def base_app_exception_handler(request: Request, exc: BaseAppException) -> JSONResponse:
    logger.error(
        f"AppException: {exc.error_code.name} - {exc.message}",
        extra={
            "error_code": exc.error_code.value,
            "http_status": exc.http_status,
            "path": request.url.path,
            "method": request.method,
            "details": exc.details
        }
    )
    
    return JSONResponse(
        status_code=exc.http_status,
        content=exc.to_dict()
    )


async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    error_code = ErrorCode.INTERNAL_ERROR
    message = exc.detail
    
    if exc.status_code == status.HTTP_404_NOT_FOUND:
        error_code = ErrorCode.RESOURCE_NOT_FOUND
        message = "资源不存在"
    elif exc.status_code == status.HTTP_401_UNAUTHORIZED:
        error_code = ErrorCode.AUTHENTICATION_FAILED
    elif exc.status_code == status.HTTP_403_FORBIDDEN:
        error_code = ErrorCode.PERMISSION_DENIED
    elif exc.status_code == status.HTTP_429_TOO_MANY_REQUESTS:
        error_code = ErrorCode.RATE_LIMIT_EXCEEDED
    elif exc.status_code == status.HTTP_503_SERVICE_UNAVAILABLE:
        error_code = ErrorCode.SERVICE_UNAVAILABLE
    elif exc.status_code == status.HTTP_504_GATEWAY_TIMEOUT:
        error_code = ErrorCode.TIMEOUT
    
    logger.warning(
        f"HTTPException: {exc.status_code} - {exc.detail}",
        extra={
            "http_status": exc.status_code,
            "path": request.url.path,
            "method": request.method
        }
    )
    
    return JSONResponse(
        status_code=exc.status_code,
        content=create_error_response(
            error_code=error_code,
            message=message,
            request=request
        )
    )


async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    errors = []
    for error in exc.errors():
        error_info = {
            "field": ".".join(str(loc) for loc in error.get("loc", [])),
            "message": error.get("msg", ""),
            "type": error.get("type", "")
        }
        errors.append(error_info)
    
    logger.warning(
        f"Validation error: {len(errors)} errors",
        extra={
            "path": request.url.path,
            "method": request.method,
            "error_count": len(errors)
        }
    )
    
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=create_error_response(
            error_code=ErrorCode.VALIDATION_ERROR,
            message="请求参数验证失败",
            details={"validation_errors": errors},
            request=request
        )
    )


async def general_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error(
        f"Unhandled exception: {type(exc).__name__} - {str(exc)}",
        exc_info=True,
        extra={
            "path": request.url.path,
            "method": request.method
        }
    )
    
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=create_error_response(
            error_code=ErrorCode.INTERNAL_ERROR,
            message="服务器内部错误，请稍后重试",
            request=request,
            include_traceback=False
        )
    )


def register_exception_handlers(app):
    app.add_exception_handler(BaseAppException, base_app_exception_handler)
    app.add_exception_handler(HTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(ValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, general_exception_handler)
    
    logger.info("Exception handlers registered")
