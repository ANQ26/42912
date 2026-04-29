"""
API 鉴权模块
支持 API Key 和 Bearer Token 两种鉴权方式
"""

from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from enum import Enum
from functools import wraps
from typing import Any, Dict, List, Optional, Set
import hashlib
import hmac
import secrets

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import APIKeyHeader, HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel

from ml_service.config import settings
from ml_service.logger import logger


class AuthType(Enum):
    API_KEY = "api_key"
    BEARER_TOKEN = "bearer_token"
    BOTH = "both"


class TokenScope(Enum):
    READ = "read"
    WRITE = "write"
    ADMIN = "admin"
    PROFILE_READ = "profile:read"
    PROFILE_WRITE = "profile:write"
    RECOMMEND_READ = "recommend:read"
    BEHAVIOR_WRITE = "behavior:write"
    KG_READ = "kg:read"
    OFFLINE_ADMIN = "offline:admin"


class APIKeyInfo(BaseModel):
    key_id: str
    name: str
    key_hash: str
    salt: str
    scopes: List[str]
    is_active: bool = True
    created_at: datetime
    expires_at: Optional[datetime] = None
    last_used_at: Optional[datetime] = None
    usage_count: int = 0
    rate_limit_per_minute: int = 60
    ip_whitelist: Optional[List[str]] = None


class TokenPayload(BaseModel):
    sub: str
    scopes: List[str]
    iat: datetime
    exp: datetime
    iss: str = "kg-recsys"
    jti: str = ""


class BaseAuthProvider(ABC):
    @abstractmethod
    async def authenticate(self, request: Request) -> Optional[Dict[str, Any]]:
        pass
    
    @abstractmethod
    def validate_scope(self, auth_info: Dict[str, Any], required_scope: str) -> bool:
        pass


class APIKeyAuthProvider(BaseAuthProvider):
    def __init__(self):
        self.api_keys: Dict[str, APIKeyInfo] = {}
        self._load_default_keys()
    
    def _load_default_keys(self):
        default_key = getattr(settings, "DEFAULT_API_KEY", None)
        if default_key:
            self.add_api_key(
                key_id="default",
                name="Default API Key",
                plain_key=default_key,
                scopes=[scope.value for scope in TokenScope],
                expires_at=datetime.now() + timedelta(days=365)
            )
            logger.info("Default API key loaded from settings")
    
    def _hash_key(self, plain_key: str, salt: str) -> str:
        combined = f"{salt}{plain_key}".encode("utf-8")
        return hashlib.sha256(combined).hexdigest()
    
    def add_api_key(
        self,
        key_id: str,
        name: str,
        plain_key: str,
        scopes: List[str],
        expires_at: Optional[datetime] = None,
        rate_limit_per_minute: int = 60,
        ip_whitelist: Optional[List[str]] = None
    ) -> str:
        salt = secrets.token_hex(16)
        key_hash = self._hash_key(plain_key, salt)
        
        key_info = APIKeyInfo(
            key_id=key_id,
            name=name,
            key_hash=key_hash,
            salt=salt,
            scopes=scopes,
            created_at=datetime.now(),
            expires_at=expires_at,
            rate_limit_per_minute=rate_limit_per_minute,
            ip_whitelist=ip_whitelist
        )
        
        self.api_keys[key_hash] = key_info
        logger.info(f"API key added: {key_id} ({name})")
        
        return key_hash
    
    def validate_key(self, plain_key: str, client_ip: Optional[str] = None) -> Optional[APIKeyInfo]:
        for key_hash, key_info in self.api_keys.items():
            if not key_info.is_active:
                continue
            
            if key_info.expires_at and datetime.now() > key_info.expires_at:
                continue
            
            computed_hash = self._hash_key(plain_key, key_info.salt)
            
            if hmac.compare_digest(computed_hash, key_hash):
                if key_info.ip_whitelist and client_ip not in key_info.ip_whitelist:
                    logger.warning(f"API key {key_info.key_id} rejected due to IP restriction: {client_ip}")
                    continue
                
                key_info.last_used_at = datetime.now()
                key_info.usage_count += 1
                
                logger.debug(f"API key validated: {key_info.key_id}")
                return key_info
        
        return None
    
    async def authenticate(self, request: Request) -> Optional[Dict[str, Any]]:
        api_key = request.headers.get("X-API-Key")
        if not api_key:
            api_key = request.query_params.get("api_key")
        
        if not api_key:
            return None
        
        client_ip = self._get_client_ip(request)
        
        key_info = self.validate_key(api_key, client_ip)
        if not key_info:
            logger.warning(f"Invalid API key attempt from {client_ip}")
            return None
        
        return {
            "auth_type": AuthType.API_KEY.value,
            "key_id": key_info.key_id,
            "name": key_info.name,
            "scopes": key_info.scopes,
            "rate_limit": key_info.rate_limit_per_minute
        }
    
    def validate_scope(self, auth_info: Dict[str, Any], required_scope: str) -> bool:
        scopes = auth_info.get("scopes", [])
        
        if TokenScope.ADMIN.value in scopes:
            return True
        
        return required_scope in scopes
    
    def _get_client_ip(self, request: Request) -> str:
        x_forwarded_for = request.headers.get("X-Forwarded-For")
        if x_forwarded_for:
            return x_forwarded_for.split(",")[0].strip()
        
        x_real_ip = request.headers.get("X-Real-IP")
        if x_real_ip:
            return x_real_ip
        
        return request.client.host if request.client else "unknown"


class BearerTokenAuthProvider(BaseAuthProvider):
    def __init__(self):
        self.tokens: Dict[str, TokenPayload] = {}
        self.secret_key = getattr(settings, "JWT_SECRET", secrets.token_hex(32))
        self.algorithm = "HS256"
    
    def create_token(
        self,
        subject: str,
        scopes: List[str],
        expires_in: int = 3600
    ) -> str:
        now = datetime.now()
        payload = TokenPayload(
            sub=subject,
            scopes=scopes,
            iat=now,
            exp=now + timedelta(seconds=expires_in),
            jti=secrets.token_hex(16)
        )
        
        self.tokens[payload.jti] = payload
        
        token_data = f"{payload.sub}:{payload.jti}:{payload.exp.timestamp()}"
        signature = hmac.new(
            self.secret_key.encode(),
            token_data.encode(),
            hashlib.sha256
        ).hexdigest()
        
        token = f"{payload.jti}.{signature}"
        
        logger.info(f"Token created for subject: {subject}, scopes: {scopes}")
        return token
    
    def validate_token(self, token: str) -> Optional[TokenPayload]:
        try:
            parts = token.split(".")
            if len(parts) != 2:
                return None
            
            jti, signature = parts
            
            payload = self.tokens.get(jti)
            if not payload:
                return None
            
            if datetime.now() > payload.exp:
                del self.tokens[jti]
                logger.warning(f"Token expired: {jti}")
                return None
            
            token_data = f"{payload.sub}:{payload.jti}:{payload.exp.timestamp()}"
            expected_signature = hmac.new(
                self.secret_key.encode(),
                token_data.encode(),
                hashlib.sha256
            ).hexdigest()
            
            if not hmac.compare_digest(signature, expected_signature):
                logger.warning(f"Invalid token signature: {jti}")
                return None
            
            return payload
            
        except Exception as e:
            logger.error(f"Token validation error: {e}")
            return None
    
    def revoke_token(self, jti: str) -> bool:
        if jti in self.tokens:
            del self.tokens[jti]
            logger.info(f"Token revoked: {jti}")
            return True
        return False
    
    async def authenticate(self, request: Request) -> Optional[Dict[str, Any]]:
        auth_header = request.headers.get("Authorization")
        if not auth_header:
            return None
        
        if not auth_header.startswith("Bearer "):
            return None
        
        token = auth_header[7:]
        
        payload = self.validate_token(token)
        if not payload:
            logger.warning(f"Invalid bearer token attempt")
            return None
        
        return {
            "auth_type": AuthType.BEARER_TOKEN.value,
            "subject": payload.sub,
            "scopes": payload.scopes,
            "jti": payload.jti,
            "issued_at": payload.iat.isoformat(),
            "expires_at": payload.exp.isoformat()
        }
    
    def validate_scope(self, auth_info: Dict[str, Any], required_scope: str) -> bool:
        scopes = auth_info.get("scopes", [])
        
        if TokenScope.ADMIN.value in scopes:
            return True
        
        return required_scope in scopes


class AuthManager:
    def __init__(self):
        self.api_key_provider = APIKeyAuthProvider()
        self.bearer_provider = BearerTokenAuthProvider()
        self.required_auth = getattr(settings, "REQUIRE_AUTH", True)
        
        logger.info(f"Auth manager initialized, auth required: {self.required_auth}")
    
    async def authenticate(self, request: Request) -> Optional[Dict[str, Any]]:
        if not self.required_auth:
            return {
                "auth_type": "none",
                "scopes": [scope.value for scope in TokenScope],
                "authenticated": False
            }
        
        api_key_auth = await self.api_key_provider.authenticate(request)
        if api_key_auth:
            return api_key_auth
        
        bearer_auth = await self.bearer_provider.authenticate(request)
        if bearer_auth:
            return bearer_auth
        
        return None
    
    def validate_scope(self, auth_info: Dict[str, Any], required_scope: str) -> bool:
        if not self.required_auth:
            return True
        
        auth_type = auth_info.get("auth_type")
        
        if auth_type == AuthType.API_KEY.value:
            return self.api_key_provider.validate_scope(auth_info, required_scope)
        elif auth_type == AuthType.BEARER_TOKEN.value:
            return self.bearer_provider.validate_scope(auth_info, required_scope)
        elif auth_type == "none":
            return True
        
        return False
    
    def create_api_key(
        self,
        name: str,
        scopes: List[str],
        expires_in_days: int = 365,
        rate_limit: int = 60,
        ip_whitelist: Optional[List[str]] = None
    ) -> Tuple[str, str]:
        plain_key = f"kg-{secrets.token_hex(24)}"
        key_id = f"key-{secrets.token_hex(8)}"
        
        expires_at = None
        if expires_in_days > 0:
            expires_at = datetime.now() + timedelta(days=expires_in_days)
        
        self.api_key_provider.add_api_key(
            key_id=key_id,
            name=name,
            plain_key=plain_key,
            scopes=scopes,
            expires_at=expires_at,
            rate_limit_per_minute=rate_limit,
            ip_whitelist=ip_whitelist
        )
        
        return key_id, plain_key
    
    def create_bearer_token(
        self,
        subject: str,
        scopes: List[str],
        expires_in_seconds: int = 3600
    ) -> str:
        return self.bearer_provider.create_token(
            subject=subject,
            scopes=scopes,
            expires_in=expires_in_seconds
        )
    
    def revoke_token(self, jti: str) -> bool:
        return self.bearer_provider.revoke_token(jti)


auth_manager = AuthManager()


def get_auth_manager() -> AuthManager:
    return auth_manager


async def get_current_auth(request: Request) -> Dict[str, Any]:
    auth_info = await auth_manager.authenticate(request)
    
    if auth_info is None:
        from ml_service.exceptions import AuthenticationException
        raise AuthenticationException(
            message="未提供有效的认证凭证",
            details={
                "required_headers": [
                    "X-API-Key: <your-api-key>",
                    "Authorization: Bearer <your-token>"
                ]
            }
        )
    
    return auth_info


def require_scope(required_scope: str):
    async def dependency(
        request: Request,
        auth_info: Dict[str, Any] = Depends(get_current_auth)
    ) -> Dict[str, Any]:
        if not auth_manager.validate_scope(auth_info, required_scope):
            from ml_service.exceptions import PermissionDeniedException
            raise PermissionDeniedException(
                message=f"缺少必要的权限: {required_scope}",
                details={
                    "required_scope": required_scope,
                    "provided_scopes": auth_info.get("scopes", [])
                }
            )
        
        return auth_info
    
    return dependency


api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
bearer_scheme = HTTPBearer(auto_error=False)
