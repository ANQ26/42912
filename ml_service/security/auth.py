"""
Authentication and API Key management module
鉴权和 API Key 管理模块
"""

import hashlib
import hmac
import secrets
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urlparse

import jwt
from fastapi import Request

from ml_service.config import settings
from ml_service.logger import logger


class APIKeyInfo:
    """
    API Key information container
    """
    
    def __init__(
        self,
        key: str,
        name: str,
        permissions: List[str],
        rate_limit: int = 1000,
        expires_at: Optional[datetime] = None
    ):
        self.key = key
        self.name = name
        self.permissions: Set[str] = set(permissions)
        self.rate_limit = rate_limit
        self.expires_at = expires_at or datetime.now() + timedelta(days=365)
    
    def is_valid(self) -> bool:
        """
        Check if the API key is valid (not expired)
        
        Returns:
            True if valid, False otherwise
        """
        return datetime.now() < self.expires_at
    
    def has_permission(self, permission: str) -> bool:
        """
        Check if the API key has the required permission
        
        Args:
            permission: Permission to check
            
        Returns:
            True if has permission, False otherwise
        """
        return permission in self.permissions or 'admin' in self.permissions


_api_key_map: Dict[str, APIKeyInfo] = {}
_token_secret: str = ""


def init_auth() -> None:
    """
    Initialize authentication system from configuration
    """
    global _api_key_map, _token_secret
    
    _token_secret = getattr(settings, 'SECURITY_TOKEN_SECRET', secrets.token_hex(32))
    
    api_keys_config = getattr(settings, 'SECURITY_API_KEYS', [])
    
    for key_config in api_keys_config:
        key = key_config.get('key')
        if not key:
            continue
        
        try:
            expires_at = datetime.fromisoformat(key_config['expires_at']) if 'expires_at' in key_config else None
        except (ValueError, TypeError):
            expires_at = None
        
        api_key_info = APIKeyInfo(
            key=key,
            name=key_config.get('name', 'unnamed'),
            permissions=key_config.get('permissions', ['read']),
            rate_limit=key_config.get('rate_limit', 1000),
            expires_at=expires_at
        )
        
        _api_key_map[key] = api_key_info
    
    logger.info(f"Auth system initialized with {len(_api_key_map)} API keys")


def validate_api_key(api_key: str) -> Optional[APIKeyInfo]:
    """
    Validate an API key
    
    Args:
        api_key: API key to validate
        
    Returns:
        APIKeyInfo if valid, None otherwise
    """
    if not getattr(settings, 'SECURITY_REQUIRE_API_KEY', False):
        return APIKeyInfo(
            key='bypass',
            name='bypass',
            permissions=['read', 'write', 'admin'],
            rate_limit=10000
        )
    
    if not api_key:
        return None
    
    api_key_info = _api_key_map.get(api_key)
    
    if not api_key_info:
        logger.warning(f"Invalid API key attempt: {api_key[:8]}...")
        return None
    
    if not api_key_info.is_valid():
        logger.warning(f"Expired API key used: {api_key_info.name}")
        return None
    
    return api_key_info


def extract_api_key(request: Request) -> Optional[str]:
    """
    Extract API key from request
    
    Args:
        request: FastAPI request object
        
    Returns:
        API key if found, None otherwise
    """
    api_key = request.headers.get('X-API-Key')
    
    if not api_key:
        api_key = request.query_params.get('api_key')
    
    if not api_key:
        api_key = request.query_params.get('api-key')
    
    return api_key


def check_permission(api_key_info: APIKeyInfo, permission: str) -> bool:
    """
    Check if API key has required permission
    
    Args:
        api_key_info: API key information
        permission: Required permission
        
    Returns:
        True if has permission, False otherwise
    """
    if not api_key_info:
        return False
    
    return api_key_info.has_permission(permission)


def generate_token(
    user_id: str,
    username: str,
    permissions: List[str],
    expires_in_hours: Optional[int] = None
) -> str:
    """
    Generate a JWT token
    
    Args:
        user_id: User ID
        username: Username
        permissions: List of permissions
        expires_in_hours: Token expiration time in hours
        
    Returns:
        JWT token string
    """
    if expires_in_hours is None:
        expires_in_hours = getattr(settings, 'SECURITY_TOKEN_TTL_HOURS', 24)
    
    now = datetime.now()
    expires_at = now + timedelta(hours=expires_in_hours)
    
    payload = {
        'user_id': user_id,
        'username': username,
        'permissions': permissions,
        'iat': now.timestamp(),
        'exp': expires_at.timestamp(),
        'iss': getattr(settings, 'APP_NAME', 'kg-recsys-ml'),
        'sub': user_id
    }
    
    token = jwt.encode(payload, _token_secret, algorithm='HS256')
    
    logger.info(f"Generated token for user: {user_id}")
    
    return token


def validate_token(token: str) -> Optional[Dict[str, Any]]:
    """
    Validate a JWT token
    
    Args:
        token: JWT token to validate
        
    Returns:
        Token payload if valid, None otherwise
    """
    if not getattr(settings, 'SECURITY_REQUIRE_TOKEN', False):
        return {
            'user_id': 'bypass_user',
            'username': 'bypass_user',
            'permissions': ['read', 'write', 'admin']
        }
    
    if not token:
        return None
    
    try:
        payload = jwt.decode(
            token,
            _token_secret,
            algorithms=['HS256'],
            options={
                'require_exp': True,
                'verify_exp': True
            }
        )
        
        return payload
        
    except jwt.ExpiredSignatureError:
        logger.warning("Token validation failed: expired signature")
        return None
    except jwt.InvalidTokenError as e:
        logger.warning(f"Token validation failed: {str(e)}")
        return None


def extract_token_from_header(auth_header: str) -> Optional[str]:
    """
    Extract token from Authorization header
    
    Args:
        auth_header: Authorization header value
        
    Returns:
        Token if valid format, None otherwise
    """
    if not auth_header:
        return None
    
    parts = auth_header.split()
    
    if len(parts) != 2:
        return None
    
    scheme = parts[0].lower()
    
    if scheme not in ['bearer', 'token']:
        return None
    
    return parts[1]


def add_api_key(
    key: str,
    name: str,
    permissions: List[str],
    rate_limit: int = 1000,
    expires_at: Optional[datetime] = None
) -> None:
    """
    Add a new API key
    
    Args:
        key: API key
        name: Key name/description
        permissions: List of permissions
        rate_limit: Rate limit per window
        expires_at: Expiration time
    """
    global _api_key_map
    
    api_key_info = APIKeyInfo(
        key=key,
        name=name,
        permissions=permissions,
        rate_limit=rate_limit,
        expires_at=expires_at
    )
    
    _api_key_map[key] = api_key_info
    logger.info(f"Added API key: {name}")


def remove_api_key(key: str) -> None:
    """
    Remove an API key
    
    Args:
        key: API key to remove
    """
    global _api_key_map
    
    if key in _api_key_map:
        name = _api_key_map[key].name
        del _api_key_map[key]
        logger.info(f"Removed API key: {name}")


def get_api_key_info(key: str) -> Optional[APIKeyInfo]:
    """
    Get API key information
    
    Args:
        key: API key
        
    Returns:
        APIKeyInfo if found, None otherwise
    """
    return _api_key_map.get(key)


def list_api_keys() -> List[Dict[str, Any]]:
    """
    List all API keys (without exposing the actual keys)
    
    Returns:
        List of API key metadata
    """
    result = []
    
    for key, info in _api_key_map.items():
        result.append({
            'name': info.name,
            'permissions': list(info.permissions),
            'rate_limit': info.rate_limit,
            'expires_at': info.expires_at.isoformat() if info.expires_at else None,
            'key_preview': key[:8] + '...' + key[-4:] if len(key) > 12 else '****'
        })
    
    return result


def hash_value(value: str, salt: Optional[str] = None) -> str:
    """
    Hash a value using HMAC-SHA256
    
    Args:
        value: Value to hash
        salt: Optional salt
        
    Returns:
        Hexadecimal hash string
    """
    if salt is None:
        salt = _token_secret[:16] if _token_secret else secrets.token_hex(8)
    
    h = hmac.new(salt.encode(), value.encode(), hashlib.sha256)
    return h.hexdigest()


def verify_hash(value: str, hashed: str, salt: Optional[str] = None) -> bool:
    """
    Verify if a value matches a hash
    
    Args:
        value: Value to verify
        hashed: Hashed value to compare
        salt: Optional salt
        
    Returns:
        True if matches, False otherwise
    """
    computed = hash_value(value, salt)
    return hmac.compare_digest(computed, hashed)
