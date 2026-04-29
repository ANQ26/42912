"""
敏感数据脱敏模块
对 IP、位置、手机号、邮箱等敏感数据进行脱敏处理
禁止在日志中打印隐私信息
"""

import hashlib
import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from functools import wraps
from typing import Any, Callable, Dict, List, Optional, Pattern, Union

from ml_service.logger import logger


class SensitiveDataType(Enum):
    IP_ADDRESS = "ip_address"
    EMAIL = "email"
    PHONE = "phone"
    ID_CARD = "id_card"
    NAME = "name"
    LOCATION = "location"
    USER_ID = "user_id"
    SESSION_ID = "session_id"
    COOKIE = "cookie"
    TOKEN = "token"
    API_KEY = "api_key"
    PASSWORD = "password"
    CREDIT_CARD = "credit_card"
    BANK_ACCOUNT = "bank_account"
    ADDRESS = "address"


@dataclass
class MaskRule:
    data_type: SensitiveDataType
    pattern: Pattern
    mask_function: Callable
    enabled: bool = True


class BaseMasker(ABC):
    @abstractmethod
    def mask(self, value: Any) -> Any:
        pass
    
    @abstractmethod
    def should_mask(self, key: str, value: Any) -> bool:
        pass


class IPAddressMasker(BaseMasker):
    IPV4_PATTERN = re.compile(
        r'\b(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}'
        r'(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b'
    )
    
    IPV6_PATTERN = re.compile(
        r'\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b|'
        r'\b(?:[0-9a-fA-F]{1,4}:){1,7}:'
        r'(?::[0-9a-fA-F]{1,4}){1,7}\b|'
        r'\b::(?:[0-9a-fA-F]{1,4}:){0,5}[0-9a-fA-F]{1,4}\b'
    )
    
    def __init__(self, preserve_prefix: int = 2, hash_suffix: bool = True):
        self.preserve_prefix = preserve_prefix
        self.hash_suffix = hash_suffix
        self._hash_cache: Dict[str, str] = {}
    
    def mask(self, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        
        result = value
        
        result = self.IPV4_PATTERN.sub(self._mask_ipv4_match, result)
        result = self.IPV6_PATTERN.sub(self._mask_ipv6_match, result)
        
        return result
    
    def _mask_ipv4_match(self, match: re.Match) -> str:
        ip = match.group(0)
        octets = ip.split('.')
        
        if len(octets) >= self.preserve_prefix:
            prefix = '.'.join(octets[:self.preserve_prefix])
            suffix = '.'.join(octets[self.preserve_prefix:])
            
            if self.hash_suffix:
                hashed = self._hash_value(suffix)
                return f"{prefix}.***.{hashed[:4]}"
            else:
                return f"{prefix}.***.***"
        
        return "***.***.***.***"
    
    def _mask_ipv6_match(self, match: re.Match) -> str:
        ip = match.group(0)
        prefix_length = 4
        
        if '::' in ip:
            parts = ip.split('::')
            if parts[0]:
                prefix_parts = parts[0].split(':')
                prefix = ':'.join(prefix_parts[:min(prefix_length, len(prefix_parts))])
                return f"{prefix}:****:****:****:****"
            return "****:****:****:****:****:****:****:****"
        
        parts = ip.split(':')
        if len(parts) >= prefix_length:
            prefix = ':'.join(parts[:prefix_length])
            return f"{prefix}:****:****:****:****"
        
        return "****:****:****:****:****:****:****:****"
    
    def _hash_value(self, value: str) -> str:
        if value not in self._hash_cache:
            self._hash_cache[value] = hashlib.sha256(
                value.encode('utf-8')
            ).hexdigest()[:8]
        return self._hash_cache[value]
    
    def should_mask(self, key: str, value: Any) -> bool:
        if not isinstance(value, str):
            return False
        
        sensitive_keys = ['ip', 'ip_address', 'client_ip', 'remote_ip', 'x_forwarded_for', 'x_real_ip']
        if key.lower() in sensitive_keys:
            return True
        
        if self.IPV4_PATTERN.match(value) or self.IPV6_PATTERN.match(value):
            return True
        
        return False


class EmailMasker(BaseMasker):
    EMAIL_PATTERN = re.compile(
        r'\b([a-zA-Z0-9._%+-]+)@([a-zA-Z0-9.-]+\.[a-zA-Z]{2,})\b'
    )
    
    def __init__(self, preserve_local_length: int = 2, preserve_domain: bool = True):
        self.preserve_local_length = preserve_local_length
        self.preserve_domain = preserve_domain
    
    def mask(self, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        
        return self.EMAIL_PATTERN.sub(self._mask_email_match, value)
    
    def _mask_email_match(self, match: re.Match) -> str:
        local_part = match.group(1)
        domain_part = match.group(2)
        
        if len(local_part) <= self.preserve_local_length:
            masked_local = '***'
        else:
            prefix = local_part[:self.preserve_local_length]
            masked_local = f"{prefix}***"
        
        if self.preserve_domain:
            return f"{masked_local}@{domain_part}"
        else:
            return f"{masked_local}@***.***"
    
    def should_mask(self, key: str, value: Any) -> bool:
        if not isinstance(value, str):
            return False
        
        sensitive_keys = ['email', 'mail', 'email_address', 'user_email']
        if key.lower() in sensitive_keys:
            return True
        
        if self.EMAIL_PATTERN.match(value):
            return True
        
        return False


class PhoneMasker(BaseMasker):
    PHONE_PATTERNS = [
        re.compile(r'\b(?:\+?86)?(1[3-9]\d{9})\b'),
        re.compile(r'\b(\d{3})[-.\s]?(\d{4})[-.\s]?(\d{4})\b'),
        re.compile(r'\b(\d{2,4})[-.\s]?(\d{6,8})\b'),
    ]
    
    def __init__(self, preserve_prefix: int = 3, preserve_suffix: int = 4):
        self.preserve_prefix = preserve_prefix
        self.preserve_suffix = preserve_suffix
    
    def mask(self, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        
        result = value
        
        for pattern in self.PHONE_PATTERNS:
            result = pattern.sub(self._mask_phone_match, result)
        
        return result
    
    def _mask_phone_match(self, match: re.Match) -> str:
        phone = ''.join(match.groups())
        
        if len(phone) < 10:
            return '***'
        
        prefix = phone[:self.preserve_prefix]
        suffix = phone[-self.preserve_suffix:]
        middle_length = len(phone) - self.preserve_prefix - self.preserve_suffix
        
        return f"{prefix}{'*' * middle_length}{suffix}"
    
    def should_mask(self, key: str, value: Any) -> bool:
        if not isinstance(value, str):
            return False
        
        sensitive_keys = ['phone', 'mobile', 'tel', 'telephone', 'cell_phone', 'phone_number']
        if key.lower() in sensitive_keys:
            return True
        
        digits_only = re.sub(r'[+-.\s()]', '', value)
        if len(digits_only) >= 10 and len(digits_only) <= 15:
            return True
        
        return False


class IDCardMasker(BaseMasker):
    ID_CARD_PATTERN = re.compile(
        r'\b([1-9]\d{5})(19|20)\d{2}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])(\d{3})([0-9Xx])\b'
    )
    
    def __init__(self, preserve_prefix: int = 6, preserve_suffix: int = 4):
        self.preserve_prefix = preserve_prefix
        self.preserve_suffix = preserve_suffix
    
    def mask(self, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        
        return self.ID_CARD_PATTERN.sub(self._mask_id_match, value)
    
    def _mask_id_match(self, match: re.Match) -> str:
        id_num = match.group(0)
        
        if len(id_num) != 18:
            return '***'
        
        prefix = id_num[:self.preserve_prefix]
        suffix = id_num[-self.preserve_suffix:]
        middle = '*' * (18 - self.preserve_prefix - self.preserve_suffix)
        
        return f"{prefix}{middle}{suffix}"
    
    def should_mask(self, key: str, value: Any) -> bool:
        if not isinstance(value, str):
            return False
        
        sensitive_keys = ['id_card', 'id_number', 'identity', 'id_no', 'citizen_id']
        if key.lower() in sensitive_keys:
            return True
        
        if len(value) == 18 and self.ID_CARD_PATTERN.match(value):
            return True
        
        return False


class BankCardMasker(BaseMasker):
    BANK_CARD_PATTERN = re.compile(
        r'\b(\d{4})\s?(\d{4})\s?(\d{4})\s?(\d{4,7})\b'
    )
    
    def __init__(self, preserve_prefix: int = 4, preserve_suffix: int = 4):
        self.preserve_prefix = preserve_prefix
        self.preserve_suffix = preserve_suffix
    
    def mask(self, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        
        return self.BANK_CARD_PATTERN.sub(self._mask_card_match, value)
    
    def _mask_card_match(self, match: re.Match) -> str:
        card_num = ''.join(match.groups())
        
        if len(card_num) < 13:
            return '****'
        
        prefix = card_num[:self.preserve_prefix]
        suffix = card_num[-self.preserve_suffix:]
        
        return f"{prefix} **** **** {suffix}"
    
    def should_mask(self, key: str, value: Any) -> bool:
        if not isinstance(value, str):
            return False
        
        sensitive_keys = ['bank_card', 'card_number', 'credit_card', 'debit_card', 'card_no']
        if key.lower() in sensitive_keys:
            return True
        
        digits_only = re.sub(r'[\s-]', '', value)
        if len(digits_only) >= 13 and len(digits_only) <= 19:
            return True
        
        return False


class TokenMasker(BaseMasker):
    TOKEN_PATTERNS = [
        re.compile(r'\b(eyJ[a-zA-Z0-9_-]+\.[a-zA-Z0-9_-]+\.[a-zA-Z0-9_-]+)\b'),
        re.compile(r'\b(sk-[a-zA-Z0-9]{48})\b'),
        re.compile(r'\b(api_key|apikey|secret)[=:]\s*([a-zA-Z0-9_-]{16,})\b', re.IGNORECASE),
    ]
    
    def __init__(self, mask_char: str = '*', visible_length: int = 4):
        self.mask_char = mask_char
        self.visible_length = visible_length
    
    def mask(self, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        
        result = value
        
        for pattern in self.TOKEN_PATTERNS:
            result = pattern.sub(self._mask_token_match, result)
        
        return result
    
    def _mask_token_match(self, match: re.Match) -> str:
        token = match.group(1) if len(match.groups()) > 0 else match.group(0)
        
        if len(token) <= self.visible_length * 2:
            return self.mask_char * len(token)
        
        prefix = token[:self.visible_length]
        suffix = token[-self.visible_length:]
        
        return f"{prefix}{self.mask_char * (len(token) - self.visible_length * 2)}{suffix}"
    
    def should_mask(self, key: str, value: Any) -> bool:
        if not isinstance(value, str):
            return False
        
        sensitive_keys = [
            'token', 'access_token', 'refresh_token', 'api_key', 'api_key',
            'secret', 'secret_key', 'password', 'pwd', 'credential',
            'authorization', 'auth_token', 'jwt', 'bearer'
        ]
        
        key_lower = key.lower()
        for sk in sensitive_keys:
            if sk in key_lower:
                return True
        
        for pattern in self.TOKEN_PATTERNS:
            if pattern.match(value):
                return True
        
        return False


class LocationMasker(BaseMasker):
    LOCATION_KEYS = [
        'location', 'address', 'gps', 'coordinate', 'lat', 'lng',
        'latitude', 'longitude', 'geo', 'geolocation', 'city',
        'district', 'province', 'region', 'country', 'zip', 'postal'
    ]
    
    COORDINATE_PATTERN = re.compile(
        r'([+-]?\d{1,3}\.\d{6,})[,\s]+([+-]?\d{1,3}\.\d{6,})'
    )
    
    def __init__(self, precision: int = 2):
        self.precision = precision
    
    def mask(self, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        
        result = self.COORDINATE_PATTERN.sub(self._mask_coordinate_match, value)
        
        return result
    
    def _mask_coordinate_match(self, match: re.Match) -> str:
        lat = match.group(1)
        lng = match.group(2)
        
        def mask_coord(coord: str) -> str:
            if '.' in coord:
                integer_part, decimal_part = coord.split('.')
                masked_decimal = decimal_part[:self.precision] + '*' * (len(decimal_part) - self.precision)
                return f"{integer_part}.{masked_decimal}"
            return "***.******"
        
        return f"{mask_coord(lat)}, {mask_coord(lng)}"
    
    def should_mask(self, key: str, value: Any) -> bool:
        if not isinstance(value, str):
            return False
        
        key_lower = key.lower()
        for lk in self.LOCATION_KEYS:
            if lk in key_lower:
                return True
        
        if self.COORDINATE_PATTERN.match(value):
            return True
        
        return False


class SensitiveDataMasker:
    def __init__(self):
        self.maskers: List[BaseMasker] = [
            IPAddressMasker(),
            EmailMasker(),
            PhoneMasker(),
            IDCardMasker(),
            BankCardMasker(),
            TokenMasker(),
            LocationMasker(),
        ]
        
        self._enabled = True
        self._mask_logs = True
        self._mask_api_responses = False
        
        self._custom_patterns: Dict[str, Pattern] = {}
        
        logger.info("Sensitive data masker initialized")
    
    def enable(self):
        self._enabled = True
        logger.info("Sensitive data masking enabled")
    
    def disable(self):
        self._enabled = False
        logger.warning("Sensitive data masking disabled")
    
    def mask(self, value: Any, key: Optional[str] = None) -> Any:
        if not self._enabled:
            return value
        
        if value is None:
            return None
        
        if isinstance(value, dict):
            return {k: self.mask(v, k) for k, v in value.items()}
        
        if isinstance(value, list):
            return [self.mask(item, key) for item in value]
        
        if isinstance(value, tuple):
            return tuple(self.mask(item, key) for item in value)
        
        if not isinstance(value, str):
            return value
        
        result = value
        for masker in self.maskers:
            if key and masker.should_mask(key, result):
                result = masker.mask(result)
            else:
                result = masker.mask(result)
        
        return result
    
    def mask_log_message(self, message: str, *args, **kwargs) -> str:
        if not self._mask_logs:
            return message
        
        masked_message = self.mask(message)
        
        masked_args = tuple(self.mask(arg) for arg in args)
        
        masked_kwargs = {k: self.mask(v, k) for k, v in kwargs.items()}
        
        try:
            if masked_args or masked_kwargs:
                return masked_message % masked_args
        except (TypeError, ValueError):
            pass
        
        return masked_message
    
    def add_custom_pattern(self, name: str, pattern: str, mask_function: Optional[Callable] = None):
        compiled_pattern = re.compile(pattern)
        self._custom_patterns[name] = compiled_pattern
        
        if mask_function:
            class CustomMasker(BaseMasker):
                def mask(self, value: Any) -> Any:
                    if not isinstance(value, str):
                        return value
                    return compiled_pattern.sub(
                        lambda m: mask_function(m.group(0)) if mask_function else '***',
                        value
                    )
                
                def should_mask(self, key: str, value: Any) -> bool:
                    if not isinstance(value, str):
                        return False
                    return bool(compiled_pattern.search(value))
            
            self.maskers.append(CustomMasker())
        
        logger.info(f"Added custom masking pattern: {name}")


data_masker = SensitiveDataMasker()


def mask_sensitive_data(func: Callable) -> Callable:
    @wraps(func)
    def wrapper(*args, **kwargs):
        masked_args = tuple(data_masker.mask(arg) for arg in args)
        masked_kwargs = {k: data_masker.mask(v, k) for k, v in kwargs.items()}
        
        return func(*masked_args, **masked_kwargs)
    
    return wrapper


def safe_log(level: str, message: str, *args, **kwargs):
    from ml_service.logger import logger as ml_logger
    
    masked_message = data_masker.mask_log_message(message, *args, **kwargs)
    
    log_method = getattr(ml_logger, level.lower(), ml_logger.info)
    log_method(masked_message)
