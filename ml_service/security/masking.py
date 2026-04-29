"""
Data masking module for sensitive information protection
敏感数据脱敏模块
"""

import json
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Pattern, Union

from ml_service.config import settings

SENSITIVE_FIELDS: set = set()

EMAIL_REGEX: Pattern = re.compile(
    r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}",
    re.IGNORECASE
)

PHONE_REGEX: Pattern = re.compile(
    r"(?:\+?86)?1[3-9]\d{9}",
    re.IGNORECASE
)

IP_REGEX: Pattern = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b",
    re.IGNORECASE
)

CREDIT_CARD_REGEX: Pattern = re.compile(
    r"\b(?:\d[ -]*?){13,16}\b",
    re.IGNORECASE
)

ID_CARD_REGEX: Pattern = re.compile(
    r"\b[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx]\b",
    re.IGNORECASE
)


def init_sensitive_fields(fields: List[str] = None) -> None:
    """
    Initialize sensitive fields list from configuration or provided list
    
    Args:
        fields: List of sensitive field names
    """
    global SENSITIVE_FIELDS
    
    if fields is None:
        fields = getattr(settings, 'PRIVACY_SENSITIVE_FIELDS', [
            'ip', 'ip_address', 'location', 'location_data',
            'phone', 'phone_number', 'mobile',
            'email', 'email_address',
            'password', 'pwd', 'token', 'api_key', 'api-key', 'apikey',
            'secret', 'private_key', 'public_key',
            'credit_card', 'card_number', 'cvv',
            'ssn', 'social_security', 'id_card', 'id_number',
            'address', 'full_address', 'zip_code', 'postal_code'
        ])
    
    SENSITIVE_FIELDS = set(field.lower() for field in fields)


def is_sensitive_field(field_name: str) -> bool:
    """
    Check if a field name is considered sensitive
    
    Args:
        field_name: Name of the field to check
        
    Returns:
        True if field is sensitive, False otherwise
    """
    return field_name.lower() in SENSITIVE_FIELDS


def mask_string(value: str, field_name: str = None) -> str:
    """
    Mask a string value, automatically detecting sensitive patterns
    
    Args:
        value: String to mask
        field_name: Optional field name for context
        
    Returns:
        Masked string
    """
    if not value or not isinstance(value, str):
        return value
    
    if not getattr(settings, 'PRIVACY_LOG_MASKING_ENABLED', True):
        return value
    
    if field_name and is_sensitive_field(field_name):
        return _mask_by_type(value, field_name)
    
    masked = value
    
    if EMAIL_REGEX.search(masked):
        masked = EMAIL_REGEX.sub(lambda m: mask_email(m.group()), masked)
    
    if PHONE_REGEX.search(masked):
        masked = PHONE_REGEX.sub(lambda m: mask_phone(m.group()), masked)
    
    if IP_REGEX.search(masked):
        masked = IP_REGEX.sub(lambda m: mask_ip(m.group()), masked)
    
    if CREDIT_CARD_REGEX.search(masked):
        masked = CREDIT_CARD_REGEX.sub(lambda m: mask_credit_card(m.group()), masked)
    
    return masked


def _mask_by_type(value: str, field_name: str) -> str:
    """
    Mask value based on field type
    
    Args:
        value: Value to mask
        field_name: Field name for type detection
        
    Returns:
        Masked value
    """
    field_lower = field_name.lower()
    
    if 'email' in field_lower:
        return mask_email(value)
    elif any(kw in field_lower for kw in ['phone', 'mobile']):
        return mask_phone(value)
    elif 'ip' in field_lower:
        return mask_ip(value)
    elif any(kw in field_lower for kw in ['credit', 'card']):
        return mask_credit_card(value)
    elif any(kw in field_lower for kw in ['password', 'token', 'secret', 'api_key']):
        return mask_password(value)
    elif any(kw in field_lower for kw in ['address', 'location']):
        return mask_address(value)
    elif any(kw in field_lower for kw in ['ssn', 'id_card', 'id_number']):
        return mask_id_card(value)
    else:
        return _mask_generic(value)


def mask_email(email: str) -> str:
    """
    Mask an email address
    
    Example: test@example.com -> tes***@example.com
    
    Args:
        email: Email address to mask
        
    Returns:
        Masked email address
    """
    if '@' not in email:
        return _mask_generic(email)
    
    parts = email.split('@')
    local = parts[0]
    domain = parts[1]
    
    if len(local) <= 3:
        return '***@' + domain
    
    prefix_len = getattr(settings, 'PRIVACY_LOG_MASKING_PRESERVE_PREFIX_LENGTH', 3)
    suffix_len = getattr(settings, 'PRIVACY_LOG_MASKING_PRESERVE_SUFFIX_LENGTH', 2)
    mask_char = getattr(settings, 'PRIVACY_LOG_MASKING_MASK_CHAR', '*')
    max_mask_len = getattr(settings, 'PRIVACY_LOG_MASKING_MAX_MASK_LENGTH', 20)
    
    if len(local) <= prefix_len + suffix_len:
        prefix_len = 1
        suffix_len = 1
    
    prefix = local[:prefix_len]
    suffix = local[len(local) - suffix_len:]
    mask_len = min(max_mask_len, len(local) - prefix_len - suffix_len)
    mask = mask_char * mask_len
    
    return prefix + mask + suffix + '@' + domain


def mask_phone(phone: str) -> str:
    """
    Mask a phone number
    
    Example: 13812345678 -> 138****5678
    
    Args:
        phone: Phone number to mask
        
    Returns:
        Masked phone number
    """
    digits = ''.join(c for c in phone if c.isdigit())
    
    if len(digits) < 7:
        return _mask_generic(phone)
    
    prefix_len = getattr(settings, 'PRIVACY_LOG_MASKING_PRESERVE_PREFIX_LENGTH', 3)
    suffix_len = getattr(settings, 'PRIVACY_LOG_MASKING_PRESERVE_SUFFIX_LENGTH', 4)
    mask_char = getattr(settings, 'PRIVACY_LOG_MASKING_MASK_CHAR', '*')
    
    if len(digits) == 11:
        return digits[:3] + mask_char * 4 + digits[7:]
    
    prefix = digits[:prefix_len]
    suffix = digits[len(digits) - suffix_len:]
    mask_len = min(8, len(digits) - prefix_len - suffix_len)
    mask = mask_char * mask_len
    
    return prefix + mask + suffix


def mask_ip(ip: str) -> str:
    """
    Mask an IP address
    
    Example: 192.168.1.100 -> 192.168.***.***
    
    Args:
        ip: IP address to mask
        
    Returns:
        Masked IP address
    """
    parts = ip.split('.')
    
    if len(parts) != 4:
        return _mask_generic(ip)
    
    mask_char = getattr(settings, 'PRIVACY_LOG_MASKING_MASK_CHAR', '*')
    
    return f"{parts[0]}.{parts[1]}.{mask_char * 3}.{mask_char * 3}"


def mask_credit_card(card: str) -> str:
    """
    Mask a credit card number
    
    Example: 4111-1111-1111-1111 -> 4111********1111
    
    Args:
        card: Credit card number to mask
        
    Returns:
        Masked credit card number
    """
    digits = ''.join(c for c in card if c.isdigit())
    
    if len(digits) < 13:
        return _mask_generic(card)
    
    mask_char = getattr(settings, 'PRIVACY_LOG_MASKING_MASK_CHAR', '*')
    
    if len(digits) >= 16:
        return digits[:4] + mask_char * 8 + digits[12:]
    
    prefix = digits[:4]
    suffix = digits[len(digits) - 4:]
    mask_len = min(10, len(digits) - 8)
    mask = mask_char * mask_len
    
    return prefix + mask + suffix


def mask_password(password: str) -> str:
    """
    Mask a password or token
    
    Args:
        password: Password to mask
        
    Returns:
        Masked password (always returns 8 asterisks)
    """
    mask_char = getattr(settings, 'PRIVACY_LOG_MASKING_MASK_CHAR', '*')
    return mask_char * 8


def mask_address(address: str) -> str:
    """
    Mask a physical address
    
    Args:
        address: Address to mask
        
    Returns:
        Masked address
    """
    if len(address) < 10:
        return _mask_generic(address)
    
    mask_char = getattr(settings, 'PRIVACY_LOG_MASKING_MASK_CHAR', '*')
    prefix_len = 6
    
    prefix = address[:prefix_len]
    suffix = address[-2:]
    mask_len = min(15, len(address) - prefix_len - 2)
    mask = mask_char * mask_len
    
    return prefix + mask + suffix


def mask_id_card(id_card: str) -> str:
    """
    Mask an ID card number
    
    Example: 110101199001011234 -> 110101********1234
    
    Args:
        id_card: ID card number to mask
        
    Returns:
        Masked ID card number
    """
    digits = ''.join(c for c in id_card if c.isdigit() or c.upper() == 'X')
    
    if len(digits) < 15:
        return _mask_generic(id_card)
    
    mask_char = getattr(settings, 'PRIVACY_LOG_MASKING_MASK_CHAR', '*')
    
    if len(digits) == 18:
        return digits[:6] + mask_char * 8 + digits[14:]
    
    prefix = digits[:6]
    suffix = digits[len(digits) - 4:]
    mask_len = min(10, len(digits) - 10)
    mask = mask_char * mask_len
    
    return prefix + mask + suffix


def _mask_generic(value: str) -> str:
    """
    Generic mask function for any string
    
    Args:
        value: String to mask
        
    Returns:
        Masked string
    """
    if len(value) == 0:
        return value
    
    prefix_len = getattr(settings, 'PRIVACY_LOG_MASKING_PRESERVE_PREFIX_LENGTH', 3)
    suffix_len = getattr(settings, 'PRIVACY_LOG_MASKING_PRESERVE_SUFFIX_LENGTH', 2)
    mask_char = getattr(settings, 'PRIVACY_LOG_MASKING_MASK_CHAR', '*')
    max_mask_len = getattr(settings, 'PRIVACY_LOG_MASKING_MAX_MASK_LENGTH', 20)
    
    if len(value) <= prefix_len + suffix_len:
        return mask_char * len(value)
    
    prefix = value[:prefix_len]
    suffix = value[len(value) - suffix_len:]
    mask_len = min(max_mask_len, len(value) - prefix_len - suffix_len)
    mask = mask_char * mask_len
    
    return prefix + mask + suffix


def mask_dict(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Mask all sensitive values in a dictionary
    
    Args:
        data: Dictionary to mask
        
    Returns:
        Dictionary with sensitive values masked
    """
    if not data:
        return data
    
    if not getattr(settings, 'PRIVACY_LOG_MASKING_ENABLED', True):
        return data
    
    result = {}
    
    for key, value in data.items():
        result[key] = _mask_value(value, key)
    
    return result


def _mask_value(value: Any, field_name: str) -> Any:
    """
    Mask a single value
    
    Args:
        value: Value to mask
        field_name: Field name for context
        
    Returns:
        Masked value
    """
    if value is None:
        return None
    
    if isinstance(value, str):
        return mask_string(value, field_name)
    elif isinstance(value, dict):
        return mask_dict(value)
    elif isinstance(value, list):
        return [_mask_value(item, field_name) for item in value]
    elif isinstance(value, tuple):
        return tuple(_mask_value(item, field_name) for item in value)
    else:
        try:
            json_str = json.dumps(value)
            masked = mask_json(json_str)
            return json.loads(masked)
        except (TypeError, json.JSONDecodeError):
            return value


def mask_json(json_str: str) -> str:
    """
    Mask sensitive values in a JSON string
    
    Args:
        json_str: JSON string to mask
        
    Returns:
        JSON string with sensitive values masked
    """
    if not json_str:
        return json_str
    
    if not getattr(settings, 'PRIVACY_LOG_MASKING_ENABLED', True):
        return json_str
    
    try:
        data = json.loads(json_str)
        masked = mask_dict(data)
        return json.dumps(masked, ensure_ascii=False)
    except json.JSONDecodeError:
        return mask_string(json_str)


def mask_url_query(query: str) -> str:
    """
    Mask sensitive query parameters in a URL query string
    
    Args:
        query: URL query string
        
    Returns:
        Query string with sensitive parameters masked
    """
    if not query:
        return query
    
    if not getattr(settings, 'PRIVACY_LOG_MASKING_ENABLED', True):
        return query
    
    from urllib.parse import parse_qs, urlencode
    
    params = parse_qs(query, keep_blank_values=True)
    masked_params = {}
    
    for key, values in params.items():
        if is_sensitive_field(key):
            masked_params[key] = [mask_string(v, key) for v in values]
        else:
            masked_params[key] = values
    
    return urlencode(masked_params, doseq=True)


def mask_headers(headers: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """
    Mask sensitive HTTP headers
    
    Args:
        headers: HTTP headers dictionary
        
    Returns:
        Headers with sensitive values masked
    """
    if not headers:
        return headers
    
    if not getattr(settings, 'PRIVACY_LOG_MASKING_ENABLED', True):
        return headers
    
    sensitive_headers = {
        'authorization',
        'proxy-authorization',
        'x-api-key',
        'cookie',
        'set-cookie',
        'x-auth-token',
        'x-access-token'
    }
    
    result = {}
    
    for key, values in headers.items():
        key_lower = key.lower()
        
        if key_lower in sensitive_headers or is_sensitive_field(key_lower):
            if key_lower in ['cookie', 'set-cookie']:
                result[key] = [_mask_cookie(v) for v in values]
            else:
                result[key] = [mask_password(v) for v in values]
        else:
            result[key] = values
    
    return result


def _mask_cookie(cookie: str) -> str:
    """
    Mask values in a cookie string
    
    Args:
        cookie: Cookie string
        
    Returns:
        Cookie with values masked
    """
    mask_char = getattr(settings, 'PRIVACY_LOG_MASKING_MASK_CHAR', '*')
    parts = cookie.split(';')
    masked_parts = []
    
    for part in parts:
        part = part.strip()
        if '=' in part:
            key, value = part.split('=', 1)
            masked_parts.append(f"{key.strip()}={mask_char * 8}")
        else:
            masked_parts.append(part)
    
    return '; '.join(masked_parts)
