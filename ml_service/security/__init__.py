"""
Security module for ML Service
提供数据脱敏、鉴权、限流、熔断等安全功能
"""

from .masking import (
    mask_string,
    mask_email,
    mask_phone,
    mask_ip,
    mask_credit_card,
    mask_password,
    mask_address,
    mask_id_card,
    mask_json,
    mask_dict,
    mask_url_query,
    mask_headers,
    is_sensitive_field,
    init_sensitive_fields
)

from .auth import (
    validate_api_key,
    generate_token,
    validate_token,
    check_permission,
    init_auth
)

from .rate_limit import (
    check_rate_limit,
    check_ip_rate_limit,
    check_api_key_rate_limit,
    check_user_rate_limit,
    init_rate_limiter,
    stop_rate_limiter
)

from .circuit_breaker import (
    execute_with_circuit_breaker,
    retry_with_config,
    get_default_retry_config,
    init_circuit_breaker
)

__all__ = [
    "mask_string",
    "mask_email",
    "mask_phone",
    "mask_ip",
    "mask_credit_card",
    "mask_password",
    "mask_address",
    "mask_id_card",
    "mask_json",
    "mask_dict",
    "mask_url_query",
    "mask_headers",
    "is_sensitive_field",
    "init_sensitive_fields",
    "validate_api_key",
    "generate_token",
    "validate_token",
    "check_permission",
    "init_auth",
    "check_rate_limit",
    "check_ip_rate_limit",
    "check_api_key_rate_limit",
    "check_user_rate_limit",
    "init_rate_limiter",
    "stop_rate_limiter",
    "execute_with_circuit_breaker",
    "retry_with_config",
    "get_default_retry_config",
    "init_circuit_breaker"
]
