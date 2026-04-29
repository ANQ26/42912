package security

import (
	"encoding/json"
	"fmt"
	"kg-recsys/config"
	"net/url"
	"regexp"
	"strings"
)

var (
	sensitiveFieldMap map[string]bool
	emailRegex        *regexp.Regexp
	phoneRegex        *regexp.Regexp
	ipRegex           *regexp.Regexp
	creditCardRegex   *regexp.Regexp
)

func init() {
	sensitiveFieldMap = make(map[string]bool)
	emailRegex = regexp.MustCompile(`(?i)[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}`)
	phoneRegex = regexp.MustCompile(`(?i)(?:\+?86)?1[3-9]\d{9}`)
	ipRegex = regexp.MustCompile(`(?i)\b(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b`)
	creditCardRegex = regexp.MustCompile(`(?i)\b(?:\d[ -]*?){13,16}\b`)
}

func InitSensitiveFields(fields []string) {
	for _, field := range fields {
		sensitiveFieldMap[strings.ToLower(field)] = true
	}
}

func IsSensitiveField(fieldName string) bool {
	return sensitiveFieldMap[strings.ToLower(fieldName)]
}

func MaskString(value string, fieldName ...string) string {
	if value == "" {
		return value
	}

	if !config.AppConfig.Privacy.LogMasking.Enabled {
		return value
	}

	if len(fieldName) > 0 && IsSensitiveField(fieldName[0]) {
		return maskByType(value, fieldName[0])
	}

	masked := value
	masked = emailRegex.ReplaceAllStringFunc(masked, func(m string) string {
		return maskEmail(m)
	})
	masked = phoneRegex.ReplaceAllStringFunc(masked, func(m string) string {
		return maskPhone(m)
	})
	masked = ipRegex.ReplaceAllStringFunc(masked, func(m string) string {
		return maskIP(m)
	})
	masked = creditCardRegex.ReplaceAllStringFunc(masked, func(m string) string {
		return maskCreditCard(m)
	})

	return masked
}

func maskByType(value string, fieldName string) string {
	fieldLower := strings.ToLower(fieldName)

	switch {
	case strings.Contains(fieldLower, "email"):
		return maskEmail(value)
	case strings.Contains(fieldLower, "phone") || strings.Contains(fieldLower, "mobile"):
		return maskPhone(value)
	case strings.Contains(fieldLower, "ip"):
		return maskIP(value)
	case strings.Contains(fieldLower, "credit") || strings.Contains(fieldLower, "card"):
		return maskCreditCard(value)
	case strings.Contains(fieldLower, "password") || strings.Contains(fieldLower, "token") ||
		strings.Contains(fieldLower, "secret") || strings.Contains(fieldLower, "api_key"):
		return maskPassword(value)
	case strings.Contains(fieldLower, "address") || strings.Contains(fieldLower, "location"):
		return maskAddress(value)
	case strings.Contains(fieldLower, "ssn") || strings.Contains(fieldLower, "id_card") ||
		strings.Contains(fieldLower, "id_number"):
		return maskIDCard(value)
	default:
		return maskGeneric(value)
	}
}

func maskEmail(email string) string {
	parts := strings.Split(email, "@")
	if len(parts) != 2 {
		return maskGeneric(email)
	}

	local := parts[0]
	domain := parts[1]

	if len(local) <= 3 {
		return "***@" + domain
	}

	prefixLen := config.AppConfig.Privacy.LogMasking.PreservePrefixLength
	suffixLen := config.AppConfig.Privacy.LogMasking.PreserveSuffixLength

	if len(local) <= prefixLen+suffixLen {
		prefixLen = 1
		suffixLen = 1
	}

	prefix := local[:prefixLen]
	suffix := local[len(local)-suffixLen:]
	maskLen := min(config.AppConfig.Privacy.LogMasking.MaxMaskLength, len(local)-prefixLen-suffixLen)
	mask := strings.Repeat(config.AppConfig.Privacy.LogMasking.MaskChar, maskLen)

	return prefix + mask + suffix + "@" + domain
}

func maskPhone(phone string) string {
	digits := strings.Map(func(r rune) rune {
		if r >= '0' && r <= '9' {
			return r
		}
		return -1
	}, phone)

	if len(digits) < 7 {
		return maskGeneric(phone)
	}

	prefixLen := config.AppConfig.Privacy.LogMasking.PreservePrefixLength
	suffixLen := config.AppConfig.Privacy.LogMasking.PreserveSuffixLength

	if len(digits) == 11 {
		prefix := digits[:3]
		suffix := digits[7:]
		mask := strings.Repeat(config.AppConfig.Privacy.LogMasking.MaskChar, 4)
		return prefix + mask + suffix
	}

	prefix := digits[:prefixLen]
	suffix := digits[len(digits)-suffixLen:]
	maskLen := min(config.AppConfig.Privacy.LogMasking.MaxMaskLength, len(digits)-prefixLen-suffixLen)
	mask := strings.Repeat(config.AppConfig.Privacy.LogMasking.MaskChar, maskLen)

	return prefix + mask + suffix
}

func maskIP(ip string) string {
	parts := strings.Split(ip, ".")
	if len(parts) != 4 {
		return maskGeneric(ip)
	}

	return parts[0] + "." + parts[1] + "." +
		strings.Repeat(config.AppConfig.Privacy.LogMasking.MaskChar, 3) + "." +
		strings.Repeat(config.AppConfig.Privacy.LogMasking.MaskChar, 3)
}

func maskCreditCard(card string) string {
	digits := strings.Map(func(r rune) rune {
		if r >= '0' && r <= '9' {
			return r
		}
		return -1
	}, card)

	if len(digits) < 13 {
		return maskGeneric(card)
	}

	prefixLen := 4
	suffixLen := 4

	if len(digits) <= prefixLen+suffixLen {
		return strings.Repeat(config.AppConfig.Privacy.LogMasking.MaskChar, len(digits))
	}

	prefix := digits[:prefixLen]
	suffix := digits[len(digits)-suffixLen:]
	maskLen := min(config.AppConfig.Privacy.LogMasking.MaxMaskLength, len(digits)-prefixLen-suffixLen)
	mask := strings.Repeat(config.AppConfig.Privacy.LogMasking.MaskChar, maskLen)

	return prefix + mask + suffix
}

func maskPassword(password string) string {
	return strings.Repeat(config.AppConfig.Privacy.LogMasking.MaskChar, 8)
}

func maskAddress(address string) string {
	if len(address) < 10 {
		return maskGeneric(address)
	}

	prefixLen := 6
	if len(address) <= prefixLen+4 {
		prefixLen = 2
	}

	prefix := address[:prefixLen]
	suffix := address[len(address)-2:]
	maskLen := min(config.AppConfig.Privacy.LogMasking.MaxMaskLength, len(address)-prefixLen-2)
	mask := strings.Repeat(config.AppConfig.Privacy.LogMasking.MaskChar, maskLen)

	return prefix + mask + suffix
}

func maskIDCard(id string) string {
	digits := strings.Map(func(r rune) rune {
		if r >= '0' && r <= '9' || r == 'X' || r == 'x' {
			return r
		}
		return -1
	}, id)

	if len(digits) < 15 {
		return maskGeneric(id)
	}

	prefixLen := 6
	suffixLen := 4

	if len(digits) == 18 {
		prefix := digits[:prefixLen]
		suffix := digits[14:]
		mask := strings.Repeat(config.AppConfig.Privacy.LogMasking.MaskChar, 8)
		return prefix + mask + suffix
	}

	prefix := digits[:prefixLen]
	suffix := digits[len(digits)-suffixLen:]
	maskLen := min(config.AppConfig.Privacy.LogMasking.MaxMaskLength, len(digits)-prefixLen-suffixLen)
	mask := strings.Repeat(config.AppConfig.Privacy.LogMasking.MaskChar, maskLen)

	return prefix + mask + suffix
}

func maskGeneric(value string) string {
	if len(value) == 0 {
		return value
	}

	prefixLen := config.AppConfig.Privacy.LogMasking.PreservePrefixLength
	suffixLen := config.AppConfig.Privacy.LogMasking.PreserveSuffixLength

	if len(value) <= prefixLen+suffixLen {
		return strings.Repeat(config.AppConfig.Privacy.LogMasking.MaskChar, len(value))
	}

	prefix := value[:prefixLen]
	suffix := value[len(value)-suffixLen:]
	maskLen := min(config.AppConfig.Privacy.LogMasking.MaxMaskLength, len(value)-prefixLen-suffixLen)
	mask := strings.Repeat(config.AppConfig.Privacy.LogMasking.MaskChar, maskLen)

	return prefix + mask + suffix
}

func MaskMap(data map[string]interface{}) map[string]interface{} {
	if !config.AppConfig.Privacy.LogMasking.Enabled {
		return data
	}

	result := make(map[string]interface{})
	for key, value := range data {
		result[key] = maskValue(value, key)
	}
	return result
}

func MaskStruct(data interface{}) interface{} {
	if !config.AppConfig.Privacy.LogMasking.Enabled {
		return data
	}

	jsonBytes, err := json.Marshal(data)
	if err != nil {
		return data
	}

	var result map[string]interface{}
	if err := json.Unmarshal(jsonBytes, &result); err != nil {
		return data
	}

	return MaskMap(result)
}

func maskValue(value interface{}, fieldName string) interface{} {
	switch v := value.(type) {
	case string:
		return MaskString(v, fieldName)
	case map[string]interface{}:
		return MaskMap(v)
	case []interface{}:
		result := make([]interface{}, len(v))
		for i, item := range v {
			result[i] = maskValue(item, fieldName)
		}
		return result
	default:
		return value
	}
}

func MaskURLValues(values url.Values) url.Values {
	if !config.AppConfig.Privacy.LogMasking.Enabled {
		return values
	}

	result := make(url.Values)
	for key, vals := range values {
		maskedVals := make([]string, len(vals))
		for i, val := range vals {
			maskedVals[i] = MaskString(val, key)
		}
		result[key] = maskedVals
	}
	return result
}

func MaskURLQueryString(query string) string {
	if !config.AppConfig.Privacy.LogMasking.Enabled {
		return query
	}

	values, err := url.ParseQuery(query)
	if err != nil {
		return query
	}

	masked := MaskURLValues(values)
	return masked.Encode()
}

func MaskJSONString(jsonStr string) string {
	if !config.AppConfig.Privacy.LogMasking.Enabled {
		return jsonStr
	}

	var data map[string]interface{}
	if err := json.Unmarshal([]byte(jsonStr), &data); err != nil {
		return MaskString(jsonStr)
	}

	masked := MaskMap(data)
	maskedBytes, err := json.Marshal(masked)
	if err != nil {
		return MaskString(jsonStr)
	}

	return string(maskedBytes)
}

func MaskHeaders(headers map[string][]string) map[string][]string {
	if !config.AppConfig.Privacy.LogMasking.Enabled {
		return headers
	}

	sensitiveHeaders := map[string]bool{
		"authorization":  true,
		"proxy-authorization": true,
		"x-api-key":      true,
		"cookie":         true,
		"set-cookie":     true,
		"x-auth-token":   true,
		"x-access-token": true,
	}

	result := make(map[string][]string)
	for key, vals := range headers {
		keyLower := strings.ToLower(key)
		if sensitiveHeaders[keyLower] || IsSensitiveField(keyLower) {
			maskedVals := make([]string, len(vals))
			for i, val := range vals {
				if keyLower == "cookie" || keyLower == "set-cookie" {
					maskedVals[i] = maskCookie(val)
				} else {
					maskedVals[i] = maskPassword(val)
				}
			}
			result[key] = maskedVals
		} else {
			result[key] = vals
		}
	}
	return result
}

func maskCookie(cookie string) string {
	parts := strings.Split(cookie, ";")
	maskedParts := make([]string, len(parts))

	for i, part := range parts {
		part = strings.TrimSpace(part)
		if strings.Contains(part, "=") {
			kv := strings.SplitN(part, "=", 2)
			key := strings.TrimSpace(kv[0])
			if len(kv) == 2 {
				maskedParts[i] = key + "=" + maskPassword(kv[1])
			} else {
				maskedParts[i] = key
			}
		} else {
			maskedParts[i] = part
		}
	}

	return strings.Join(maskedParts, "; ")
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func Sprintf(format string, a ...interface{}) string {
	maskedArgs := make([]interface{}, len(a))
	for i, arg := range a {
		switch v := arg.(type) {
		case string:
			maskedArgs[i] = MaskString(v)
		case map[string]interface{}:
			maskedArgs[i] = MaskMap(v)
		default:
			maskedArgs[i] = MaskString(fmt.Sprintf("%v", v))
		}
	}
	return fmt.Sprintf(format, maskedArgs...)
}
