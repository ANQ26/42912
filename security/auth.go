package security

import (
	"errors"
	"fmt"
	"kg-recsys/config"
	"strings"
	"sync"
	"time"

	"github.com/golang-jwt/jwt/v5"
)

type APIKeyInfo struct {
	Key         string
	Name        string
	Permissions map[string]bool
	RateLimit   int
	ExpiresAt   time.Time
}

type TokenClaims struct {
	UserID      string   `json:"user_id"`
	Username    string   `json:"username"`
	Permissions []string `json:"permissions"`
	jwt.RegisteredClaims
}

var (
	apiKeyMap    map[string]*APIKeyInfo
	apiKeyMutex  sync.RWMutex
	tokenSecret  []byte
)

func InitAuth() {
	apiKeyMap = make(map[string]*APIKeyInfo)
	tokenSecret = []byte(config.AppConfig.Security.TokenSecret)

	for _, keyConfig := range config.AppConfig.Security.APIKeys {
		expiresAt, err := time.Parse(time.RFC3339, keyConfig.ExpiresAt)
		if err != nil {
			expiresAt = time.Now().Add(24 * time.Hour * 365)
		}

		permissions := make(map[string]bool)
		for _, perm := range keyConfig.Permissions {
			permissions[perm] = true
		}

		apiKeyMap[keyConfig.Key] = &APIKeyInfo{
			Key:         keyConfig.Key,
			Name:        keyConfig.Name,
			Permissions: permissions,
			RateLimit:   keyConfig.RateLimit,
			ExpiresAt:   expiresAt,
		}
	}
}

func ValidateAPIKey(apiKey string) (*APIKeyInfo, error) {
	if !config.AppConfig.Security.RequireAPIKey {
		return &APIKeyInfo{
			Key:         "bypass",
			Name:        "bypass",
			Permissions: map[string]bool{"read": true, "write": true, "admin": true},
			RateLimit:   10000,
			ExpiresAt:   time.Now().Add(24 * time.Hour),
		}, nil
	}

	if apiKey == "" {
		return nil, errors.New("API key is required")
	}

	apiKeyMutex.RLock()
	defer apiKeyMutex.RUnlock()

	keyInfo, exists := apiKeyMap[apiKey]
	if !exists {
		return nil, errors.New("invalid API key")
	}

	if time.Now().After(keyInfo.ExpiresAt) {
		return nil, errors.New("API key has expired")
	}

	return keyInfo, nil
}

func CheckPermission(keyInfo *APIKeyInfo, permission string) bool {
	if keyInfo == nil {
		return false
	}
	return keyInfo.Permissions[permission] || keyInfo.Permissions["admin"]
}

func GenerateToken(userID string, username string, permissions []string) (string, error) {
	claims := TokenClaims{
		UserID:      userID,
		Username:    username,
		Permissions: permissions,
		RegisteredClaims: jwt.RegisteredClaims{
			ExpiresAt: jwt.NewNumericDate(time.Now().Add(config.AppConfig.Security.TokenTTLTtl)),
			IssuedAt:  jwt.NewNumericDate(time.Now()),
			NotBefore: jwt.NewNumericDate(time.Now()),
			Issuer:    config.AppConfig.Server.Name,
			Subject:   userID,
		},
	}

	token := jwt.NewWithClaims(jwt.SigningMethodHS256, claims)
	signedToken, err := token.SignedString(tokenSecret)
	if err != nil {
		return "", fmt.Errorf("failed to sign token: %w", err)
	}

	return signedToken, nil
}

func ValidateToken(tokenString string) (*TokenClaims, error) {
	if !config.AppConfig.Security.RequireToken {
		return &TokenClaims{
			UserID:      "bypass_user",
			Username:    "bypass_user",
			Permissions: []string{"read", "write", "admin"},
		}, nil
	}

	token, err := jwt.ParseWithClaims(tokenString, &TokenClaims{}, func(token *jwt.Token) (interface{}, error) {
		if _, ok := token.Method.(*jwt.SigningMethodHMAC); !ok {
			return nil, fmt.Errorf("unexpected signing method: %v", token.Header["alg"])
		}
		return tokenSecret, nil
	})

	if err != nil {
		return nil, fmt.Errorf("failed to parse token: %w", err)
	}

	if claims, ok := token.Claims.(*TokenClaims); ok && token.Valid {
		return claims, nil
	}

	return nil, errors.New("invalid token claims")
}

func ExtractTokenFromHeader(authHeader string) (string, error) {
	if authHeader == "" {
		return "", errors.New("authorization header is empty")
	}

	parts := strings.SplitN(authHeader, " ", 2)
	if len(parts) != 2 {
		return "", errors.New("invalid authorization header format")
	}

	scheme := strings.ToLower(parts[0])
	if scheme != "bearer" && scheme != "token" {
		return "", errors.New("unsupported authorization scheme")
	}

	return parts[1], nil
}

func AddAPIKey(keyInfo *APIKeyInfo) {
	apiKeyMutex.Lock()
	defer apiKeyMutex.Unlock()
	apiKeyMap[keyInfo.Key] = keyInfo
}

func RemoveAPIKey(apiKey string) {
	apiKeyMutex.Lock()
	defer apiKeyMutex.Unlock()
	delete(apiKeyMap, apiKey)
}

func GetAPIKeyInfo(apiKey string) *APIKeyInfo {
	apiKeyMutex.RLock()
	defer apiKeyMutex.RUnlock()
	return apiKeyMap[apiKey]
}

func ListAPIKeys() []*APIKeyInfo {
	apiKeyMutex.RLock()
	defer apiKeyMutex.RUnlock()

	keys := make([]*APIKeyInfo, 0, len(apiKeyMap))
	for _, keyInfo := range apiKeyMap {
		keys = append(keys, keyInfo)
	}
	return keys
}
