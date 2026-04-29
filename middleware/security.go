package middleware

import (
	"errors"
	"fmt"
	"kg-recsys/api"
	"kg-recsys/config"
	"kg-recsys/logger"
	"kg-recsys/security"
	"net/http"
	"runtime/debug"
	"strings"

	"github.com/gin-gonic/gin"
	"go.uber.org/zap"
)

func Recovery() gin.HandlerFunc {
	return func(c *gin.Context) {
		defer func() {
			if r := recover(); r != nil {
				err, ok := r.(error)
				if !ok {
					err = fmt.Errorf("%v", r)
				}

				stack := string(debug.Stack())

				logger.Error("Panic recovered",
					zap.Error(err),
					zap.String("stack", stack),
					zap.String("path", c.Request.URL.Path),
					zap.String("method", c.Request.Method))

				api.InternalServerError(c, "Internal server error")
				c.Abort()
			}
		}()

		c.Next()
	}
}

func ErrorHandler() gin.HandlerFunc {
	return func(c *gin.Context) {
		c.Next()

		if len(c.Errors) > 0 {
			err := c.Errors.Last()

			logger.Error("Request error",
				zap.Error(err.Err),
				zap.String("path", c.Request.URL.Path),
				zap.String("method", c.Request.Method))

			if c.Writer.Status() == http.StatusOK {
				c.JSON(http.StatusInternalServerError, api.Response{
					Code:      http.StatusInternalServerError,
					Message:   "Internal server error",
					RequestID: c.GetHeader("X-Request-ID"),
					Timestamp: getTimestamp(),
				})
			}
		}
	}
}

func APIKeyAuth() gin.HandlerFunc {
	return func(c *gin.Context) {
		if !config.AppConfig.Security.Enabled {
			c.Next()
			return
		}

		if shouldBypassAuth(c) {
			c.Next()
			return
		}

		apiKey := c.GetHeader("X-API-Key")
		if apiKey == "" {
			apiKey = c.Query("api_key")
		}

		keyInfo, err := security.ValidateAPIKey(apiKey)
		if err != nil {
			logger.Warn("API key validation failed",
				zap.String("error", err.Error()),
				zap.String("path", c.Request.URL.Path))

			c.AbortWithStatusJSON(http.StatusUnauthorized, api.Response{
				Code:      http.StatusUnauthorized,
				Message:   "Invalid or missing API key",
				RequestID: c.GetHeader("X-Request-ID"),
				Timestamp: getTimestamp(),
			})
			return
		}

		c.Set("api_key_info", keyInfo)
		c.Set("api_key_name", keyInfo.Name)

		c.Next()
	}
}

func TokenAuth() gin.HandlerFunc {
	return func(c *gin.Context) {
		if !config.AppConfig.Security.Enabled {
			c.Next()
			return
		}

		if shouldBypassAuth(c) {
			c.Next()
			return
		}

		if !config.AppConfig.Security.RequireToken {
			c.Next()
			return
		}

		authHeader := c.GetHeader("Authorization")
		if authHeader == "" {
			c.AbortWithStatusJSON(http.StatusUnauthorized, api.Response{
				Code:      http.StatusUnauthorized,
				Message:   "Missing Authorization header",
				RequestID: c.GetHeader("X-Request-ID"),
				Timestamp: getTimestamp(),
			})
			return
		}

		tokenString, err := security.ExtractTokenFromHeader(authHeader)
		if err != nil {
			logger.Warn("Token extraction failed",
				zap.String("error", err.Error()),
				zap.String("path", c.Request.URL.Path))

			c.AbortWithStatusJSON(http.StatusUnauthorized, api.Response{
				Code:      http.StatusUnauthorized,
				Message:   "Invalid Authorization header format",
				RequestID: c.GetHeader("X-Request-ID"),
				Timestamp: getTimestamp(),
			})
			return
		}

		claims, err := security.ValidateToken(tokenString)
		if err != nil {
			logger.Warn("Token validation failed",
				zap.String("error", err.Error()),
				zap.String("path", c.Request.URL.Path))

			c.AbortWithStatusJSON(http.StatusUnauthorized, api.Response{
				Code:      http.StatusUnauthorized,
				Message:   "Invalid or expired token",
				RequestID: c.GetHeader("X-Request-ID"),
				Timestamp: getTimestamp(),
			})
			return
		}

		c.Set("user_id", claims.UserID)
		c.Set("username", claims.Username)
		c.Set("user_permissions", claims.Permissions)

		c.Next()
	}
}

func RequirePermission(permission string) gin.HandlerFunc {
	return func(c *gin.Context) {
		keyInfo, exists := c.Get("api_key_info")
		if exists {
			if apiKeyInfo, ok := keyInfo.(*security.APIKeyInfo); ok {
				if security.CheckPermission(apiKeyInfo, permission) {
					c.Next()
					return
				}
			}
		}

		userPermissions, exists := c.Get("user_permissions")
		if exists {
			if perms, ok := userPermissions.([]string); ok {
				for _, p := range perms {
					if p == permission || p == "admin" {
						c.Next()
						return
					}
				}
			}
		}

		logger.Warn("Permission denied",
			zap.String("permission", permission),
			zap.String("path", c.Request.URL.Path))

		c.AbortWithStatusJSON(http.StatusForbidden, api.Response{
			Code:      http.StatusForbidden,
			Message:   "Permission denied",
			RequestID: c.GetHeader("X-Request-ID"),
			Timestamp: getTimestamp(),
		})
	}
}

func RateLimit() gin.HandlerFunc {
	return func(c *gin.Context) {
		if !config.AppConfig.RateLimit.Enabled {
			c.Next()
			return
		}

		ip := security.GetClientIP(c.Request)
		if security.IsBypassIP(ip) {
			c.Next()
			return
		}

		apiKey := c.GetHeader("X-API-Key")
		if apiKey == "" {
			apiKey = c.Query("api_key")
		}

		var allowed bool
		var remaining, limit int
		var resetTime int64

		if apiKey != "" {
			allowed, remaining, limit, _ = security.CheckAPIKeyRateLimit(apiKey)
		} else {
			allowed, remaining, limit, _ = security.CheckIPRateLimit(c.Request)
		}

		resetTime = time.Now().Add(time.Duration(config.AppConfig.RateLimit.DefaultWindowSec) * time.Second).Unix()

		headers := config.AppConfig.RateLimit.Headers
		c.Header(headers.Limit, fmt.Sprintf("%d", limit))
		c.Header(headers.Remaining, fmt.Sprintf("%d", remaining))
		c.Header(headers.Reset, fmt.Sprintf("%d", resetTime))

		if !allowed {
			logger.Warn("Rate limit exceeded",
				zap.String("ip", security.MaskString(ip, "ip")),
				zap.String("path", c.Request.URL.Path))

			retryAfter := config.AppConfig.RateLimit.DefaultWindowSec
			c.Header(headers.RetryAfter, fmt.Sprintf("%d", retryAfter))

			c.AbortWithStatusJSON(http.StatusTooManyRequests, api.Response{
				Code:      http.StatusTooManyRequests,
				Message:   fmt.Sprintf("Rate limit exceeded. Try again in %d seconds.", retryAfter),
				RequestID: c.GetHeader("X-Request-ID"),
				Timestamp: getTimestamp(),
			})
			return
		}

		c.Next()
	}
}

func shouldBypassAuth(c *gin.Context) bool {
	path := c.Request.URL.Path

	for _, bypassPath := range config.AppConfig.Security.BypassPaths {
		if path == bypassPath {
			return true
		}

		if strings.HasSuffix(bypassPath, "/*") {
			prefix := bypassPath[:len(bypassPath)-2]
			if strings.HasPrefix(path, prefix) {
				return true
			}
		}
	}

	return false
}

func getTimestamp() int64 {
	return time.Now().Unix()
}

import "time"
