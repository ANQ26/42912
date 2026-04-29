package middleware

import (
	"kg-recsys/config"
	"net/http"
	"strings"

	"github.com/gin-gonic/gin"
)

func CORS() gin.HandlerFunc {
	return func(c *gin.Context) {
		if !config.AppConfig.CORS.Enabled {
			c.Next()
			return
		}

		origin := c.Request.Header.Get("Origin")

		if config.AppConfig.CORS.AllowAllOrigins {
			c.Header("Access-Control-Allow-Origin", "*")
		} else {
			if origin == "" {
				c.Next()
				return
			}

			if !isTrustedOrigin(origin) {
				c.AbortWithStatusJSON(http.StatusForbidden, gin.H{
					"code":    http.StatusForbidden,
					"message": "CORS policy: origin not allowed",
				})
				return
			}

			c.Header("Access-Control-Allow-Origin", origin)
		}

		if config.AppConfig.CORS.AllowCredentials {
			c.Header("Access-Control-Allow-Credentials", "true")
		}

		if len(config.AppConfig.CORS.AllowedMethods) > 0 {
			c.Header("Access-Control-Allow-Methods", strings.Join(config.AppConfig.CORS.AllowedMethods, ", "))
		} else {
			c.Header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
		}

		if len(config.AppConfig.CORS.AllowedHeaders) > 0 {
			c.Header("Access-Control-Allow-Headers", strings.Join(config.AppConfig.CORS.AllowedHeaders, ", "))
		} else {
			c.Header("Access-Control-Allow-Headers", "Origin, Content-Type, Accept, Authorization, X-API-Key, X-Request-ID")
		}

		if len(config.AppConfig.CORS.ExposedHeaders) > 0 {
			c.Header("Access-Control-Expose-Headers", strings.Join(config.AppConfig.CORS.ExposedHeaders, ", "))
		}

		if config.AppConfig.CORS.MaxAge > 0 {
			c.Header("Access-Control-Max-Age", string(rune(config.AppConfig.CORS.MaxAge)))
		}

		if c.Request.Method == "OPTIONS" {
			c.AbortWithStatus(http.StatusNoContent)
			return
		}

		c.Next()
	}
}

func isTrustedOrigin(origin string) bool {
	for _, trusted := range config.AppConfig.CORS.TrustedOrigins {
		if origin == trusted {
			return true
		}

		if strings.HasPrefix(trusted, "http://") || strings.HasPrefix(trusted, "https://") {
			if origin == trusted {
				return true
			}
		}

		if strings.HasSuffix(trusted, "/*") {
			prefix := trusted[:len(trusted)-2]
			if strings.HasPrefix(origin, prefix) {
				return true
			}
		}
	}

	return false
}
