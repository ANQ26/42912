package api

import (
	"kg-recsys/config"
	"net/http"

	"github.com/gin-gonic/gin"
)

func HealthCheck(c *gin.Context) {
	Success(c, map[string]interface{}{
		"status":  "ok",
		"service": config.AppConfig.Server.Name,
		"version": config.AppConfig.Server.Version,
	})
}

func Version(c *gin.Context) {
	Success(c, map[string]interface{}{
		"version": config.AppConfig.Server.Version,
		"service": config.AppConfig.Server.Name,
		"mode":    config.AppConfig.Server.Mode,
	})
}
