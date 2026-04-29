package main

import (
	"kg-recsys/config"
	"kg-recsys/database"
	"kg-recsys/logger"
	"kg-recsys/router"
	"kg-recsys/security"
	"os"
	"os/signal"
	"syscall"

	"go.uber.org/zap"
)

func main() {
	config.Init()

	logger.Init()

	security.InitAuth()
	security.InitRateLimiter()
	security.InitCircuitBreaker()

	database.Init()

	app := router.Init()

	port := config.AppConfig.Server.Port
	logger.Info("Server starting on port: " + port)

	go func() {
		if err := app.Run(":" + port); err != nil {
			logger.Fatal("Failed to start server", zap.Error(err))
		}
	}()

	quit := make(chan os.Signal, 1)
	signal.Notify(quit, syscall.SIGINT, syscall.SIGTERM)
	<-quit

	logger.Info("Shutting down server...")

	security.StopRateLimiter()

	logger.Sync()
}
