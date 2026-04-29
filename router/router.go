package router

import (
	"kg-recsys/api"
	"kg-recsys/config"
	"kg-recsys/middleware"

	"github.com/gin-gonic/gin"
)

func Init() *gin.Engine {
	if config.AppConfig.Server.Mode == "release" {
		gin.SetMode(gin.ReleaseMode)
	}

	r := gin.New()

	r.Use(middleware.Recovery())
	r.Use(middleware.ErrorHandler())
	r.Use(middleware.Logger())
	r.Use(middleware.CORS())
	r.Use(middleware.RequestID())
	r.Use(middleware.RateLimit())

	r.GET("/health", api.HealthCheck)
	r.GET("/api/v1/version", api.Version)

	v1 := r.Group("/api/v1")
	v1.Use(middleware.APIKeyAuth())
	v1.Use(middleware.TokenAuth())
	{
		users := v1.Group("/users")
		{
			users.POST("", middleware.RequirePermission("write"), api.CreateUser)
			users.GET("/:id", middleware.RequirePermission("read"), api.GetUser)
			users.PUT("/:id", middleware.RequirePermission("write"), api.UpdateUser)
		}

		profiles := v1.Group("/profiles")
		{
			profiles.GET("/:user_id", middleware.RequirePermission("read"), api.GetUserProfile)
			profiles.POST("/:user_id/update", middleware.RequirePermission("write"), api.UpdateUserProfile)
			profiles.GET("/:user_id/interests", middleware.RequirePermission("read"), api.GetUserInterests)
		}

		behavior := v1.Group("/behavior")
		{
			behavior.POST("/log", middleware.RequirePermission("write"), api.LogBehavior)
			behavior.GET("/:user_id/history", middleware.RequirePermission("read"), api.GetBehaviorHistory)
		}

		recommend := v1.Group("/recommend")
		{
			recommend.GET("/:user_id", middleware.RequirePermission("read"), api.GetRecommendations)
			recommend.GET("/:user_id/news", middleware.RequirePermission("read"), api.GetNewsRecommendations)
			recommend.GET("/:user_id/courses", middleware.RequirePermission("read"), api.GetCourseRecommendations)
			recommend.GET("/:user_id/movies", middleware.RequirePermission("read"), api.GetMovieRecommendations)
			recommend.GET("/:user_id/services", middleware.RequirePermission("read"), api.GetServiceRecommendations)
		}

		kg := v1.Group("/kg")
		{
			kg.GET("/entity/:id", middleware.RequirePermission("read"), api.GetKGEntity)
			kg.POST("/query", middleware.RequirePermission("read"), api.QueryKG)
			kg.GET("/reasoning", middleware.RequirePermission("read"), api.Reasoning)
		}
	}

	return r
}
