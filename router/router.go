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

	r.Use(gin.Recovery())
	r.Use(middleware.Logger())
	r.Use(middleware.CORS())
	r.Use(middleware.RequestID())

	r.GET("/health", api.HealthCheck)
	r.GET("/api/v1/version", api.Version)

	v1 := r.Group("/api/v1")
	{
		users := v1.Group("/users")
		{
			users.POST("", api.CreateUser)
			users.GET("/:id", api.GetUser)
			users.PUT("/:id", api.UpdateUser)
		}

		profiles := v1.Group("/profiles")
		{
			profiles.GET("/:user_id", api.GetUserProfile)
			profiles.POST("/:user_id/update", api.UpdateUserProfile)
			profiles.GET("/:user_id/interests", api.GetUserInterests)
		}

		behavior := v1.Group("/behavior")
		{
			behavior.POST("/log", api.LogBehavior)
			behavior.GET("/:user_id/history", api.GetBehaviorHistory)
		}

		recommend := v1.Group("/recommend")
		{
			recommend.GET("/:user_id", api.GetRecommendations)
			recommend.GET("/:user_id/news", api.GetNewsRecommendations)
			recommend.GET("/:user_id/courses", api.GetCourseRecommendations)
			recommend.GET("/:user_id/movies", api.GetMovieRecommendations)
			recommend.GET("/:user_id/services", api.GetServiceRecommendations)
		}

		kg := v1.Group("/kg")
		{
			kg.GET("/entity/:id", api.GetKGEntity)
			kg.POST("/query", api.QueryKG)
			kg.GET("/reasoning", api.Reasoning)
		}
	}

	return r
}
