package api

import (
	"kg-recsys/database"
	"kg-recsys/logger"
	"kg-recsys/models"
	"time"

	"github.com/gin-gonic/gin"
	"go.uber.org/zap"
	"gorm.io/gorm"
)

type CreateUserRequest struct {
	Username  string `json:"username" binding:"required"`
	Email     string `json:"email"`
	Phone     string `json:"phone"`
	AvatarURL string `json:"avatar_url"`
}

type UpdateUserRequest struct {
	Email     string `json:"email"`
	Phone     string `json:"phone"`
	AvatarURL string `json:"avatar_url"`
	Status    *int   `json:"status"`
}

func CreateUser(c *gin.Context) {
	var req CreateUserRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		BadRequest(c, "Invalid request body: "+err.Error())
		return
	}

	user := models.User{
		Username:  req.Username,
		Email:     req.Email,
		Phone:     req.Phone,
		AvatarURL: req.AvatarURL,
	}

	if err := database.DB.Create(&user).Error; err != nil {
		logger.Error("Failed to create user", zap.Error(err))
		InternalServerError(c, "Failed to create user")
		return
	}

	profile := models.UserProfile{
		UserID: user.ID,
	}
	if err := database.DB.Create(&profile).Error; err != nil {
		logger.Error("Failed to create user profile", zap.Error(err))
	}

	Success(c, user)
}

func GetUser(c *gin.Context) {
	id := c.Param("id")

	var user models.User
	if err := database.DB.First(&user, "id = ?", id).Error; err != nil {
		if err == gorm.ErrRecordNotFound {
			NotFound(c, "User not found")
			return
		}
		logger.Error("Failed to get user", zap.Error(err))
		InternalServerError(c, "Failed to get user")
		return
	}

	Success(c, user)
}

func UpdateUser(c *gin.Context) {
	id := c.Param("id")

	var req UpdateUserRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		BadRequest(c, "Invalid request body: "+err.Error())
		return
	}

	var user models.User
	if err := database.DB.First(&user, "id = ?", id).Error; err != nil {
		if err == gorm.ErrRecordNotFound {
			NotFound(c, "User not found")
			return
		}
		logger.Error("Failed to get user", zap.Error(err))
		InternalServerError(c, "Failed to get user")
		return
	}

	updates := make(map[string]interface{})
	if req.Email != "" {
		updates["email"] = req.Email
	}
	if req.Phone != "" {
		updates["phone"] = req.Phone
	}
	if req.AvatarURL != "" {
		updates["avatar_url"] = req.AvatarURL
	}
	if req.Status != nil {
		updates["status"] = *req.Status
	}
	updates["updated_at"] = time.Now()

	if err := database.DB.Model(&user).Updates(updates).Error; err != nil {
		logger.Error("Failed to update user", zap.Error(err))
		InternalServerError(c, "Failed to update user")
		return
	}

	database.DB.First(&user, "id = ?", id)
	Success(c, user)
}
