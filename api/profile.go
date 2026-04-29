package api

import (
	"kg-recsys/database"
	"kg-recsys/logger"
	"kg-recsys/models"
	"strconv"
	"time"

	"github.com/gin-gonic/gin"
	"go.uber.org/zap"
	"gorm.io/gorm"
)

type UpdateProfileRequest struct {
	AgeGroup           string `json:"age_group"`
	Gender             string `json:"gender"`
	Location           string `json:"location"`
	Occupation         string `json:"occupation"`
	EducationLevel     string `json:"education_level"`
	IncomeLevel        string `json:"income_level"`
	RelationshipStatus string `json:"relationship_status"`
}

func GetUserProfile(c *gin.Context) {
	userID := c.Param("user_id")

	var profile models.UserProfile
	if err := database.DB.Where("user_id = ?", userID).First(&profile).Error; err != nil {
		if err == gorm.ErrRecordNotFound {
			NotFound(c, "User profile not found")
			return
		}
		logger.Error("Failed to get user profile", zap.Error(err))
		InternalServerError(c, "Failed to get user profile")
		return
	}

	var interests []models.UserInterest
	if err := database.DB.Where("user_id = ?", userID).
		Order("score DESC").
		Limit(20).
		Find(&interests).Error; err != nil {
		logger.Error("Failed to get user interests", zap.Error(err))
	}

	Success(c, map[string]interface{}{
		"profile":   profile,
		"interests": interests,
	})
}

func UpdateUserProfile(c *gin.Context) {
	userID := c.Param("user_id")

	var req UpdateProfileRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		BadRequest(c, "Invalid request body: "+err.Error())
		return
	}

	var profile models.UserProfile
	if err := database.DB.Where("user_id = ?", userID).First(&profile).Error; err != nil {
		if err == gorm.ErrRecordNotFound {
			profile = models.UserProfile{
				UserID: userID,
			}
		} else {
			logger.Error("Failed to get user profile", zap.Error(err))
			InternalServerError(c, "Failed to get user profile")
			return
		}
	}

	updates := make(map[string]interface{})
	if req.AgeGroup != "" {
		updates["age_group"] = req.AgeGroup
	}
	if req.Gender != "" {
		updates["gender"] = req.Gender
	}
	if req.Location != "" {
		updates["location"] = req.Location
	}
	if req.Occupation != "" {
		updates["occupation"] = req.Occupation
	}
	if req.EducationLevel != "" {
		updates["education_level"] = req.EducationLevel
	}
	if req.IncomeLevel != "" {
		updates["income_level"] = req.IncomeLevel
	}
	if req.RelationshipStatus != "" {
		updates["relationship_status"] = req.RelationshipStatus
	}
	now := time.Now()
	updates["profile_updated_at"] = &now

	if profile.ID == "" {
		profile.AgeGroup = req.AgeGroup
		profile.Gender = req.Gender
		profile.Location = req.Location
		profile.Occupation = req.Occupation
		profile.EducationLevel = req.EducationLevel
		profile.IncomeLevel = req.IncomeLevel
		profile.RelationshipStatus = req.RelationshipStatus
		profile.ProfileUpdatedAt = &now

		if err := database.DB.Create(&profile).Error; err != nil {
			logger.Error("Failed to create user profile", zap.Error(err))
			InternalServerError(c, "Failed to create user profile")
			return
		}
	} else {
		if err := database.DB.Model(&profile).Updates(updates).Error; err != nil {
			logger.Error("Failed to update user profile", zap.Error(err))
			InternalServerError(c, "Failed to update user profile")
			return
		}
	}

	database.DB.Where("user_id = ?", userID).First(&profile)
	Success(c, profile)
}

func GetUserInterests(c *gin.Context) {
	userID := c.Param("user_id")

	page, _ := strconv.Atoi(c.DefaultQuery("page", "1"))
	pageSize, _ := strconv.Atoi(c.DefaultQuery("page_size", "20"))
	category := c.Query("category")
	onlyLongTerm := c.Query("only_long_term") == "true"

	query := database.DB.Model(&models.UserInterest{}).Where("user_id = ?", userID)

	if category != "" {
		query = query.Where("category = ?", category)
	}
	if onlyLongTerm {
		query = query.Where("is_long_term = ?", true)
	}

	var total int64
	query.Count(&total)

	var interests []models.UserInterest
	offset := (page - 1) * pageSize
	if err := query.Order("score DESC, confidence DESC").
		Offset(offset).Limit(pageSize).
		Find(&interests).Error; err != nil {
		logger.Error("Failed to get user interests", zap.Error(err))
		InternalServerError(c, "Failed to get user interests")
		return
	}

	PaginatedSuccess(c, interests, page, pageSize, int(total))
}
