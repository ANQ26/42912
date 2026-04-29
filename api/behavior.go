package api

import (
	"kg-recsys/database"
	"kg-recsys/logger"
	"kg-recsys/models"
	"strconv"
	"time"

	"github.com/gin-gonic/gin"
	"go.uber.org/zap"
)

type LogBehaviorRequest struct {
	SessionID      string                 `json:"session_id"`
	Action         string                 `json:"action" binding:"required"`
	ActionType     string                 `json:"action_type"`
	Category       string                 `json:"category"`
	ItemID         string                 `json:"item_id"`
	ItemType       string                 `json:"item_type"`
	ItemTitle      string                 `json:"item_title"`
	ItemCategories string                 `json:"item_categories"`
	TimeSpent      int64                  `json:"time_spent"`
	ScrollDepth    float64                `json:"scroll_depth"`
	Source         string                 `json:"source"`
	Referrer       string                 `json:"referrer"`
	PageURL        string                 `json:"page_url"`
	Device         string                 `json:"device"`
	OS             string                 `json:"os"`
	Browser        string                 `json:"browser"`
	IP             string                 `json:"ip"`
	Location       string                 `json:"location"`
	Metadata       map[string]interface{} `json:"metadata"`
	KGEntities     []string               `json:"kg_entities"`
}

func LogBehavior(c *gin.Context) {
	userID := c.Param("user_id")
	if userID == "" {
		BadRequest(c, "User ID is required")
		return
	}

	var req LogBehaviorRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		BadRequest(c, "Invalid request body: "+err.Error())
		return
	}

	metadataJSON := ""
	if req.Metadata != nil {
		metadataJSON = "{}"
	}

	kgEntitiesJSON := ""
	if req.KGEntities != nil && len(req.KGEntities) > 0 {
		kgEntitiesJSON = "[]"
	}

	behaviorLog := models.BehaviorLog{
		UserID:         userID,
		SessionID:      req.SessionID,
		Action:         req.Action,
		ActionType:     req.ActionType,
		Category:       req.Category,
		ItemID:         req.ItemID,
		ItemType:       req.ItemType,
		ItemTitle:      req.ItemTitle,
		ItemCategories: req.ItemCategories,
		TimeSpent:      req.TimeSpent,
		ScrollDepth:    req.ScrollDepth,
		Source:         req.Source,
		Referrer:       req.Referrer,
		PageURL:        req.PageURL,
		Device:         req.Device,
		OS:             req.OS,
		Browser:        req.Browser,
		IP:             req.IP,
		Location:       req.Location,
		Metadata:       metadataJSON,
		KGEntities:     kgEntitiesJSON,
		CreatedAt:      time.Now(),
	}

	if err := database.DB.Create(&behaviorLog).Error; err != nil {
		logger.Error("Failed to log behavior", zap.Error(err))
		InternalServerError(c, "Failed to log behavior")
		return
	}

	go updateUserStatistics(userID, req)

	Success(c, map[string]interface{}{
		"log_id": behaviorLog.ID,
		"status": "logged",
	})
}

func updateUserStatistics(userID string, req LogBehaviorRequest) {
	var profile models.UserProfile
	if err := database.DB.Where("user_id = ?", userID).First(&profile).Error; err != nil {
		return
	}

	now := time.Now()
	updates := make(map[string]interface{})
	updates["last_active_at"] = &now
	updates["total_sessions"] = profile.TotalSessions + 1
	updates["total_time_spent"] = profile.TotalTimeSpent + req.TimeSpent

	if profile.TotalSessions > 0 {
		avgDuration := (float64(profile.TotalTimeSpent) + float64(req.TimeSpent)) / float64(profile.TotalSessions+1)
		updates["avg_session_duration"] = avgDuration
	}

	database.DB.Model(&profile).Updates(updates)
}

func GetBehaviorHistory(c *gin.Context) {
	userID := c.Param("user_id")

	page, _ := strconv.Atoi(c.DefaultQuery("page", "1"))
	pageSize, _ := strconv.Atoi(c.DefaultQuery("page_size", "50"))
	action := c.Query("action")
	category := c.Query("category")
	itemType := c.Query("item_type")
	startDate := c.Query("start_date")
	endDate := c.Query("end_date")

	query := database.DB.Model(&models.BehaviorLog{}).Where("user_id = ?", userID)

	if action != "" {
		query = query.Where("action = ?", action)
	}
	if category != "" {
		query = query.Where("category = ?", category)
	}
	if itemType != "" {
		query = query.Where("item_type = ?", itemType)
	}
	if startDate != "" {
		query = query.Where("created_at >= ?", startDate)
	}
	if endDate != "" {
		query = query.Where("created_at <= ?", endDate)
	}

	var total int64
	query.Count(&total)

	var logs []models.BehaviorLog
	offset := (page - 1) * pageSize
	if err := query.Order("created_at DESC").
		Offset(offset).Limit(pageSize).
		Find(&logs).Error; err != nil {
		logger.Error("Failed to get behavior history", zap.Error(err))
		InternalServerError(c, "Failed to get behavior history")
		return
	}

	PaginatedSuccess(c, logs, page, pageSize, int(total))
}
