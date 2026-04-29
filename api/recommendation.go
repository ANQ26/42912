package api

import (
	"kg-recsys/config"
	"kg-recsys/database"
	"kg-recsys/logger"
	"kg-recsys/models"
	"strconv"
	"time"

	"github.com/gin-gonic/gin"
	"go.uber.org/zap"
)

type RecommendationItem struct {
	ID          string  `json:"id"`
	ItemID      string  `json:"item_id"`
	ItemType    string  `json:"item_type"`
	ItemTitle   string  `json:"item_title"`
	ItemImageURL string `json:"item_image_url,omitempty"`
	Score       float64 `json:"score"`
	Rank        int     `json:"rank"`
	Reason      string  `json:"reason,omitempty"`
	Explanation string  `json:"explanation,omitempty"`
}

func GetRecommendations(c *gin.Context) {
	userID := c.Param("user_id")
	topK, _ := strconv.Atoi(c.DefaultQuery("top_k", strconv.Itoa(config.AppConfig.Recommendation.TopK)))

	items, err := generateRecommendations(userID, "", topK)
	if err != nil {
		logger.Error("Failed to generate recommendations", zap.Error(err))
		InternalServerError(c, "Failed to generate recommendations")
		return
	}

	Success(c, items)
}

func GetNewsRecommendations(c *gin.Context) {
	userID := c.Param("user_id")
	topK, _ := strconv.Atoi(c.DefaultQuery("top_k", strconv.Itoa(config.AppConfig.Recommendation.TopK)))

	items, err := generateRecommendations(userID, "news", topK)
	if err != nil {
		logger.Error("Failed to generate news recommendations", zap.Error(err))
		InternalServerError(c, "Failed to generate news recommendations")
		return
	}

	Success(c, items)
}

func GetCourseRecommendations(c *gin.Context) {
	userID := c.Param("user_id")
	topK, _ := strconv.Atoi(c.DefaultQuery("top_k", strconv.Itoa(config.AppConfig.Recommendation.TopK)))

	items, err := generateRecommendations(userID, "course", topK)
	if err != nil {
		logger.Error("Failed to generate course recommendations", zap.Error(err))
		InternalServerError(c, "Failed to generate course recommendations")
		return
	}

	Success(c, items)
}

func GetMovieRecommendations(c *gin.Context) {
	userID := c.Param("user_id")
	topK, _ := strconv.Atoi(c.DefaultQuery("top_k", strconv.Itoa(config.AppConfig.Recommendation.TopK)))

	items, err := generateRecommendations(userID, "movie", topK)
	if err != nil {
		logger.Error("Failed to generate movie recommendations", zap.Error(err))
		InternalServerError(c, "Failed to generate movie recommendations")
		return
	}

	Success(c, items)
}

func GetServiceRecommendations(c *gin.Context) {
	userID := c.Param("user_id")
	topK, _ := strconv.Atoi(c.DefaultQuery("top_k", strconv.Itoa(config.AppConfig.Recommendation.TopK)))

	items, err := generateRecommendations(userID, "service", topK)
	if err != nil {
		logger.Error("Failed to generate service recommendations", zap.Error(err))
		InternalServerError(c, "Failed to generate service recommendations")
		return
	}

	Success(c, items)
}

func generateRecommendations(userID string, itemType string, topK int) ([]RecommendationItem, error) {
	var interests []models.UserInterest
	query := database.DB.Where("user_id = ?", userID).Order("score DESC").Limit(topK)
	if itemType != "" {
		query = query.Where("category = ?", itemType)
	}
	if err := query.Find(&interests).Error; err != nil {
		return nil, err
	}

	var items []RecommendationItem
	for i, interest := range interests {
		item := RecommendationItem{
			ID:          "rec_" + interest.ID,
			ItemID:      interest.EntityID,
			ItemType:    itemType,
			ItemTitle:   interest.Category + " - " + interest.SubCategory,
			Score:       interest.Score,
			Rank:        i + 1,
			Reason:      "Based on your interests",
			Explanation: "Recommended because you showed interest in " + interest.Category,
		}
		items = append(items, item)

		rec := models.Recommendation{
			UserID:           userID,
			ItemID:           interest.EntityID,
			ItemType:         itemType,
			ItemTitle:        item.ItemTitle,
			Score:            interest.Score,
			Rank:             i + 1,
			Reason:           item.Reason,
			Explanation:      item.Explanation,
			RecommendationType: "interest_based",
			ModelVersion:     "0.1.0",
			CreatedAt:        time.Now(),
			ExpiresAt:        time.Now().Add(time.Duration(config.AppConfig.Recommendation.CacheTTL) * time.Second),
		}
		database.DB.Create(&rec)
	}

	if len(items) == 0 {
		items = getDefaultRecommendations(itemType, topK)
	}

	return items, nil
}

func getDefaultRecommendations(itemType string, topK int) []RecommendationItem {
	defaultItems := []RecommendationItem{}

	for i := 0; i < topK && i < 10; i++ {
		item := RecommendationItem{
			ID:          "def_" + strconv.Itoa(i),
			ItemID:      "item_" + strconv.Itoa(i),
			ItemType:    itemType,
			ItemTitle:   "Popular " + itemType + " " + strconv.Itoa(i+1),
			Score:       1.0 - float64(i)*0.1,
			Rank:        i + 1,
			Reason:      "Popular recommendation",
			Explanation: "This is a popular item among other users",
		}
		defaultItems = append(defaultItems, item)
	}

	return defaultItems
}
