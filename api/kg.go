package api

import (
	"kg-recsys/database"
	"kg-recsys/logger"
	"kg-recsys/models"
	"strconv"

	"github.com/gin-gonic/gin"
	"go.uber.org/zap"
	"gorm.io/gorm"
)

type KGQueryRequest struct {
	Query     string `json:"query" binding:"required"`
	EntityType string `json:"entity_type"`
	Limit     int    `json:"limit"`
}

type KGReasoningRequest struct {
	SubjectID   string `json:"subject_id" binding:"required"`
	Predicate   string `json:"predicate"`
	ObjectID    string `json:"object_id"`
	MaxHop      int    `json:"max_hop"`
}

func GetKGEntity(c *gin.Context) {
	id := c.Param("id")

	var entity models.KGEntity
	if err := database.DB.First(&entity, "id = ?", id).Error; err != nil {
		if err == gorm.ErrRecordNotFound {
			NotFound(c, "Entity not found")
			return
		}
		logger.Error("Failed to get KG entity", zap.Error(err))
		InternalServerError(c, "Failed to get KG entity")
		return
	}

	var relations []models.KGRelation
	database.DB.Where("subject_id = ? OR object_id = ?", id, id).
		Order("weight DESC").
		Limit(20).
		Find(&relations)

	Success(c, map[string]interface{}{
		"entity":    entity,
		"relations": relations,
	})
}

func QueryKG(c *gin.Context) {
	var req KGQueryRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		BadRequest(c, "Invalid request body: "+err.Error())
		return
	}

	limit := req.Limit
	if limit <= 0 || limit > 100 {
		limit = 20
	}

	query := database.DB.Model(&models.KGEntity{})

	if req.Query != "" {
		query = query.Where("name LIKE ? OR name_cn LIKE ? OR aliases LIKE ?",
			"%"+req.Query+"%",
			"%"+req.Query+"%",
			"%"+req.Query+"%")
	}

	if req.EntityType != "" {
		query = query.Where("entity_type = ?", req.EntityType)
	}

	var total int64
	query.Count(&total)

	var entities []models.KGEntity
	if err := query.Order("popularity DESC").
		Limit(limit).
		Find(&entities).Error; err != nil {
		logger.Error("Failed to query KG", zap.Error(err))
		InternalServerError(c, "Failed to query knowledge graph")
		return
	}

	Success(c, map[string]interface{}{
		"entities": entities,
		"total":    total,
	})
}

func Reasoning(c *gin.Context) {
	subjectID := c.Query("subject_id")
	predicate := c.Query("predicate")
	maxHop := 3
	if hop := c.Query("max_hop"); hop != "" {
		if h, err := strconv.Atoi(hop); err == nil && h > 0 && h <= 5 {
			maxHop = h
		}
	}

	if subjectID == "" {
		BadRequest(c, "subject_id is required")
		return
	}

	result, err := performReasoning(subjectID, predicate, maxHop)
	if err != nil {
		logger.Error("Failed to perform reasoning", zap.Error(err))
		InternalServerError(c, "Failed to perform reasoning")
		return
	}

	Success(c, result)
}

func performReasoning(subjectID, predicate string, maxHop int) (map[string]interface{}, error) {
	var subject models.KGEntity
	if err := database.DB.First(&subject, "id = ?", subjectID).Error; err != nil {
		return nil, err
	}

	visited := make(map[string]bool)
	path := []map[string]interface{}{}

	currentID := subjectID
	for hop := 0; hop < maxHop; hop++ {
		var relations []models.KGRelation
		query := database.DB.Where("subject_id = ?", currentID)
		if predicate != "" {
			query = query.Where("predicate = ?", predicate)
		}
		query.Order("weight DESC").Limit(10).Find(&relations)

		if len(relations) == 0 {
			break
		}

		for _, rel := range relations {
			if visited[rel.ObjectID] {
				continue
			}

			var object models.KGEntity
			if err := database.DB.First(&object, "id = ?", rel.ObjectID).Error; err != nil {
				continue
			}

			path = append(path, map[string]interface{}{
				"hop":         hop + 1,
				"subject_id":  rel.SubjectID,
				"predicate":   rel.Predicate,
				"predicate_cn": rel.PredicateCN,
				"object_id":   rel.ObjectID,
				"object_name": object.Name,
				"object_type": object.EntityType,
				"weight":      rel.Weight,
			})

			visited[rel.ObjectID] = true
			currentID = rel.ObjectID
			break
		}
	}

	return map[string]interface{}{
		"subject":   subject,
		"predicate": predicate,
		"max_hop":   maxHop,
		"path":      path,
		"path_length": len(path),
	}, nil
}
