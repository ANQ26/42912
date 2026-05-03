package database

import (
	"kg-recsys/config"
	"kg-recsys/logger"
	"kg-recsys/models"
	"os"
	"path/filepath"

	"go.uber.org/zap"
	"gorm.io/driver/sqlite"
	"gorm.io/gorm"
	"gorm.io/gorm/logger"
)

var DB *gorm.DB

func Init() {
	var err error
	var dialector gorm.Dialector

	switch config.AppConfig.Database.Type {
	case "sqlite":
		dbPath := config.AppConfig.Database.SQLite.Path
		dir := filepath.Dir(dbPath)
		if err := os.MkdirAll(dir, 0755); err != nil {
			logger.Fatal("Failed to create database directory", zap.Error(err))
		}
		dialector = sqlite.Open(dbPath)
	default:
		dialector = sqlite.Open("./data/recsys.db")
	}

	DB, err = gorm.Open(dialector, &gorm.Config{
		Logger: logger.Default.LogMode(logger.Info),
	})

	if err != nil {
		logger.Fatal("Failed to connect to database", zap.Error(err))
	}

	if err = DB.AutoMigrate(
		&models.User{},
		&models.UserProfile{},
		&models.UserInterest{},
		&models.BehaviorLog{},
		&models.Session{},
		&models.Recommendation{},
		&models.KGEntity{},
		&models.KGRelation{},
	); err != nil {
		logger.Fatal("Failed to migrate database", zap.Error(err))
	}

	logger.Info("Database initialized successfully")
}

func GetDB() *gorm.DB {
	return DB
}
