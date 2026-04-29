package config

import (
	"kg-recsys/logger"

	"github.com/spf13/viper"
	"go.uber.org/zap"
)

var AppConfig *Config

type Config struct {
	Server        ServerConfig        `mapstructure:"server"`
	Database      DatabaseConfig      `mapstructure:"database"`
	Redis         RedisConfig         `mapstructure:"redis"`
	RabbitMQ      RabbitMQConfig      `mapstructure:"rabbitmq"`
	Neo4j         Neo4jConfig         `mapstructure:"neo4j"`
	MLService     MLServiceConfig     `mapstructure:"ml_service"`
	Logging       LoggingConfig       `mapstructure:"logging"`
	UserProfile   UserProfileConfig   `mapstructure:"user_profile"`
	Recommendation RecommendationConfig `mapstructure:"recommendation"`
	KnowledgeGraph KnowledgeGraphConfig `mapstructure:"knowledge_graph"`
	OfflineEngine OfflineEngineConfig `mapstructure:"offline_engine"`
}

type ServerConfig struct {
	Name    string `mapstructure:"name"`
	Port    string `mapstructure:"port"`
	Mode    string `mapstructure:"mode"`
	Version string `mapstructure:"version"`
}

type DatabaseConfig struct {
	Type     string         `mapstructure:"type"`
	SQLite   SQLiteConfig   `mapstructure:"sqlite"`
	Postgres PostgresConfig `mapstructure:"postgres"`
}

type SQLiteConfig struct {
	Path string `mapstructure:"path"`
}

type PostgresConfig struct {
	Host     string `mapstructure:"host"`
	Port     int    `mapstructure:"port"`
	User     string `mapstructure:"user"`
	Password string `mapstructure:"password"`
	DBName   string `mapstructure:"dbname"`
	SSLMode  string `mapstructure:"sslmode"`
}

type RedisConfig struct {
	Host     string `mapstructure:"host"`
	Port     int    `mapstructure:"port"`
	Password string `mapstructure:"password"`
	DB       int    `mapstructure:"db"`
	PoolSize int    `mapstructure:"pool_size"`
}

type RabbitMQConfig struct {
	Host     string `mapstructure:"host"`
	Port     int    `mapstructure:"port"`
	User     string `mapstructure:"user"`
	Password string `mapstructure:"password"`
	VHost    string `mapstructure:"vhost"`
}

type Neo4jConfig struct {
	URI      string `mapstructure:"uri"`
	User     string `mapstructure:"user"`
	Password string `mapstructure:"password"`
	Database string `mapstructure:"database"`
}

type MLServiceConfig struct {
	Host    string `mapstructure:"host"`
	Port    int    `mapstructure:"port"`
	Timeout int    `mapstructure:"timeout"`
}

type LoggingConfig struct {
	Level      string `mapstructure:"level"`
	Format     string `mapstructure:"format"`
	Output     string `mapstructure:"output"`
	MaxSize    int    `mapstructure:"max_size"`
	MaxBackups int    `mapstructure:"max_backups"`
	MaxAge     int    `mapstructure:"max_age"`
}

type UserProfileConfig struct {
	UpdateInterval        int     `mapstructure:"update_interval"`
	BehaviorRetentionDays int     `mapstructure:"behavior_retention_days"`
	MaxInterests          int     `mapstructure:"max_interests"`
	InterestDecayRate     float64 `mapstructure:"interest_decay_rate"`
	LongTermWeight        float64 `mapstructure:"long_term_weight"`
	ShortTermWeight       float64 `mapstructure:"short_term_weight"`
}

type RecommendationConfig struct {
	TopK                 int     `mapstructure:"top_k"`
	DiversityWeight      float64 `mapstructure:"diversity_weight"`
	FreshnessWeight      float64 `mapstructure:"freshness_weight"`
	PersonalizationWeight float64 `mapstructure:"personalization_weight"`
	CacheTTL             int     `mapstructure:"cache_ttl"`
}

type KnowledgeGraphConfig struct {
	EmbeddingDim       int     `mapstructure:"embedding_dim"`
	MaxHop             int     `mapstructure:"max_hop"`
	ReasoningThreshold float64 `mapstructure:"reasoning_threshold"`
}

type OfflineEngineConfig struct {
	ModelPath       string `mapstructure:"model_path"`
	MaxModelSizeMB  int    `mapstructure:"max_model_size_mb"`
	Quantization    bool   `mapstructure:"quantization"`
}

func Init() {
	viper.SetConfigName("config")
	viper.SetConfigType("yaml")
	viper.AddConfigPath(".")
	viper.AddConfigPath("./config")

	if err := viper.ReadInConfig(); err != nil {
		logger.Fatal("Failed to read config file", zap.Error(err))
	}

	AppConfig = &Config{}
	if err := viper.Unmarshal(AppConfig); err != nil {
		logger.Fatal("Failed to unmarshal config", zap.Error(err))
	}

	logger.Info("Config loaded successfully")
}
