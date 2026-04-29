package config

import (
	"kg-recsys/logger"
	"time"

	"github.com/spf13/viper"
	"go.uber.org/zap"
)

var AppConfig *Config

type Config struct {
	Server         ServerConfig          `mapstructure:"server"`
	Security       SecurityConfig        `mapstructure:"security"`
	CORS           CORSConfig            `mapstructure:"cors"`
	RateLimit      RateLimitConfig       `mapstructure:"rate_limit"`
	CircuitBreaker CircuitBreakerConfig  `mapstructure:"circuit_breaker"`
	Retry          RetryConfig           `mapstructure:"retry"`
	Privacy        PrivacyConfig         `mapstructure:"privacy"`
	Monitoring     MonitoringConfig      `mapstructure:"monitoring"`
	Database       DatabaseConfig        `mapstructure:"database"`
	Redis          RedisConfig           `mapstructure:"redis"`
	RabbitMQ       RabbitMQConfig        `mapstructure:"rabbitmq"`
	Neo4j          Neo4jConfig           `mapstructure:"neo4j"`
	MLService      MLServiceConfig       `mapstructure:"ml_service"`
	Logging        LoggingConfig         `mapstructure:"logging"`
	UserProfile    UserProfileConfig     `mapstructure:"user_profile"`
	Recommendation RecommendationConfig  `mapstructure:"recommendation"`
	KnowledgeGraph KnowledgeGraphConfig  `mapstructure:"knowledge_graph"`
	OfflineEngine  OfflineEngineConfig   `mapstructure:"offline_engine"`
}

type ServerConfig struct {
	Name    string `mapstructure:"name"`
	Port    string `mapstructure:"port"`
	Mode    string `mapstructure:"mode"`
	Version string `mapstructure:"version"`
}

type SecurityConfig struct {
	Enabled       bool          `mapstructure:"enabled"`
	APIKeys       []APIKeyConfig `mapstructure:"api_keys"`
	TokenSecret   string        `mapstructure:"token_secret"`
	TokenTTLTtl   time.Duration `mapstructure:"-"`
	TokenTTLHrs   int           `mapstructure:"token_ttl_hours"`
	RequireAPIKey bool          `mapstructure:"require_api_key"`
	RequireToken  bool          `mapstructure:"require_token"`
	BypassPaths   []string      `mapstructure:"bypass_paths"`
}

type APIKeyConfig struct {
	Key         string   `mapstructure:"key"`
	Name        string   `mapstructure:"name"`
	Permissions []string `mapstructure:"permissions"`
	RateLimit   int      `mapstructure:"rate_limit"`
	ExpiresAt   string   `mapstructure:"expires_at"`
}

type CORSConfig struct {
	Enabled          bool     `mapstructure:"enabled"`
	AllowAllOrigins  bool     `mapstructure:"allow_all_origins"`
	TrustedOrigins   []string `mapstructure:"trusted_origins"`
	AllowedMethods   []string `mapstructure:"allowed_methods"`
	AllowedHeaders   []string `mapstructure:"allowed_headers"`
	ExposedHeaders   []string `mapstructure:"exposed_headers"`
	AllowCredentials bool     `mapstructure:"allow_credentials"`
	MaxAge           int      `mapstructure:"max_age"`
}

type RateLimitConfig struct {
	Enabled           bool               `mapstructure:"enabled"`
	DefaultLimit      int                `mapstructure:"default_limit"`
	DefaultWindowSec  int                `mapstructure:"default_window_seconds"`
	Strategies        []RateLimitStrategy `mapstructure:"strategies"`
	BypassIPs         []string           `mapstructure:"bypass_ips"`
	Headers           RateLimitHeaders   `mapstructure:"headers"`
}

type RateLimitStrategy struct {
	Type          string `mapstructure:"type"`
	Limit         int    `mapstructure:"limit"`
	WindowSeconds int    `mapstructure:"window_seconds"`
	Enabled       bool   `mapstructure:"enabled"`
}

type RateLimitHeaders struct {
	Limit     string `mapstructure:"limit"`
	Remaining string `mapstructure:"remaining"`
	Reset     string `mapstructure:"reset"`
	RetryAfter string `mapstructure:"retry_after"`
}

type CircuitBreakerConfig struct {
	Enabled       bool                      `mapstructure:"enabled"`
	DefaultConfig CircuitBreakerDefaultConfig `mapstructure:"default_config"`
	Services      []CircuitBreakerService    `mapstructure:"services"`
}

type CircuitBreakerDefaultConfig struct {
	Timeout                int `mapstructure:"timeout"`
	MaxConcurrentRequests  int `mapstructure:"max_concurrent_requests"`
	RequestVolumeThreshold int `mapstructure:"request_volume_threshold"`
	SleepWindow            int `mapstructure:"sleep_window"`
	ErrorPercentageThreshold int `mapstructure:"error_percentage_threshold"`
}

type CircuitBreakerService struct {
	Name                   string `mapstructure:"name"`
	Timeout                int    `mapstructure:"timeout"`
	MaxConcurrentRequests  int    `mapstructure:"max_concurrent_requests"`
	RequestVolumeThreshold int    `mapstructure:"request_volume_threshold"`
	SleepWindow            int    `mapstructure:"sleep_window"`
	ErrorPercentageThreshold int    `mapstructure:"error_percentage_threshold"`
}

type RetryConfig struct {
	Enabled         bool              `mapstructure:"enabled"`
	DefaultConfig   RetryDefaultConfig `mapstructure:"default_config"`
	Operations      []RetryOperation   `mapstructure:"operations"`
}

type RetryDefaultConfig struct {
	MaxAttempts     int     `mapstructure:"max_attempts"`
	InitialDelayMs  int     `mapstructure:"initial_delay_ms"`
	MaxDelayMs      int     `mapstructure:"max_delay_ms"`
	Multiplier      float64 `mapstructure:"multiplier"`
	Jitter          bool    `mapstructure:"jitter"`
}

type RetryOperation struct {
	Name      string   `mapstructure:"name"`
	MaxAttempts int     `mapstructure:"max_attempts"`
	RetryOn   []string `mapstructure:"retry_on"`
}

type PrivacyConfig struct {
	Enabled        bool              `mapstructure:"enabled"`
	SensitiveFields []string         `mapstructure:"sensitive_fields"`
	LogMasking     LogMaskingConfig  `mapstructure:"log_masking"`
	DataRetention  DataRetentionConfig `mapstructure:"data_retention"`
}

type LogMaskingConfig struct {
	Enabled              bool   `mapstructure:"enabled"`
	MaskChar             string `mapstructure:"mask_char"`
	PreservePrefixLength int    `mapstructure:"preserve_prefix_length"`
	PreserveSuffixLength int    `mapstructure:"preserve_suffix_length"`
	MaxMaskLength        int    `mapstructure:"max_mask_length"`
}

type DataRetentionConfig struct {
	Enabled          bool `mapstructure:"enabled"`
	BehaviorLogsDays int  `mapstructure:"behavior_logs_days"`
	UserDataDays     int  `mapstructure:"user_data_days"`
	AuditLogsDays    int  `mapstructure:"audit_logs_days"`
}

type MonitoringConfig struct {
	Enabled       bool                  `mapstructure:"enabled"`
	Metrics       MetricsConfig         `mapstructure:"metrics"`
	Health        HealthConfig          `mapstructure:"health"`
	OfflineEngine OfflineEngineMonitorConfig `mapstructure:"offline_engine"`
}

type MetricsConfig struct {
	Enabled  bool   `mapstructure:"enabled"`
	Endpoint string `mapstructure:"endpoint"`
}

type HealthConfig struct {
	Enabled  bool `mapstructure:"enabled"`
	Detailed bool `mapstructure:"detailed"`
}

type OfflineEngineMonitorConfig struct {
	CheckIntervalSeconds    int  `mapstructure:"check_interval_seconds"`
	AlertOnFailure          bool `mapstructure:"alert_on_failure"`
	MaxConsecutiveFailures  int  `mapstructure:"max_consecutive_failures"`
}

type DatabaseConfig struct {
	Type           string               `mapstructure:"type"`
	SQLite         SQLiteConfig         `mapstructure:"sqlite"`
	Postgres       PostgresConfig       `mapstructure:"postgres"`
	ConnectionPool ConnectionPoolConfig `mapstructure:"connection_pool"`
}

type ConnectionPoolConfig struct {
	MaxOpenConns      int `mapstructure:"max_open_conns"`
	MaxIdleConns      int `mapstructure:"max_idle_conns"`
	ConnMaxLifetimeSec int `mapstructure:"conn_max_lifetime_seconds"`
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
	Host                  string `mapstructure:"host"`
	Port                  int    `mapstructure:"port"`
	Password              string `mapstructure:"password"`
	DB                    int    `mapstructure:"db"`
	PoolSize              int    `mapstructure:"pool_size"`
	ConnectionTimeoutSec  int    `mapstructure:"connection_timeout_seconds"`
	ReadTimeoutSec        int    `mapstructure:"read_timeout_seconds"`
	WriteTimeoutSec       int    `mapstructure:"write_timeout_seconds"`
}

type RabbitMQConfig struct {
	Host                  string `mapstructure:"host"`
	Port                  int    `mapstructure:"port"`
	User                  string `mapstructure:"user"`
	Password              string `mapstructure:"password"`
	VHost                 string `mapstructure:"vhost"`
	ConnectionTimeoutSec  int    `mapstructure:"connection_timeout_seconds"`
}

type Neo4jConfig struct {
	URI                  string `mapstructure:"uri"`
	User                 string `mapstructure:"user"`
	Password             string `mapstructure:"password"`
	Database             string `mapstructure:"database"`
	ConnectionTimeoutSec int    `mapstructure:"connection_timeout_seconds"`
}

type MLServiceConfig struct {
	Host                   string `mapstructure:"host"`
	Port                   int    `mapstructure:"port"`
	Timeout                int    `mapstructure:"timeout"`
	CircuitBreakerEnabled  bool   `mapstructure:"circuit_breaker_enabled"`
}

type LoggingConfig struct {
	Level                 string `mapstructure:"level"`
	Format                string `mapstructure:"format"`
	Output                string `mapstructure:"output"`
	MaxSize               int    `mapstructure:"max_size"`
	MaxBackups            int    `mapstructure:"max_backups"`
	MaxAge                int    `mapstructure:"max_age"`
	EnableSensitiveMasking bool  `mapstructure:"enable_sensitive_masking"`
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
	TopK                  int     `mapstructure:"top_k"`
	DiversityWeight       float64 `mapstructure:"diversity_weight"`
	FreshnessWeight       float64 `mapstructure:"freshness_weight"`
	PersonalizationWeight float64 `mapstructure:"personalization_weight"`
	CacheTTL              int     `mapstructure:"cache_ttl"`
}

type KnowledgeGraphConfig struct {
	EmbeddingDim       int     `mapstructure:"embedding_dim"`
	MaxHop             int     `mapstructure:"max_hop"`
	ReasoningThreshold float64 `mapstructure:"reasoning_threshold"`
}

type OfflineEngineConfig struct {
	ModelPath              string                    `mapstructure:"model_path"`
	MaxModelSizeMB         int                       `mapstructure:"max_model_size_mb"`
	Quantization           bool                      `mapstructure:"quantization"`
	AutoReload             bool                      `mapstructure:"auto_reload"`
	HealthCheckIntervalSec int                       `mapstructure:"health_check_interval_seconds"`
	MaxLoadAttempts        int                       `mapstructure:"max_load_attempts"`
	LoadRetryDelaySec      int                       `mapstructure:"load_retry_delay_seconds"`
	ResourceMonitoring     ResourceMonitoringConfig  `mapstructure:"resource_monitoring"`
}

type ResourceMonitoringConfig struct {
	Enabled          bool `mapstructure:"enabled"`
	MaxMemoryPercent int  `mapstructure:"max_memory_percent"`
	MaxCPUPercent    int  `mapstructure:"max_cpu_percent"`
	CheckIntervalSec int  `mapstructure:"check_interval_seconds"`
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

	AppConfig.Security.TokenTTLTtl = time.Duration(AppConfig.Security.TokenTTLHrs) * time.Hour

	logger.Info("Config loaded successfully")
}
