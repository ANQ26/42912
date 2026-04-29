package security

import (
	"fmt"
	"kg-recsys/config"
	"net"
	"net/http"
	"sync"
	"time"

	"go.uber.org/zap"
)

type RateLimitCounter struct {
	Count      int
	StartTime  time.Time
	WindowSecs int
}

type RateLimitStore struct {
	counters    map[string]*RateLimitCounter
	mutex       sync.RWMutex
	cleanupTicker *time.Ticker
}

var rateLimitStore *RateLimitStore

func InitRateLimiter() {
	rateLimitStore = &RateLimitStore{
		counters: make(map[string]*RateLimitCounter),
	}

	rateLimitStore.cleanupTicker = time.NewTicker(60 * time.Second)
	go rateLimitStore.cleanup()

	logger.Info("Rate limiter initialized")
}

func (s *RateLimitStore) cleanup() {
	for range s.cleanupTicker.C {
		s.mutex.Lock()
		now := time.Now()
		for key, counter := range s.counters {
			if now.Sub(counter.StartTime) > time.Duration(counter.WindowSecs)*time.Second {
				delete(s.counters, key)
			}
		}
		s.mutex.Unlock()
	}
}

func (s *RateLimitStore) Allow(key string, limit int, windowSecs int) (bool, int, int, time.Time) {
	s.mutex.Lock()
	defer s.mutex.Unlock()

	now := time.Now()

	counter, exists := s.counters[key]
	if !exists || now.Sub(counter.StartTime) > time.Duration(windowSecs)*time.Second {
		s.counters[key] = &RateLimitCounter{
			Count:     1,
			StartTime: now,
			WindowSecs: windowSecs,
		}
		return true, 1, limit, now.Add(time.Duration(windowSecs) * time.Second)
	}

	if counter.Count >= limit {
		resetTime := counter.StartTime.Add(time.Duration(windowSecs) * time.Second)
		return false, counter.Count, limit, resetTime
	}

	counter.Count++
	return true, counter.Count, limit, counter.StartTime.Add(time.Duration(windowSecs) * time.Second)
}

func (s *RateLimitStore) Reset(key string) {
	s.mutex.Lock()
	defer s.mutex.Unlock()
	delete(s.counters, key)
}

func GetClientIP(r *http.Request) string {
	ip := r.Header.Get("X-Forwarded-For")
	if ip != "" {
		parts := strings.Split(ip, ",")
		if len(parts) > 0 {
			return strings.TrimSpace(parts[0])
		}
	}

	ip = r.Header.Get("X-Real-IP")
	if ip != "" {
		return strings.TrimSpace(ip)
	}

	ip, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil {
		return r.RemoteAddr
	}
	return ip
}

func IsBypassIP(ip string) bool {
	for _, bypassIP := range config.AppConfig.RateLimit.BypassIPs {
		if ip == bypassIP {
			return true
		}
	}
	return false
}

func SetRateLimitHeaders(w http.ResponseWriter, remaining, limit int, resetTime time.Time) {
	if w == nil {
		return
	}

	headers := config.AppConfig.RateLimit.Headers

	w.Header().Set(headers.Limit, fmt.Sprintf("%d", limit))
	w.Header().Set(headers.Remaining, fmt.Sprintf("%d", remaining))
	w.Header().Set(headers.Reset, fmt.Sprintf("%d", resetTime.Unix()))
}

func SetRateLimitExceededHeaders(w http.ResponseWriter, limit int, retryAfter int) {
	if w == nil {
		return
	}

	headers := config.AppConfig.RateLimit.Headers

	w.Header().Set(headers.Limit, fmt.Sprintf("%d", limit))
	w.Header().Set(headers.Remaining, "0")
	w.Header().Set(headers.RetryAfter, fmt.Sprintf("%d", retryAfter))
}

func GetRateLimitConfig(strategyType string) (int, int, bool) {
	for _, strategy := range config.AppConfig.RateLimit.Strategies {
		if strategy.Type == strategyType && strategy.Enabled {
			return strategy.Limit, strategy.WindowSeconds, true
		}
	}

	return config.AppConfig.RateLimit.DefaultLimit, config.AppConfig.RateLimit.DefaultWindowSec, false
}

func CheckIPRateLimit(r *http.Request) (bool, int, int, time.Time) {
	if !config.AppConfig.RateLimit.Enabled {
		return true, 1000, 1000, time.Now().Add(time.Hour)
	}

	ip := GetClientIP(r)

	if IsBypassIP(ip) {
		return true, 1000, 1000, time.Now().Add(time.Hour)
	}

	limit, windowSecs, enabled := GetRateLimitConfig("ip")
	if !enabled {
		return true, 1000, 1000, time.Now().Add(time.Hour)
	}

	key := fmt.Sprintf("ip:%s", ip)
	return rateLimitStore.Allow(key, limit, windowSecs)
}

func CheckAPIKeyRateLimit(apiKey string) (bool, int, int, time.Time) {
	if !config.AppConfig.RateLimit.Enabled {
		return true, 1000, 1000, time.Now().Add(time.Hour)
	}

	limit, windowSecs, enabled := GetRateLimitConfig("api_key")
	if !enabled {
		return true, 1000, 1000, time.Now().Add(time.Hour)
	}

	keyInfo := GetAPIKeyInfo(apiKey)
	if keyInfo != nil && keyInfo.RateLimit > 0 {
		limit = keyInfo.RateLimit
	}

	key := fmt.Sprintf("apikey:%s", apiKey)
	return rateLimitStore.Allow(key, limit, windowSecs)
}

func CheckUserRateLimit(userID string) (bool, int, int, time.Time) {
	if !config.AppConfig.RateLimit.Enabled {
		return true, 1000, 1000, time.Now().Add(time.Hour)
	}

	limit, windowSecs, enabled := GetRateLimitConfig("user")
	if !enabled {
		return true, 1000, 1000, time.Now().Add(time.Hour)
	}

	key := fmt.Sprintf("user:%s", userID)
	return rateLimitStore.Allow(key, limit, windowSecs)
}

func StopRateLimiter() {
	if rateLimitStore != nil && rateLimitStore.cleanupTicker != nil {
		rateLimitStore.cleanupTicker.Stop()
	}
}

import "kg-recsys/logger"
import "strings"
