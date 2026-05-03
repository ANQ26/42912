package security

import (
	"context"
	"errors"
	"fmt"
	"kg-recsys/config"
	"math"
	"math/rand"
	"sync"
	"time"

	"github.com/sony/gobreaker"
	"go.uber.org/zap"
)

type CircuitBreakerManager struct {
	breakers map[string]*gobreaker.CircuitBreaker
	mutex    sync.RWMutex
}

var cbManager *CircuitBreakerManager

type RetryConfig struct {
	MaxAttempts    int
	InitialDelayMs int
	MaxDelayMs     int
	Multiplier     float64
	Jitter         bool
	RetryOn        []string
}

func InitCircuitBreaker() {
	cbManager = &CircuitBreakerManager{
		breakers: make(map[string]*gobreaker.CircuitBreaker),
	}

	for _, svc := range config.AppConfig.CircuitBreaker.Services {
		cbManager.createBreaker(svc)
	}

	logger.Info("Circuit breaker initialized")
}

func (m *CircuitBreakerManager) createBreaker(svc config.CircuitBreakerService) {
	m.mutex.Lock()
	defer m.mutex.Unlock()

	settings := gobreaker.Settings{
		Name:        svc.Name,
		MaxRequests: uint32(svc.MaxConcurrentRequests),
		Interval:    time.Duration(svc.Timeout) * time.Millisecond,
		Timeout:     time.Duration(svc.SleepWindow) * time.Millisecond,
		ReadyToTrip: func(counts gobreaker.Counts) bool {
			failureRatio := float64(counts.TotalFailures) / float64(counts.Requests)
			return counts.Requests >= uint32(svc.RequestVolumeThreshold) &&
				failureRatio >= float64(svc.ErrorPercentageThreshold)/100.0
		},
		OnStateChange: func(name string, from gobreaker.State, to gobreaker.State) {
			logger.Warn("Circuit breaker state changed",
				zap.String("name", name),
				zap.String("from", from.String()),
				zap.String("to", to.String()))
		},
	}

	m.breakers[svc.Name] = gobreaker.NewCircuitBreaker(settings)
	logger.Info("Circuit breaker created", zap.String("service", svc.Name))
}

func (m *CircuitBreakerManager) GetBreaker(name string) *gobreaker.CircuitBreaker {
	m.mutex.RLock()
	defer m.mutex.RUnlock()
	return m.breakers[name]
}

func (m *CircuitBreakerManager) Execute(name string, fn func() (interface{}, error)) (interface{}, error) {
	breaker := m.GetBreaker(name)
	if breaker == nil {
		logger.Warn("Circuit breaker not found, executing directly", zap.String("service", name))
		return fn()
	}

	return breaker.Execute(fn)
}

func (m *CircuitBreakerManager) ExecuteWithContext(ctx context.Context, name string, fn func(ctx context.Context) (interface{}, error)) (interface{}, error) {
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	default:
	}

	return m.Execute(name, func() (interface{}, error) {
		return fn(ctx)
	})
}

func (m *CircuitBreakerManager) GetState(name string) gobreaker.State {
	breaker := m.GetBreaker(name)
	if breaker == nil {
		return gobreaker.StateClosed
	}
	return breaker.State()
}

func (m *CircuitBreakerManager) Reset(name string) {
	m.mutex.Lock()
	defer m.mutex.Unlock()

	if breaker, exists := m.breakers[name]; exists {
		settings := breaker.Settings()
		m.breakers[name] = gobreaker.NewCircuitBreaker(settings)
		logger.Info("Circuit breaker reset", zap.String("service", name))
	}
}

func ExecuteWithCircuitBreaker(serviceName string, fn func() (interface{}, error)) (interface{}, error) {
	if !config.AppConfig.CircuitBreaker.Enabled {
		return fn()
	}

	if cbManager == nil {
		logger.Warn("Circuit breaker manager not initialized, executing directly")
		return fn()
	}

	return cbManager.Execute(serviceName, fn)
}

func RetryWithConfig(config RetryConfig, fn func(attempt int) error) error {
	var lastErr error

	for attempt := 0; attempt < config.MaxAttempts; attempt++ {
		err := fn(attempt + 1)

		if err == nil {
			return nil
		}

		lastErr = err
		logger.Warn("Retry attempt failed",
			zap.Int("attempt", attempt+1),
			zap.Int("max_attempts", config.MaxAttempts),
			zap.Error(err))

		if attempt == config.MaxAttempts-1 {
			break
		}

		delay := calculateBackoff(attempt, config)
		logger.Debug("Waiting before retry",
			zap.Int("attempt", attempt+1),
			zap.Duration("delay", delay))

		time.Sleep(delay)
	}

	return fmt.Errorf("all retry attempts failed: %w", lastErr)
}

func Retry(maxAttempts int, initialDelayMs int, fn func(attempt int) error) error {
	config := RetryConfig{
		MaxAttempts:    maxAttempts,
		InitialDelayMs: initialDelayMs,
		MaxDelayMs:     config.AppConfig.Retry.DefaultConfig.MaxDelayMs,
		Multiplier:     config.AppConfig.Retry.DefaultConfig.Multiplier,
		Jitter:         config.AppConfig.Retry.DefaultConfig.Jitter,
	}

	return RetryWithConfig(config, fn)
}

func RetryWithContext(ctx context.Context, maxAttempts int, initialDelayMs int, fn func(ctx context.Context, attempt int) error) error {
	config := RetryConfig{
		MaxAttempts:    maxAttempts,
		InitialDelayMs: initialDelayMs,
		MaxDelayMs:     config.AppConfig.Retry.DefaultConfig.MaxDelayMs,
		Multiplier:     config.AppConfig.Retry.DefaultConfig.Multiplier,
		Jitter:         config.AppConfig.Retry.DefaultConfig.Jitter,
	}

	var lastErr error

	for attempt := 0; attempt < config.MaxAttempts; attempt++ {
		select {
		case <-ctx.Done():
			return ctx.Err()
		default:
		}

		err := fn(ctx, attempt+1)

		if err == nil {
			return nil
		}

		lastErr = err
		logger.Warn("Retry attempt failed",
			zap.Int("attempt", attempt+1),
			zap.Int("max_attempts", config.MaxAttempts),
			zap.Error(err))

		if attempt == config.MaxAttempts-1 {
			break
		}

		delay := calculateBackoff(attempt, config)

		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(delay):
		}
	}

	return fmt.Errorf("all retry attempts failed: %w", lastErr)
}

func calculateBackoff(attempt int, config RetryConfig) time.Duration {
	delay := float64(config.InitialDelayMs) * math.Pow(config.Multiplier, float64(attempt))

	if delay > float64(config.MaxDelayMs) {
		delay = float64(config.MaxDelayMs)
	}

	if config.Jitter {
		delay = delay * (0.5 + rand.Float64())
	}

	return time.Duration(delay) * time.Millisecond
}

func GetDefaultRetryConfig() RetryConfig {
	return RetryConfig{
		MaxAttempts:    config.AppConfig.Retry.DefaultConfig.MaxAttempts,
		InitialDelayMs: config.AppConfig.Retry.DefaultConfig.InitialDelayMs,
		MaxDelayMs:     config.AppConfig.Retry.DefaultConfig.MaxDelayMs,
		Multiplier:     config.AppConfig.Retry.DefaultConfig.Multiplier,
		Jitter:         config.AppConfig.Retry.DefaultConfig.Jitter,
	}
}

func IsRetryableError(err error, retryOn []string) bool {
	if err == nil {
		return false
	}

	errStr := err.Error()
	errLower := strings.ToLower(errStr)

	for _, condition := range retryOn {
		condLower := strings.ToLower(condition)

		switch condLower {
		case "connection_error":
			if strings.Contains(errLower, "connection") ||
				strings.Contains(errLower, "dial") ||
				strings.Contains(errLower, "refused") ||
				strings.Contains(errLower, "reset") {
				return true
			}
		case "timeout":
			if strings.Contains(errLower, "timeout") ||
				strings.Contains(errLower, "deadline") ||
				strings.Contains(errLower, "exceeded") {
				return true
			}
		case "deadlock":
			if strings.Contains(errLower, "deadlock") {
				return true
			}
		case "5xx":
			if strings.Contains(errStr, "500") ||
				strings.Contains(errStr, "502") ||
				strings.Contains(errStr, "503") ||
				strings.Contains(errStr, "504") {
				return true
			}
		default:
			if strings.Contains(errLower, condLower) {
				return true
			}
		}
	}

	return false
}

func FallbackResponse[T any](fallback T, err error) (T, error) {
	logger.Warn("Using fallback response", zap.Error(err))
	return fallback, nil
}

var ErrCircuitBreakerOpen = errors.New("circuit breaker is open")

import "kg-recsys/logger"
import "strings"
