package logger

import (
	"encoding/json"
	"fmt"
	"kg-recsys/config"
	"kg-recsys/security"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"time"

	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"gopkg.in/natefinch/lumberjack.v2"
)

var (
	logger *zap.Logger
	sugar  *zap.SugaredLogger
)

func Init() {
	security.InitSensitiveFields(config.AppConfig.Privacy.SensitiveFields)

	var cores []zapcore.Core

	encoderConfig := zapcore.EncoderConfig{
		TimeKey:        "time",
		LevelKey:       "level",
		NameKey:        "logger",
		CallerKey:      "caller",
		MessageKey:     "msg",
		StacktraceKey:  "stacktrace",
		LineEnding:     zapcore.DefaultLineEnding,
		EncodeLevel:    zapcore.CapitalColorLevelEncoder,
		EncodeTime:     zapcore.TimeEncoderOfLayout(time.RFC3339),
		EncodeDuration: zapcore.SecondsDurationEncoder,
		EncodeCaller:   zapcore.ShortCallerEncoder,
	}

	consoleEncoder := zapcore.NewConsoleEncoder(encoderConfig)
	consoleCore := zapcore.NewCore(
		consoleEncoder,
		zapcore.AddSync(os.Stdout),
		parseLevel(config.AppConfig.Logging.Level),
	)
	cores = append(cores, consoleCore)

	if config.AppConfig.Logging.Output != "" {
		logPath := config.AppConfig.Logging.Output
		if err := os.MkdirAll(logPath, 0755); err != nil {
			panic(err)
		}

		fileWriter := &lumberjack.Logger{
			Filename:   filepath.Join(logPath, "app.log"),
			MaxSize:    config.AppConfig.Logging.MaxSize,
			MaxBackups: config.AppConfig.Logging.MaxBackups,
			MaxAge:     config.AppConfig.Logging.MaxAge,
			Compress:   true,
		}

		fileEncoder := zapcore.NewJSONEncoder(encoderConfig)
		fileCore := zapcore.NewCore(
			fileEncoder,
			zapcore.AddSync(fileWriter),
			parseLevel(config.AppConfig.Logging.Level),
		)
		cores = append(cores, fileCore)
	}

	core := zapcore.NewTee(cores...)

	logger = zap.New(core, zap.AddCaller(), zap.AddStacktrace(zapcore.ErrorLevel))
	sugar = logger.Sugar()
}

func parseLevel(level string) zapcore.Level {
	switch level {
	case "debug":
		return zapcore.DebugLevel
	case "info":
		return zapcore.InfoLevel
	case "warn":
		return zapcore.WarnLevel
	case "error":
		return zapcore.ErrorLevel
	case "dpanic":
		return zapcore.DPanicLevel
	case "panic":
		return zapcore.PanicLevel
	case "fatal":
		return zapcore.FatalLevel
	default:
		return zapcore.InfoLevel
	}
}

func maskMessage(msg string) string {
	if !config.AppConfig.Logging.EnableSensitiveMasking {
		return msg
	}
	return security.MaskString(msg)
}

func maskFields(fields ...zapcore.Field) []zapcore.Field {
	if !config.AppConfig.Logging.EnableSensitiveMasking {
		return fields
	}

	maskedFields := make([]zapcore.Field, len(fields))
	for i, field := range fields {
		maskedFields[i] = maskField(field)
	}
	return maskedFields
}

func maskField(field zapcore.Field) zapcore.Field {
	switch field.Type {
	case zapcore.StringType:
		field.String = security.MaskString(field.String, field.Key)
	case zapcore.StringerType:
		if field.Interface != nil {
			field.String = security.MaskString(fmt.Sprintf("%v", field.Interface), field.Key)
			field.Type = zapcore.StringType
		}
	case zapcore.ReflectType, zapcore.AnyType:
		if field.Interface != nil {
			masked := maskInterface(field.Interface, field.Key)
			field.Interface = masked
		}
	}

	if security.IsSensitiveField(field.Key) {
		switch field.Type {
		case zapcore.StringType:
			field.String = security.MaskString(field.String, field.Key)
		case zapcore.Int64Type, zapcore.Int32Type, zapcore.Int16Type, zapcore.Int8Type, zapcore.IntType:
			field.String = security.MaskString(fmt.Sprintf("%d", field.Integer), field.Key)
			field.Type = zapcore.StringType
		case zapcore.Uint64Type, zapcore.Uint32Type, zapcore.Uint16Type, zapcore.Uint8Type, zapcore.UintType:
			field.String = security.MaskString(fmt.Sprintf("%d", field.Integer), field.Key)
			field.Type = zapcore.StringType
		case zapcore.Float64Type, zapcore.Float32Type:
			field.String = security.MaskString(fmt.Sprintf("%f", field.Integer), field.Key)
			field.Type = zapcore.StringType
		case zapcore.BoolType:
			field.String = security.MaskString(fmt.Sprintf("%t", field.Integer == 1), field.Key)
			field.Type = zapcore.StringType
		case zapcore.StringerType:
			if field.Interface != nil {
				field.String = security.MaskString(fmt.Sprintf("%v", field.Interface), field.Key)
				field.Type = zapcore.StringType
			}
		case zapcore.ReflectType, zapcore.AnyType:
			if field.Interface != nil {
				field.Interface = maskInterface(field.Interface, field.Key)
			}
		}
	}

	return field
}

func maskInterface(data interface{}, fieldName string) interface{} {
	if data == nil {
		return nil
	}

	switch v := data.(type) {
	case string:
		return security.MaskString(v, fieldName)
	case map[string]interface{}:
		return security.MaskMap(v)
	case []interface{}:
		result := make([]interface{}, len(v))
		for i, item := range v {
			result[i] = maskInterface(item, fieldName)
		}
		return result
	case url.Values:
		return security.MaskURLValues(v)
	default:
		jsonBytes, err := json.Marshal(data)
		if err != nil {
			return data
		}
		maskedStr := security.MaskJSONString(string(jsonBytes))
		var result map[string]interface{}
		if err := json.Unmarshal([]byte(maskedStr), &result); err != nil {
			return maskedStr
		}
		return result
	}
}

func maskArgs(args ...interface{}) []interface{} {
	if !config.AppConfig.Logging.EnableSensitiveMasking {
		return args
	}

	maskedArgs := make([]interface{}, len(args))
	for i, arg := range args {
		switch v := arg.(type) {
		case string:
			maskedArgs[i] = security.MaskString(v)
		case error:
			maskedArgs[i] = maskError(v)
		default:
			maskedArgs[i] = maskInterface(v, "")
		}
	}
	return maskedArgs
}

func maskError(err error) error {
	if err == nil {
		return nil
	}

	maskedMsg := security.MaskString(err.Error())
	return fmt.Errorf("%s", maskedMsg)
}

func GetLogger() *zap.Logger {
	return logger
}

func GetSugarLogger() *zap.SugaredLogger {
	return sugar
}

func Sync() {
	_ = logger.Sync()
	_ = sugar.Sync()
}

func Debug(msg string, fields ...zapcore.Field) {
	logger.Debug(maskMessage(msg), maskFields(fields...)...)
}

func Info(msg string, fields ...zapcore.Field) {
	logger.Info(maskMessage(msg), maskFields(fields...)...)
}

func Warn(msg string, fields ...zapcore.Field) {
	logger.Warn(maskMessage(msg), maskFields(fields...)...)
}

func Error(msg string, fields ...zapcore.Field) {
	logger.Error(maskMessage(msg), maskFields(fields...)...)
}

func DPanic(msg string, fields ...zapcore.Field) {
	logger.DPanic(maskMessage(msg), maskFields(fields...)...)
}

func Panic(msg string, fields ...zapcore.Field) {
	logger.Panic(maskMessage(msg), maskFields(fields...)...)
}

func Fatal(msg string, fields ...zapcore.Field) {
	logger.Fatal(maskMessage(msg), maskFields(fields...)...)
}

func Debugf(template string, args ...interface{}) {
	sugar.Debugf(maskMessage(template), maskArgs(args...)...)
}

func Infof(template string, args ...interface{}) {
	sugar.Infof(maskMessage(template), maskArgs(args...)...)
}

func Warnf(template string, args ...interface{}) {
	sugar.Warnf(maskMessage(template), maskArgs(args...)...)
}

func Errorf(template string, args ...interface{}) {
	sugar.Errorf(maskMessage(template), maskArgs(args...)...)
}

func DPanicf(template string, args ...interface{}) {
	sugar.DPanicf(maskMessage(template), maskArgs(args...)...)
}

func Panicf(template string, args ...interface{}) {
	sugar.Panicf(maskMessage(template), maskArgs(args...)...)
}

func Fatalf(template string, args ...interface{}) {
	sugar.Fatalf(maskMessage(template), maskArgs(args...)...)
}

func Debugw(msg string, keysAndValues ...interface{}) {
	maskedKV := maskKeyValuePairs(keysAndValues...)
	sugar.Debugw(maskMessage(msg), maskedKV...)
}

func Infow(msg string, keysAndValues ...interface{}) {
	maskedKV := maskKeyValuePairs(keysAndValues...)
	sugar.Infow(maskMessage(msg), maskedKV...)
}

func Warnw(msg string, keysAndValues ...interface{}) {
	maskedKV := maskKeyValuePairs(keysAndValues...)
	sugar.Warnw(maskMessage(msg), maskedKV...)
}

func Errorw(msg string, keysAndValues ...interface{}) {
	maskedKV := maskKeyValuePairs(keysAndValues...)
	sugar.Errorw(maskMessage(msg), maskedKV...)
}

func DPanicw(msg string, keysAndValues ...interface{}) {
	maskedKV := maskKeyValuePairs(keysAndValues...)
	sugar.DPanicw(maskMessage(msg), maskedKV...)
}

func Panicw(msg string, keysAndValues ...interface{}) {
	maskedKV := maskKeyValuePairs(keysAndValues...)
	sugar.Panicw(maskMessage(msg), maskedKV...)
}

func Fatalw(msg string, keysAndValues ...interface{}) {
	maskedKV := maskKeyValuePairs(keysAndValues...)
	sugar.Fatalw(maskMessage(msg), maskedKV...)
}

func maskKeyValuePairs(keysAndValues ...interface{}) []interface{} {
	if !config.AppConfig.Logging.EnableSensitiveMasking {
		return keysAndValues
	}

	if len(keysAndValues)%2 != 0 {
		return keysAndValues
	}

	masked := make([]interface{}, len(keysAndValues))
	for i := 0; i < len(keysAndValues); i += 2 {
		key, ok := keysAndValues[i].(string)
		if !ok {
			masked[i] = keysAndValues[i]
			if i+1 < len(keysAndValues) {
				masked[i+1] = maskInterface(keysAndValues[i+1], "")
			}
			continue
		}

		masked[i] = key
		if i+1 < len(keysAndValues) {
			masked[i+1] = maskInterface(keysAndValues[i+1], key)
		}
	}

	return masked
}
