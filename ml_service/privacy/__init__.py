"""
隐私计算模块（Privacy Module）
提供多种隐私保护和用户画像增强技术：

1. 本地差分隐私（Local Differential Privacy）
   - 拉普拉斯机制（数值型数据）
   - 高斯机制（高维数据）
   - 指数机制（离散选择）
   - 随机响应（敏感问题）
   - 哈希截断（ID保护）

2. 兴趣冷启动一键生成（Cold Start Interest Generation）
   - 人口统计学模板匹配
   - 快速问卷生成
   - 纯冷启动策略
   - 模板仓库

3. 跨场景偏好自动同步（Cross-Scene Preference Sync）
   - 场景映射关系
   - 偏好迁移算法
   - 批量同步
   - 应用到画像

4. 离线智能缓存更新（Intelligent Offline Cache Update）
   - 增量更新
   - 智能预取
   - 混合淘汰策略
   - 用户嵌入缓存
   - 推荐结果缓存

5. 兴趣衰减动态校准（Dynamic Interest Decay Calibration）
   - 活跃度加权衰减
   - 强度自适应衰减
   - 周期性衰减
   - 反馈驱动衰减
   - 混合衰减策略
"""

from .differential_privacy import (
    PrivacyBudget,
    PrivacyResult,
    PrivacyMechanismType,
    LaplaceMechanism,
    GaussianMechanism,
    ExponentialMechanism,
    RandomizedResponseMechanism,
    HashTruncationMechanism,
    PrivacyProtector,
    privacy_protector,
    UserAttributeType,
    UserAttributeProtectionConfig,
    UserAttributeProtector,
    user_attribute_protector,
    UtilityPreservingDP,
    utility_preserving_dp
)

from .cold_start import (
    UserSegment,
    ContentCategory,
    InterestTemplate,
    QuickProfileInput,
    GeneratedProfile,
    InterestTemplateRepository,
    ColdStartGenerator,
    cold_start_generator,
    MultiFeatureCrossTemplate,
    MultiFeatureCrossTemplateRepository,
    ColdStartIterationState,
    InteractionEvent,
    ColdStartIterationManager,
    multi_feature_template_repo,
    cold_start_iteration_manager
)

from .cross_scene_sync import (
    ScenarioType,
    SyncStrategy,
    TransferDirection,
    ScenarioMapping,
    SyncEvent,
    UserSyncState,
    ScenarioMappingRepository,
    CrossSceneSyncEngine,
    cross_scene_sync_engine,
    SyncMessage,
    IncrementalSyncState,
    RealTimeSyncChannel,
    real_time_sync_channel
)

from .intelligent_cache import (
    CacheUpdateStrategy,
    CacheEvictionStrategy,
    CacheStatus,
    CacheEntry,
    UpdateTask,
    PrefetchPrediction,
    CacheStatistics,
    HybridEvictionPolicy,
    IntelligentCacheManager,
    UserEmbeddingCache,
    RecommendationCache,
    user_embedding_cache,
    recommendation_cache
)

from .dynamic_decay import (
    DecayStrategyType,
    FeedbackType,
    InterestDecayConfig,
    DecayState,
    DecayResult,
    BaseDecayStrategy,
    FixedDecayStrategy,
    ActivityWeightedDecayStrategy,
    StrengthAdaptiveDecayStrategy,
    PeriodicDecayStrategy,
    FeedbackDrivenDecayStrategy,
    HybridDecayStrategy,
    DynamicDecayManager,
    default_config,
    dynamic_decay_manager
)

__all__ = [
    "PrivacyBudget",
    "PrivacyResult",
    "PrivacyMechanismType",
    "LaplaceMechanism",
    "GaussianMechanism",
    "ExponentialMechanism",
    "RandomizedResponseMechanism",
    "HashTruncationMechanism",
    "PrivacyProtector",
    "privacy_protector",
    "UserAttributeType",
    "UserAttributeProtectionConfig",
    "UserAttributeProtector",
    "user_attribute_protector",
    "UtilityPreservingDP",
    "utility_preserving_dp",
    
    "UserSegment",
    "ContentCategory",
    "InterestTemplate",
    "QuickProfileInput",
    "GeneratedProfile",
    "InterestTemplateRepository",
    "ColdStartGenerator",
    "cold_start_generator",
    "ColdStartIterationManager",
    "cold_start_iteration_manager",
    "MultiFeatureCrossTemplate",
    
    "ScenarioType",
    "SyncStrategy",
    "TransferDirection",
    "ScenarioMapping",
    "SyncEvent",
    "UserSyncState",
    "ScenarioMappingRepository",
    "CrossSceneSyncEngine",
    "cross_scene_sync_engine",
    "RealTimeSyncChannel",
    "real_time_sync_channel",
    
    "CacheUpdateStrategy",
    "CacheEvictionStrategy",
    "CacheStatus",
    "CacheEntry",
    "UpdateTask",
    "PrefetchPrediction",
    "CacheStatistics",
    "HybridEvictionPolicy",
    "IntelligentCacheManager",
    "UserEmbeddingCache",
    "RecommendationCache",
    "user_embedding_cache",
    "recommendation_cache",
    
    "DecayStrategyType",
    "FeedbackType",
    "InterestDecayConfig",
    "DecayState",
    "DecayResult",
    "BaseDecayStrategy",
    "FixedDecayStrategy",
    "ActivityWeightedDecayStrategy",
    "StrengthAdaptiveDecayStrategy",
    "PeriodicDecayStrategy",
    "FeedbackDrivenDecayStrategy",
    "HybridDecayStrategy",
    "DynamicDecayManager",
    "default_config",
    "dynamic_decay_manager"
]
