"""
兴趣衰减动态校准模块（Dynamic Interest Decay Calibration）
实现动态调整的兴趣衰减算法，替代传统的固定衰减率

核心概念：
传统的兴趣衰减使用固定的衰减率（如每天衰减0.05），但实际用户兴趣的变化是非线性的：
1. 活跃用户的兴趣衰减更慢
2. 强兴趣衰减更慢
3. 某些兴趣有周期性（如周末兴趣）
4. 正反馈（点击、购买）会减慢衰减
5. 负反馈（忽略、跳过）会加快衰减

本模块提供多种动态衰减策略：
1. 活跃度加权衰减（Activity-Weighted Decay）
2. 强度自适应衰减（Strength-Adaptive Decay）
3. 周期性衰减（Periodic Decay）
4. 反馈驱动衰减（Feedback-Driven Decay）
5. 混合衰减策略（Hybrid Decay Strategy）
"""

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

import numpy as np

from ml_service.config import settings
from ml_service.logger import logger


class DecayStrategyType(Enum):
    """
    衰减策略类型
    """
    FIXED = "fixed"
    ACTIVITY_WEIGHTED = "activity_weighted"
    STRENGTH_ADAPTIVE = "strength_adaptive"
    PERIODIC = "periodic"
    FEEDBACK_DRIVEN = "feedback_driven"
    HYBRID = "hybrid"


class FeedbackType(Enum):
    """
    反馈类型
    """
    POSITIVE_CLICK = "positive_click"
    POSITIVE_PURCHASE = "positive_purchase"
    POSITIVE_LIKE = "positive_like"
    POSITIVE_SHARE = "positive_share"
    POSITIVE_LONG_VIEW = "positive_long_view"
    
    NEGATIVE_SKIP = "negative_skip"
    NEGATIVE_DISLIKE = "negative_dislike"
    NEGATIVE_SHORT_VIEW = "negative_short_view"
    NEGATIVE_REPORT = "negative_report"
    
    NEUTRAL = "neutral"


@dataclass
class InterestDecayConfig:
    """
    兴趣衰减配置
    """
    base_decay_rate: float = 0.05
    min_decay_rate: float = 0.005
    max_decay_rate: float = 0.3
    
    activity_weight: float = 0.3
    strength_weight: float = 0.3
    feedback_weight: float = 0.4
    
    activity_threshold: int = 5
    strength_threshold: float = 0.7
    
    positive_feedback_bonus: float = 0.5
    negative_feedback_penalty: float = 2.0
    
    periodic_amplitude: float = 0.2
    periodic_period_days: float = 7.0
    
    long_term_decay_multiplier: float = 0.5
    short_term_decay_multiplier: float = 1.5
    
    half_life_days: float = 30.0
    
    strategy: DecayStrategyType = DecayStrategyType.HYBRID


@dataclass
class DecayState:
    """
    衰减状态
    """
    interest_id: str
    
    last_decayed_at: datetime
    last_accessed_at: Optional[datetime] = None
    last_feedback_at: Optional[datetime] = None
    
    current_decay_rate: float = 0.05
    effective_decay_rate: float = 0.05
    
    consecutive_positive_feedbacks: int = 0
    consecutive_negative_feedbacks: int = 0
    total_feedback_count: int = 0
    
    activity_score: float = 0.5
    strength_score: float = 0.5
    feedback_score: float = 0.5
    
    periodic_phase: float = 0.0
    
    decay_history: List[Dict[str, Any]] = field(default_factory=list)
    feedback_history: List[Dict[str, Any]] = field(default_factory=list)
    
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DecayResult:
    """
    衰减计算结果
    """
    original_score: float
    decayed_score: float
    
    decay_amount: float
    decay_rate: float
    effective_decay_rate: float
    
    time_since_last_decay_days: float
    
    activity_factor: float = 1.0
    strength_factor: float = 1.0
    feedback_factor: float = 1.0
    periodic_factor: float = 1.0
    
    factors_breakdown: Dict[str, float] = field(default_factory=dict)
    
    strategy_used: DecayStrategyType = DecayStrategyType.HYBRID


class BaseDecayStrategy(ABC):
    """
    衰减策略基类
    """
    
    def __init__(self, config: InterestDecayConfig = None):
        self.config = config or InterestDecayConfig()
    
    @abstractmethod
    def calculate_effective_rate(
        self,
        state: DecayState,
        interest_score: float,
        context: Dict[str, Any] = None
    ) -> float:
        """
        计算有效衰减率
        
        Args:
            state: 衰减状态
            interest_score: 当前兴趣分数
            context: 上下文信息
            
        Returns:
            有效衰减率
        """
        pass
    
    @abstractmethod
    def apply_decay(
        self,
        state: DecayState,
        interest_score: float,
        time_days: float,
        context: Dict[str, Any] = None
    ) -> DecayResult:
        """
        应用衰减
        
        Args:
            state: 衰减状态
            interest_score: 当前兴趣分数
            time_days: 衰减时间（天）
            context: 上下文信息
            
        Returns:
            DecayResult
        """
        pass


class FixedDecayStrategy(BaseDecayStrategy):
    """
    固定衰减策略
    传统的固定衰减率
    """
    
    def calculate_effective_rate(
        self,
        state: DecayState,
        interest_score: float,
        context: Dict[str, Any] = None
    ) -> float:
        return self.config.base_decay_rate
    
    def apply_decay(
        self,
        state: DecayState,
        interest_score: float,
        time_days: float,
        context: Dict[str, Any] = None
    ) -> DecayResult:
        effective_rate = self.calculate_effective_rate(state, interest_score, context)
        
        decay_factor = math.exp(-effective_rate * time_days)
        decayed_score = interest_score * decay_factor
        decay_amount = interest_score - decayed_score
        
        return DecayResult(
            original_score=interest_score,
            decayed_score=decayed_score,
            decay_amount=decay_amount,
            decay_rate=self.config.base_decay_rate,
            effective_decay_rate=effective_rate,
            time_since_last_decay_days=time_days,
            strategy_used=DecayStrategyType.FIXED,
            factors_breakdown={
                "base_decay": decay_factor
            }
        )


class ActivityWeightedDecayStrategy(BaseDecayStrategy):
    """
    活跃度加权衰减策略
    活跃用户的兴趣衰减更慢
    """
    
    def calculate_effective_rate(
        self,
        state: DecayState,
        interest_score: float,
        context: Dict[str, Any] = None
    ) -> float:
        """
        计算有效衰减率：
        - 活跃度越高，衰减越慢
        - 活跃度越低，衰减越快
        """
        base_rate = self.config.base_decay_rate
        
        activity = state.activity_score
        
        activity_factor = 1.0 - self.config.activity_weight * (activity - 0.5) * 2.0
        
        effective_rate = base_rate * activity_factor
        
        effective_rate = max(
            self.config.min_decay_rate,
            min(self.config.max_decay_rate, effective_rate)
        )
        
        return effective_rate
    
    def apply_decay(
        self,
        state: DecayState,
        interest_score: float,
        time_days: float,
        context: Dict[str, Any] = None
    ) -> DecayResult:
        base_rate = self.config.base_decay_rate
        effective_rate = self.calculate_effective_rate(state, interest_score, context)
        
        activity_factor = effective_rate / base_rate if base_rate > 0 else 1.0
        
        decay_factor = math.exp(-effective_rate * time_days)
        decayed_score = interest_score * decay_factor
        decay_amount = interest_score - decayed_score
        
        return DecayResult(
            original_score=interest_score,
            decayed_score=decayed_score,
            decay_amount=decay_amount,
            decay_rate=base_rate,
            effective_decay_rate=effective_rate,
            time_since_last_decay_days=time_days,
            activity_factor=activity_factor,
            strategy_used=DecayStrategyType.ACTIVITY_WEIGHTED,
            factors_breakdown={
                "activity_factor": activity_factor,
                "activity_score": state.activity_score,
                "effective_decay": decay_factor
            }
        )


class StrengthAdaptiveDecayStrategy(BaseDecayStrategy):
    """
    强度自适应衰减策略
    强兴趣衰减更慢，弱兴趣衰减更快
    """
    
    def calculate_effective_rate(
        self,
        state: DecayState,
        interest_score: float,
        context: Dict[str, Any] = None
    ) -> float:
        """
        计算有效衰减率：
        - 兴趣强度越高，衰减越慢
        - 兴趣强度越低，衰减越快
        """
        base_rate = self.config.base_decay_rate
        
        strength = max(0.0, min(1.0, interest_score))
        
        strength_factor = 1.0 - self.config.strength_weight * (strength - 0.5) * 2.0
        
        if interest_score < 0.3:
            strength_factor *= 1.5
        elif interest_score > 0.8:
            strength_factor *= 0.7
        
        effective_rate = base_rate * strength_factor
        
        effective_rate = max(
            self.config.min_decay_rate,
            min(self.config.max_decay_rate, effective_rate)
        )
        
        return effective_rate
    
    def apply_decay(
        self,
        state: DecayState,
        interest_score: float,
        time_days: float,
        context: Dict[str, Any] = None
    ) -> DecayResult:
        base_rate = self.config.base_decay_rate
        effective_rate = self.calculate_effective_rate(state, interest_score, context)
        
        strength_factor = effective_rate / base_rate if base_rate > 0 else 1.0
        
        decay_factor = math.exp(-effective_rate * time_days)
        decayed_score = interest_score * decay_factor
        decay_amount = interest_score - decayed_score
        
        return DecayResult(
            original_score=interest_score,
            decayed_score=decayed_score,
            decay_amount=decay_amount,
            decay_rate=base_rate,
            effective_decay_rate=effective_rate,
            time_since_last_decay_days=time_days,
            strength_factor=strength_factor,
            strategy_used=DecayStrategyType.STRENGTH_ADAPTIVE,
            factors_breakdown={
                "strength_factor": strength_factor,
                "interest_strength": interest_score,
                "effective_decay": decay_factor
            }
        )


class PeriodicDecayStrategy(BaseDecayStrategy):
    """
    周期性衰减策略
    某些兴趣有周期性变化（如周末兴趣、季节性兴趣）
    """
    
    def calculate_effective_rate(
        self,
        state: DecayState,
        interest_score: float,
        context: Dict[str, Any] = None
    ) -> float:
        """
        计算有效衰减率：
        - 考虑周期性因素
        - 周期内某些时间衰减更慢（如周末）
        """
        base_rate = self.config.base_decay_rate
        
        now = datetime.now()
        day_of_week = now.weekday()
        
        is_weekend = day_of_week >= 5
        
        periodic_factor = 1.0
        
        if context and 'time_features' in context:
            time_features = context['time_features']
            hour = time_features.get('hour', now.hour)
            
            if 18 <= hour <= 23:
                periodic_factor = 0.8
        
        if is_weekend:
            periodic_factor = 0.7
        
        effective_rate = base_rate * periodic_factor
        
        effective_rate = max(
            self.config.min_decay_rate,
            min(self.config.max_decay_rate, effective_rate)
        )
        
        return effective_rate
    
    def apply_decay(
        self,
        state: DecayState,
        interest_score: float,
        time_days: float,
        context: Dict[str, Any] = None
    ) -> DecayResult:
        base_rate = self.config.base_decay_rate
        effective_rate = self.calculate_effective_rate(state, interest_score, context)
        
        periodic_factor = effective_rate / base_rate if base_rate > 0 else 1.0
        
        decay_factor = math.exp(-effective_rate * time_days)
        decayed_score = interest_score * decay_factor
        decay_amount = interest_score - decayed_score
        
        return DecayResult(
            original_score=interest_score,
            decayed_score=decayed_score,
            decay_amount=decay_amount,
            decay_rate=base_rate,
            effective_decay_rate=effective_rate,
            time_since_last_decay_days=time_days,
            periodic_factor=periodic_factor,
            strategy_used=DecayStrategyType.PERIODIC,
            factors_breakdown={
                "periodic_factor": periodic_factor,
                "effective_decay": decay_factor
            }
        )


class FeedbackDrivenDecayStrategy(BaseDecayStrategy):
    """
    反馈驱动衰减策略
    基于用户的正负反馈动态调整衰减率
    """
    
    FEEDBACK_WEIGHTS = {
        FeedbackType.POSITIVE_CLICK: 0.3,
        FeedbackType.POSITIVE_PURCHASE: 1.0,
        FeedbackType.POSITIVE_LIKE: 0.5,
        FeedbackType.POSITIVE_SHARE: 0.7,
        FeedbackType.POSITIVE_LONG_VIEW: 0.4,
        
        FeedbackType.NEGATIVE_SKIP: 0.5,
        FeedbackType.NEGATIVE_DISLIKE: 1.0,
        FeedbackType.NEGATIVE_SHORT_VIEW: 0.3,
        FeedbackType.NEGATIVE_REPORT: 2.0,
        
        FeedbackType.NEUTRAL: 0.0,
    }
    
    def record_feedback(
        self,
        state: DecayState,
        feedback_type: FeedbackType,
        context: Dict[str, Any] = None
    ) -> None:
        """
        记录用户反馈
        
        Args:
            state: 衰减状态
            feedback_type: 反馈类型
            context: 上下文
        """
        weight = self.FEEDBACK_WEIGHTS.get(feedback_type, 0.0)
        
        is_positive = feedback_type.value.startswith('positive')
        is_negative = feedback_type.value.startswith('negative')
        
        if is_positive:
            state.consecutive_positive_feedbacks += 1
            state.consecutive_negative_feedbacks = 0
            
            bonus = weight * self.config.positive_feedback_bonus
            state.feedback_score = min(1.0, state.feedback_score + bonus)
            
        elif is_negative:
            state.consecutive_negative_feedbacks += 1
            state.consecutive_positive_feedbacks = 0
            
            penalty = weight * self.config.negative_feedback_penalty
            state.feedback_score = max(0.0, state.feedback_score - penalty)
        
        state.last_feedback_at = datetime.now()
        state.total_feedback_count += 1
        
        state.feedback_history.append({
            "feedback_type": feedback_type.value,
            "weight": weight,
            "timestamp": datetime.now().isoformat(),
            "feedback_score_after": state.feedback_score,
            "context": context or {}
        })
        
        max_history = 100
        if len(state.feedback_history) > max_history:
            state.feedback_history = state.feedback_history[-max_history:]
        
        logger.debug(
            f"Recorded feedback: {feedback_type.value}, "
            f"feedback_score: {state.feedback_score:.3f}"
        )
    
    def calculate_effective_rate(
        self,
        state: DecayState,
        interest_score: float,
        context: Dict[str, Any] = None
    ) -> float:
        """
        计算有效衰减率：
        - 正反馈减慢衰减
        - 负反馈加快衰减
        """
        base_rate = self.config.base_decay_rate
        
        feedback_score = state.feedback_score
        
        feedback_factor = 1.0 - self.config.feedback_weight * (feedback_score - 0.5) * 2.0
        
        if state.consecutive_positive_feedbacks >= 3:
            feedback_factor *= 0.7
        
        if state.consecutive_negative_feedbacks >= 3:
            feedback_factor *= 1.5
        
        effective_rate = base_rate * feedback_factor
        
        effective_rate = max(
            self.config.min_decay_rate,
            min(self.config.max_decay_rate, effective_rate)
        )
        
        return effective_rate
    
    def apply_decay(
        self,
        state: DecayState,
        interest_score: float,
        time_days: float,
        context: Dict[str, Any] = None
    ) -> DecayResult:
        base_rate = self.config.base_decay_rate
        effective_rate = self.calculate_effective_rate(state, interest_score, context)
        
        feedback_factor = effective_rate / base_rate if base_rate > 0 else 1.0
        
        decay_factor = math.exp(-effective_rate * time_days)
        decayed_score = interest_score * decay_factor
        decay_amount = interest_score - decayed_score
        
        return DecayResult(
            original_score=interest_score,
            decayed_score=decayed_score,
            decay_amount=decay_amount,
            decay_rate=base_rate,
            effective_decay_rate=effective_rate,
            time_since_last_decay_days=time_days,
            feedback_factor=feedback_factor,
            strategy_used=DecayStrategyType.FEEDBACK_DRIVEN,
            factors_breakdown={
                "feedback_factor": feedback_factor,
                "feedback_score": state.feedback_score,
                "consecutive_positive": state.consecutive_positive_feedbacks,
                "consecutive_negative": state.consecutive_negative_feedbacks,
                "effective_decay": decay_factor
            }
        )


class HybridDecayStrategy(BaseDecayStrategy):
    """
    混合衰减策略
    综合所有策略的优点
    """
    
    def __init__(self, config: InterestDecayConfig = None):
        super().__init__(config)
        
        self.activity_strategy = ActivityWeightedDecayStrategy(config)
        self.strength_strategy = StrengthAdaptiveDecayStrategy(config)
        self.periodic_strategy = PeriodicDecayStrategy(config)
        self.feedback_strategy = FeedbackDrivenDecayStrategy(config)
    
    def calculate_effective_rate(
        self,
        state: DecayState,
        interest_score: float,
        context: Dict[str, Any] = None
    ) -> float:
        """
        计算混合有效衰减率
        综合活跃度、强度、周期性、反馈四个因素
        """
        base_rate = self.config.base_decay_rate
        
        activity_rate = self.activity_strategy.calculate_effective_rate(state, interest_score, context)
        strength_rate = self.strength_strategy.calculate_effective_rate(state, interest_score, context)
        periodic_rate = self.periodic_strategy.calculate_effective_rate(state, interest_score, context)
        feedback_rate = self.feedback_strategy.calculate_effective_rate(state, interest_score, context)
        
        activity_factor = activity_rate / base_rate if base_rate > 0 else 1.0
        strength_factor = strength_rate / base_rate if base_rate > 0 else 1.0
        periodic_factor = periodic_rate / base_rate if base_rate > 0 else 1.0
        feedback_factor = feedback_rate / base_rate if base_rate > 0 else 1.0
        
        combined_factor = (
            activity_factor * self.config.activity_weight +
            strength_factor * self.config.strength_weight +
            periodic_factor * 0.1 +
            feedback_factor * self.config.feedback_weight
        )
        
        effective_rate = base_rate * combined_factor
        
        effective_rate = max(
            self.config.min_decay_rate,
            min(self.config.max_decay_rate, effective_rate)
        )
        
        return effective_rate
    
    def apply_decay(
        self,
        state: DecayState,
        interest_score: float,
        time_days: float,
        context: Dict[str, Any] = None
    ) -> DecayResult:
        base_rate = self.config.base_decay_rate
        effective_rate = self.calculate_effective_rate(state, interest_score, context)
        
        activity_rate = self.activity_strategy.calculate_effective_rate(state, interest_score, context)
        strength_rate = self.strength_strategy.calculate_effective_rate(state, interest_score, context)
        periodic_rate = self.periodic_strategy.calculate_effective_rate(state, interest_score, context)
        feedback_rate = self.feedback_strategy.calculate_effective_rate(state, interest_score, context)
        
        activity_factor = activity_rate / base_rate if base_rate > 0 else 1.0
        strength_factor = strength_rate / base_rate if base_rate > 0 else 1.0
        periodic_factor = periodic_rate / base_rate if base_rate > 0 else 1.0
        feedback_factor = feedback_rate / base_rate if base_rate > 0 else 1.0
        
        decay_factor = math.exp(-effective_rate * time_days)
        decayed_score = interest_score * decay_factor
        decay_amount = interest_score - decayed_score
        
        return DecayResult(
            original_score=interest_score,
            decayed_score=decayed_score,
            decay_amount=decay_amount,
            decay_rate=base_rate,
            effective_decay_rate=effective_rate,
            time_since_last_decay_days=time_days,
            activity_factor=activity_factor,
            strength_factor=strength_factor,
            periodic_factor=periodic_factor,
            feedback_factor=feedback_factor,
            strategy_used=DecayStrategyType.HYBRID,
            factors_breakdown={
                "activity_factor": activity_factor,
                "strength_factor": strength_factor,
                "periodic_factor": periodic_factor,
                "feedback_factor": feedback_factor,
                "activity_weight": self.config.activity_weight,
                "strength_weight": self.config.strength_weight,
                "feedback_weight": self.config.feedback_weight,
                "effective_decay": decay_factor
            }
        )
    
    def record_feedback(
        self,
        state: DecayState,
        feedback_type: FeedbackType,
        context: Dict[str, Any] = None
    ) -> None:
        """
        代理到反馈驱动策略
        """
        self.feedback_strategy.record_feedback(state, feedback_type, context)


class DynamicDecayManager:
    """
    动态衰减管理器
    管理所有兴趣的衰减状态和策略
    """
    
    def __init__(self, config: InterestDecayConfig = None):
        self.config = config or InterestDecayConfig()
        
        self.states: Dict[str, DecayState] = {}
        
        if self.config.strategy == DecayStrategyType.FIXED:
            self.strategy = FixedDecayStrategy(self.config)
        elif self.config.strategy == DecayStrategyType.ACTIVITY_WEIGHTED:
            self.strategy = ActivityWeightedDecayStrategy(self.config)
        elif self.config.strategy == DecayStrategyType.STRENGTH_ADAPTIVE:
            self.strategy = StrengthAdaptiveDecayStrategy(self.config)
        elif self.config.strategy == DecayStrategyType.PERIODIC:
            self.strategy = PeriodicDecayStrategy(self.config)
        elif self.config.strategy == DecayStrategyType.FEEDBACK_DRIVEN:
            self.strategy = FeedbackDrivenDecayStrategy(self.config)
        else:
            self.strategy = HybridDecayStrategy(self.config)
        
        self._lock = threading.Lock()
        
        logger.info(
            f"DynamicDecayManager initialized. "
            f"Strategy: {self.config.strategy.value}, "
            f"Base decay rate: {self.config.base_decay_rate}"
        )
    
    def get_or_create_state(
        self,
        interest_id: str,
        initial_score: float = 0.5
    ) -> DecayState:
        """
        获取或创建衰减状态
        
        Args:
            interest_id: 兴趣ID
            initial_score: 初始分数
            
        Returns:
            DecayState
        """
        with self._lock:
            if interest_id not in self.states:
                self.states[interest_id] = DecayState(
                    interest_id=interest_id,
                    last_decayed_at=datetime.now(),
                    current_decay_rate=self.config.base_decay_rate,
                    effective_decay_rate=self.config.base_decay_rate,
                    activity_score=0.5,
                    strength_score=initial_score,
                    feedback_score=0.5,
                )
            
            return self.states[interest_id]
    
    def apply_decay(
        self,
        interest_id: str,
        interest_score: float,
        context: Dict[str, Any] = None
    ) -> DecayResult:
        """
        应用衰减
        
        Args:
            interest_id: 兴趣ID
            interest_score: 当前兴趣分数
            context: 上下文信息
            
        Returns:
            DecayResult
        """
        state = self.get_or_create_state(interest_id, interest_score)
        
        now = datetime.now()
        time_since_last_decay = (now - state.last_decayed_at).total_seconds() / 86400.0
        
        if time_since_last_decay < 0.001:
            return DecayResult(
                original_score=interest_score,
                decayed_score=interest_score,
                decay_amount=0.0,
                decay_rate=state.current_decay_rate,
                effective_decay_rate=state.effective_decay_rate,
                time_since_last_decay_days=time_since_last_decay,
                strategy_used=self.config.strategy
            )
        
        result = self.strategy.apply_decay(
            state=state,
            interest_score=interest_score,
            time_days=time_since_last_decay,
            context=context
        )
        
        state.last_decayed_at = now
        state.current_decay_rate = result.decay_rate
        state.effective_decay_rate = result.effective_decay_rate
        state.strength_score = result.decayed_score
        
        state.decay_history.append({
            "timestamp": now.isoformat(),
            "original_score": result.original_score,
            "decayed_score": result.decayed_score,
            "decay_rate": result.effective_decay_rate,
            "time_days": time_since_last_decay,
            "factors": result.factors_breakdown
        })
        
        max_history = 100
        if len(state.decay_history) > max_history:
            state.decay_history = state.decay_history[-max_history:]
        
        logger.debug(
            f"Applied decay for {interest_id}: "
            f"{result.original_score:.4f} -> {result.decayed_score:.4f}, "
            f"rate: {result.effective_decay_rate:.6f}"
        )
        
        return result
    
    def record_feedback(
        self,
        interest_id: str,
        feedback_type: Union[FeedbackType, str],
        context: Dict[str, Any] = None
    ) -> None:
        """
        记录用户反馈
        
        Args:
            interest_id: 兴趣ID
            feedback_type: 反馈类型
            context: 上下文
        """
        if isinstance(feedback_type, str):
            try:
                feedback_type = FeedbackType(feedback_type)
            except ValueError:
                logger.warning(f"Unknown feedback type: {feedback_type}")
                return
        
        state = self.get_or_create_state(interest_id)
        
        if hasattr(self.strategy, 'record_feedback'):
            self.strategy.record_feedback(state, feedback_type, context)
        elif isinstance(self.strategy, HybridDecayStrategy):
            self.strategy.record_feedback(state, feedback_type, context)
        
        state.last_accessed_at = datetime.now()
    
    def update_activity(
        self,
        interest_id: str,
        is_active: bool = True
    ) -> None:
        """
        更新活跃度
        
        Args:
            interest_id: 兴趣ID
            is_active: 是否活跃
        """
        state = self.get_or_create_state(interest_id)
        
        if is_active:
            state.activity_score = min(1.0, state.activity_score + 0.1)
        else:
            state.activity_score = max(0.0, state.activity_score - 0.05)
        
        state.last_accessed_at = datetime.now()
    
    def get_decay_summary(self, interest_id: str) -> Dict[str, Any]:
        """
        获取衰减摘要
        
        Args:
            interest_id: 兴趣ID
            
        Returns:
            摘要字典
        """
        state = self.states.get(interest_id)
        
        if not state:
            return {"interest_id": interest_id, "exists": False}
        
        return {
            "interest_id": interest_id,
            "exists": True,
            "last_decayed_at": state.last_decayed_at.isoformat(),
            "last_accessed_at": state.last_accessed_at.isoformat() if state.last_accessed_at else None,
            "last_feedback_at": state.last_feedback_at.isoformat() if state.last_feedback_at else None,
            "current_decay_rate": state.current_decay_rate,
            "effective_decay_rate": state.effective_decay_rate,
            "activity_score": state.activity_score,
            "strength_score": state.strength_score,
            "feedback_score": state.feedback_score,
            "consecutive_positive_feedbacks": state.consecutive_positive_feedbacks,
            "consecutive_negative_feedbacks": state.consecutive_negative_feedbacks,
            "total_feedback_count": state.total_feedback_count,
            "decay_history_count": len(state.decay_history),
            "strategy": self.config.strategy.value
        }
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取统计信息
        
        Returns:
            统计字典
        """
        if not self.states:
            return {
                "total_interests": 0,
                "strategy": self.config.strategy.value
            }
        
        avg_decay_rate = sum(
            s.effective_decay_rate for s in self.states.values()
        ) / len(self.states)
        
        avg_activity = sum(
            s.activity_score for s in self.states.values()
        ) / len(self.states)
        
        avg_feedback = sum(
            s.feedback_score for s in self.states.values()
        ) / len(self.states)
        
        positive_feedbacks = sum(
            s.consecutive_positive_feedbacks for s in self.states.values()
        )
        
        negative_feedbacks = sum(
            s.consecutive_negative_feedbacks for s in self.states.values()
        )
        
        return {
            "total_interests": len(self.states),
            "strategy": self.config.strategy.value,
            "base_decay_rate": self.config.base_decay_rate,
            "avg_effective_decay_rate": avg_decay_rate,
            "avg_activity_score": avg_activity,
            "avg_feedback_score": avg_feedback,
            "total_positive_feedbacks": positive_feedbacks,
            "total_negative_feedbacks": negative_feedbacks,
            "min_decay_rate": self.config.min_decay_rate,
            "max_decay_rate": self.config.max_decay_rate
        }


default_config = InterestDecayConfig(
    base_decay_rate=getattr(settings, 'INTEREST_DECAY_BASE_RATE', 0.05),
    min_decay_rate=getattr(settings, 'INTEREST_DECAY_MIN_RATE', 0.005),
    max_decay_rate=getattr(settings, 'INTEREST_DECAY_MAX_RATE', 0.3),
    activity_weight=getattr(settings, 'INTEREST_DECAY_ACTIVITY_WEIGHT', 0.3),
    strength_weight=getattr(settings, 'INTEREST_DECAY_STRENGTH_WEIGHT', 0.3),
    feedback_weight=getattr(settings, 'INTEREST_DECAY_FEEDBACK_WEIGHT', 0.4),
    strategy=DecayStrategyType(getattr(settings, 'INTEREST_DECAY_STRATEGY', 'hybrid'))
)

dynamic_decay_manager = DynamicDecayManager(default_config)
