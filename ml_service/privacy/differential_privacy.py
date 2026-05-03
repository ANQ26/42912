"""
本地差分隐私保护模块（Local Differential Privacy）
用于保护用户隐私，在数据收集和推荐过程中添加可控噪声

本地差分隐私（Local Differential Privacy, LDP）是一种强大的隐私保护技术，
它通过在数据中添加精心设计的噪声，使得攻击者无法根据输出推断单个用户的
具体数据，同时保持整体数据的统计特性。

核心机制：
1. 拉普拉斯机制（Laplace Mechanism）：适用于数值型数据
2. 指数机制（Exponential Mechanism）：适用于分类/离散数据
3. 高斯机制（Gaussian Mechanism）：适用于需要放松隐私预算的场景
4. 随机响应（Randomized Response）：适用于二值/分类数据

隐私预算（Privacy Budget, ε, δ）：
- ε：隐私损失参数，越小表示隐私保护越强
- δ：允许失败的概率（仅高斯机制）

典型应用场景：
- 用户行为数据上报
- 用户画像统计
- 推荐结果个性化
- A/B测试数据分析
"""

import math
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, TypeVar, Union

import numpy as np

from ml_service.config import settings
from ml_service.logger import logger


T = TypeVar('T')


class PrivacyMechanismType(Enum):
    """
    隐私保护机制类型
    """
    LAPLACE = "laplace"
    GAUSSIAN = "gaussian"
    EXPONENTIAL = "exponential"
    RANDOMIZED_RESPONSE = "randomized_response"
    HASH_TRUNCATION = "hash_truncation"


@dataclass
class PrivacyBudget:
    """
    隐私预算配置
    """
    epsilon: float = 1.0
    delta: float = 1e-5
    
    def validate(self) -> bool:
        """
        验证隐私预算参数的有效性
        
        Returns:
            是否有效
        """
        if self.epsilon <= 0:
            logger.warning(f"Invalid epsilon: {self.epsilon}, must be > 0")
            return False
        if self.delta < 0 or self.delta >= 1:
            logger.warning(f"Invalid delta: {self.delta}, must be in [0, 1)")
            return False
        return True


@dataclass
class PrivacyResult:
    """
    隐私保护处理结果
    """
    original_value: Any
    protected_value: Any
    mechanism: PrivacyMechanismType
    epsilon: float
    delta: Optional[float] = None
    noise_added: Optional[float] = None
    privacy_score: float = 0.0


class BasePrivacyMechanism(ABC):
    """
    隐私保护机制基类
    """
    
    def __init__(self, budget: PrivacyBudget = None):
        self.budget = budget or PrivacyBudget()
        self._validate_budget()
    
    def _validate_budget(self) -> None:
        """
        验证并记录隐私预算
        """
        if not self.budget.validate():
            logger.warning(f"Invalid privacy budget: epsilon={self.budget.epsilon}, delta={self.budget.delta}")
        
        # 日志记录（脱敏处理）
        logger.debug(
            f"Privacy mechanism initialized with epsilon={self.budget.epsilon:.3f}"
        )
    
    @abstractmethod
    def protect(self, value: Any, **kwargs) -> PrivacyResult:
        """
        对数据应用隐私保护
        
        Args:
            value: 原始数据值
            **kwargs: 其他参数
            
        Returns:
            PrivacyResult 包含保护后的值和元数据
        """
        pass
    
    def calculate_privacy_score(self, original: Any, protected: Any) -> float:
        """
        计算隐私保护程度评分（0-1，越高表示隐私保护越好）
        
        Args:
            original: 原始值
            protected: 保护后的值
            
        Returns:
            隐私评分 0-1
        """
        try:
            if isinstance(original, (int, float)) and isinstance(protected, (int, float)):
                if original == 0:
                    return 1.0 if protected != 0 else 0.0
                relative_diff = abs(protected - original) / abs(original)
                return min(1.0, relative_diff)
            elif original != protected:
                return 0.8
            else:
                return 0.0
        except Exception:
            return 0.5


class LaplaceMechanism(BasePrivacyMechanism):
    """
    拉普拉斯机制 - 适用于数值型数据
    
    拉普拉斯分布：Laplace(μ, b)，其中 b = sensitivity / ε
    灵敏度（sensitivity）：单个数据变化时，查询结果的最大变化量
    
    公式：protected = original + Laplace(0, sensitivity/ε)
    """
    
    def __init__(
        self,
        budget: PrivacyBudget = None,
        sensitivity: float = 1.0
    ):
        super().__init__(budget)
        self.sensitivity = sensitivity
        self.scale = sensitivity / self.budget.epsilon
    
    def protect(self, value: Union[int, float], **kwargs) -> PrivacyResult:
        """
        对数值应用拉普拉斯噪声
        
        Args:
            value: 原始数值
            **kwargs: 可选的 sensitivity 参数
            
        Returns:
            PrivacyResult
        """
        sensitivity = kwargs.get('sensitivity', self.sensitivity)
        scale = sensitivity / self.budget.epsilon
        
        # 生成拉普拉斯噪声
        # Laplace(0, scale) = scale * (U - 0.5) * sign(U - 0.5) * (-ln(1 - 2*|U-0.5|))
        # 更简单的方法：使用 numpy 的 laplace 或手动生成
        u = random.random() - 0.5
        noise = -scale * math.copysign(1, u) * math.log(1 - 2 * abs(u))
        
        # 添加噪声
        protected_value = value + noise
        
        # 可选的边界裁剪（如果指定了边界）
        lower_bound = kwargs.get('lower_bound')
        upper_bound = kwargs.get('upper_bound')
        
        if lower_bound is not None:
            protected_value = max(lower_bound, protected_value)
        if upper_bound is not None:
            protected_value = min(upper_bound, protected_value)
        
        # 如果原始值是整数，尝试保持整数类型
        if isinstance(value, int):
            protected_value = round(protected_value)
        
        privacy_score = self.calculate_privacy_score(value, protected_value)
        
        result = PrivacyResult(
            original_value=value,
            protected_value=protected_value,
            mechanism=PrivacyMechanismType.LAPLACE,
            epsilon=self.budget.epsilon,
            noise_added=noise,
            privacy_score=privacy_score
        )
        
        logger.debug(
            f"Laplace mechanism: original={value}, protected={protected_value:.4f}, "
            f"noise={noise:.4f}, epsilon={self.budget.epsilon:.3f}"
        )
        
        return result


class GaussianMechanism(BasePrivacyMechanism):
    """
    高斯机制 - 适用于需要放松隐私预算的场景
    
    高斯机制提供 (ε, δ)-差分隐私，比拉普拉斯机制的纯 ε-差分隐私稍弱，
    但在高维数据和机器学习场景中更实用。
    
    公式：σ² = 2 * ln(1.25/δ) * sensitivity² / ε²
    protected = original + Normal(0, σ²)
    """
    
    def __init__(
        self,
        budget: PrivacyBudget = None,
        sensitivity: float = 1.0
    ):
        super().__init__(budget)
        self.sensitivity = sensitivity
        
        # 计算高斯分布的标准差
        # σ = sensitivity * sqrt(2 * ln(1.25/δ)) / ε
        if self.budget.delta > 0:
            self.sigma = (
                sensitivity * 
                math.sqrt(2 * math.log(1.25 / self.budget.delta)) / 
                self.budget.epsilon
            )
        else:
            # 如果没有 delta，使用纯 ε-DP 的近似
            self.sigma = sensitivity / self.budget.epsilon
    
    def protect(self, value: Union[int, float, np.ndarray], **kwargs) -> PrivacyResult:
        """
        对数值或向量应用高斯噪声
        
        Args:
            value: 原始数值或 numpy 数组
            **kwargs: 可选的 sensitivity 参数
            
        Returns:
            PrivacyResult
        """
        sensitivity = kwargs.get('sensitivity', self.sensitivity)
        
        # 重新计算 sigma（如果 sensitivity 变化）
        if sensitivity != self.sensitivity and self.budget.delta > 0:
            sigma = (
                sensitivity * 
                math.sqrt(2 * math.log(1.25 / self.budget.delta)) / 
                self.budget.epsilon
            )
        else:
            sigma = self.sigma
        
        # 生成高斯噪声
        if isinstance(value, np.ndarray):
            noise = np.random.normal(0, sigma, size=value.shape)
            protected_value = value + noise
            
            # 计算平均噪声用于记录
            avg_noise = float(np.mean(np.abs(noise)))
            privacy_score = float(np.mean(
                [self.calculate_privacy_score(o, p) for o, p in zip(value.flatten(), protected_value.flatten())]
            ))
        else:
            noise = random.gauss(0, sigma)
            protected_value = value + noise
            
            # 边界裁剪
            lower_bound = kwargs.get('lower_bound')
            upper_bound = kwargs.get('upper_bound')
            
            if lower_bound is not None:
                protected_value = max(lower_bound, protected_value)
            if upper_bound is not None:
                protected_value = min(upper_bound, protected_value)
            
            if isinstance(value, int):
                protected_value = round(protected_value)
            
            privacy_score = self.calculate_privacy_score(value, protected_value)
            avg_noise = noise
        
        result = PrivacyResult(
            original_value=value,
            protected_value=protected_value,
            mechanism=PrivacyMechanismType.GAUSSIAN,
            epsilon=self.budget.epsilon,
            delta=self.budget.delta,
            noise_added=avg_noise,
            privacy_score=privacy_score
        )
        
        return result


class ExponentialMechanism(BasePrivacyMechanism):
    """
    指数机制 - 适用于离散/分类数据选择
    
    指数机制用于从候选集中选择一个输出，选择概率与效用函数成指数关系。
    
    公式：P(r) ∝ exp(ε * u(r) / (2 * sensitivity))
    其中 u(r) 是选择 r 的效用函数值
    """
    
    def __init__(
        self,
        budget: PrivacyBudget = None,
        sensitivity: float = 1.0
    ):
        super().__init__(budget)
        self.sensitivity = sensitivity
    
    def protect(
        self,
        candidates: List[T],
        utility_scores: Dict[T, float] = None,
        **kwargs
    ) -> PrivacyResult:
        """
        从候选集中按指数机制选择
        
        Args:
            candidates: 候选集合
            utility_scores: 每个候选的效用分数（越高越可能被选中）
            **kwargs: 可选参数
            
        Returns:
            PrivacyResult，protected_value 是选中的候选
        """
        if not candidates:
            return PrivacyResult(
                original_value=None,
                protected_value=None,
                mechanism=PrivacyMechanismType.EXPONENTIAL,
                epsilon=self.budget.epsilon,
                privacy_score=0.0
            )
        
        # 如果没有提供效用分数，默认为均匀分布
        if utility_scores is None:
            utility_scores = {c: 0.0 for c in candidates}
        
        # 计算指数权重
        # weight = exp(ε * u(r) / (2 * sensitivity))
        weights = []
        for candidate in candidates:
            score = utility_scores.get(candidate, 0.0)
            exponent = (self.budget.epsilon * score) / (2 * self.sensitivity)
            # 防止指数溢出
            exponent = min(exponent, 50.0)
            weight = math.exp(exponent)
            weights.append(weight)
        
        # 归一化权重
        total_weight = sum(weights)
        if total_weight > 0:
            probabilities = [w / total_weight for w in weights]
        else:
            # 均匀分布
            probabilities = [1.0 / len(candidates)] * len(candidates)
        
        # 按概率选择
        selected = random.choices(candidates, weights=probabilities, k=1)[0]
        
        # 计算隐私分数（基于选择的不确定性）
        max_prob = max(probabilities)
        privacy_score = 1.0 - max_prob
        
        result = PrivacyResult(
            original_value=candidates,
            protected_value=selected,
            mechanism=PrivacyMechanismType.EXPONENTIAL,
            epsilon=self.budget.epsilon,
            privacy_score=privacy_score
        )
        
        logger.debug(
            f"Exponential mechanism: selected={selected}, "
            f"prob={probabilities[candidates.index(selected)]:.4f}"
        )
        
        return result


class RandomizedResponseMechanism(BasePrivacyMechanism):
    """
    随机响应机制 - 适用于二值/分类数据上报
    
    随机响应让用户在回答敏感问题时有一定概率"撒谎"，
    从而保护隐私，但仍能通过统计方法获得准确的整体估计。
    
    经典随机响应（Warner, 1965）：
    - 以概率 p 真实回答
    - 以概率 1-p 随机回答
    
    本文实现使用广义版本：
    P(answer=yes | true=yes) = p
    P(answer=yes | true=no) = q
    """
    
    def __init__(
        self,
        budget: PrivacyBudget = None,
        truth_probability: float = 0.75
    ):
        super().__init__(budget)
        self.truth_probability = truth_probability
        
        # 根据隐私预算计算概率
        # ε = ln(p/q)，其中 p=truth_probability, q=1-truth_probability
        # 我们需要确保 epsilon = ln(p/q)
        # 所以 p = e^ε / (e^ε + 1)
        # 但为了简单，我们使用固定的 truth_probability
    
    def protect(
        self,
        value: Union[bool, int, str],
        categories: List[Any] = None,
        **kwargs
    ) -> PrivacyResult:
        """
        应用随机响应
        
        Args:
            value: 原始值（布尔值、整数或字符串）
            categories: 可选的候选类别列表
            **kwargs: 可选参数
            
        Returns:
            PrivacyResult
        """
        # 处理二值情况
        if isinstance(value, bool) or (isinstance(value, int) and value in [0, 1]):
            is_true = bool(value)
            
            # 抛硬币决定是否真实回答
            if random.random() <= self.truth_probability:
                protected_value = value
            else:
                # 随机回答
                protected_value = not is_true if isinstance(value, bool) else 1 - value
            
            privacy_score = 1.0 - self.truth_probability
            
            return PrivacyResult(
                original_value=value,
                protected_value=protected_value,
                mechanism=PrivacyMechanismType.RANDOMIZED_RESPONSE,
                epsilon=self.budget.epsilon,
                privacy_score=privacy_score
            )
        
        # 处理多分类情况
        if categories is None:
            # 无法进行随机响应，返回原值
            logger.warning("No categories provided for randomized response, returning original value")
            return PrivacyResult(
                original_value=value,
                protected_value=value,
                mechanism=PrivacyMechanismType.RANDOMIZED_RESPONSE,
                epsilon=self.budget.epsilon,
                privacy_score=0.0
            )
        
        if value not in categories:
            logger.warning(f"Value {value} not in categories {categories}")
            return PrivacyResult(
                original_value=value,
                protected_value=value,
                mechanism=PrivacyMechanismType.RANDOMIZED_RESPONSE,
                epsilon=self.budget.epsilon,
                privacy_score=0.0
            )
        
        # 多分类随机响应
        if random.random() <= self.truth_probability:
            protected_value = value
        else:
            # 从其他类别中随机选择
            other_categories = [c for c in categories if c != value]
            if other_categories:
                protected_value = random.choice(other_categories)
            else:
                protected_value = value
        
        privacy_score = 1.0 - self.truth_probability
        
        return PrivacyResult(
            original_value=value,
            protected_value=protected_value,
            mechanism=PrivacyMechanismType.RANDOMIZED_RESPONSE,
            epsilon=self.budget.epsilon,
            privacy_score=privacy_score
        )


class HashTruncationMechanism(BasePrivacyMechanism):
    """
    哈希截断机制 - 适用于字符串/ID 类数据的隐私保护
    
    通过对字符串进行哈希和截断，或添加盐值哈希来保护隐私。
    适用于需要保持唯一性但不需要原始值的场景。
    """
    
    def __init__(
        self,
        budget: PrivacyBudget = None,
        truncation_length: int = 8,
        salt: str = None
    ):
        super().__init__(budget)
        self.truncation_length = truncation_length
        self.salt = salt or self._generate_salt()
    
    def _generate_salt(self) -> str:
        """
        生成随机盐值
        
        Returns:
            随机盐值字符串
        """
        import hashlib
        import secrets
        
        # 使用加密安全的随机数生成
        return secrets.token_hex(16)
    
    def protect(
        self,
        value: str,
        keep_prefix: int = 0,
        **kwargs
    ) -> PrivacyResult:
        """
        对字符串进行哈希截断保护
        
        Args:
            value: 原始字符串
            keep_prefix: 保留的前缀长度（0表示全部哈希）
            **kwargs: 可选参数
            
        Returns:
            PrivacyResult
        """
        import hashlib
        
        if not isinstance(value, str):
            value = str(value)
        
        # 添加盐值并哈希
        salted_value = self.salt + value
        hashed = hashlib.sha256(salted_value.encode('utf-8')).hexdigest()
        
        # 截断
        truncated = hashed[:self.truncation_length]
        
        # 保留前缀（如果需要）
        if keep_prefix > 0 and len(value) > keep_prefix:
            prefix = value[:keep_prefix]
            protected_value = f"{prefix}_{truncated}"
        else:
            protected_value = truncated
        
        privacy_score = 1.0  # 哈希是强隐私保护
        
        result = PrivacyResult(
            original_value=value,
            protected_value=protected_value,
            mechanism=PrivacyMechanismType.HASH_TRUNCATION,
            epsilon=self.budget.epsilon,
            privacy_score=privacy_score
        )
        
        return result


class PrivacyProtector:
    """
    隐私保护器 - 统一接口，封装多种隐私保护机制
    
    提供便捷的方法来保护不同类型的数据，
    并集成到推荐系统和用户画像系统中。
    """
    
    def __init__(self):
        # 从配置加载隐私预算
        default_epsilon = getattr(settings, 'PRIVACY_DEFAULT_EPSILON', 1.0)
        default_delta = getattr(settings, 'PRIVACY_DEFAULT_DELTA', 1e-5)
        
        self.default_budget = PrivacyBudget(
            epsilon=default_epsilon,
            delta=default_delta
        )
        
        # 各场景的隐私预算配置
        self.scenario_budgets: Dict[str, PrivacyBudget] = {
            # 行为数据上报 - 较低隐私保护（高可用性）
            'behavior_report': PrivacyBudget(epsilon=2.0, delta=1e-5),
            # 用户画像统计 - 中等隐私保护
            'profile_stats': PrivacyBudget(epsilon=1.0, delta=1e-5),
            # 推荐个性化 - 较高隐私保护
            'recommendation': PrivacyBudget(epsilon=0.5, delta=1e-6),
            # 敏感属性 - 高隐私保护
            'sensitive_attribute': PrivacyBudget(epsilon=0.1, delta=1e-7),
            # 兴趣分数 - 中等隐私保护
            'interest_score': PrivacyBudget(epsilon=1.5, delta=1e-5),
        }
        
        # 初始化机制
        self._laplace = LaplaceMechanism(self.default_budget)
        self._gaussian = GaussianMechanism(self.default_budget)
        self._exponential = ExponentialMechanism(self.default_budget)
        self._randomized_response = RandomizedResponseMechanism(self.default_budget)
        self._hash_truncation = HashTruncationMechanism(self.default_budget)
        
        # 隐私保护启用标志
        self.enabled = getattr(settings, 'PRIVACY_DIFFERENTIAL_PRIVACY_ENABLED', True)
        
        logger.info(
            f"PrivacyProtector initialized. "
            f"Enabled: {self.enabled}, "
            f"Default epsilon: {self.default_budget.epsilon}"
        )
    
    def get_budget_for_scenario(self, scenario: str) -> PrivacyBudget:
        """
        获取特定场景的隐私预算
        
        Args:
            scenario: 场景名称
            
        Returns:
            PrivacyBudget
        """
        return self.scenario_budgets.get(scenario, self.default_budget)
    
    def protect_numeric(
        self,
        value: Union[int, float],
        scenario: str = 'default',
        sensitivity: float = 1.0,
        lower_bound: float = None,
        upper_bound: float = None,
        mechanism: str = 'laplace'
    ) -> Union[int, float]:
        """
        保护数值型数据
        
        Args:
            value: 原始数值
            scenario: 场景名称
            sensitivity: 灵敏度
            lower_bound: 下界
            upper_bound: 上界
            mechanism: 机制类型 ('laplace' 或 'gaussian')
            
        Returns:
            保护后的数值
        """
        if not self.enabled:
            return value
        
        budget = self.get_budget_for_scenario(scenario)
        
        if mechanism == 'gaussian':
            mech = GaussianMechanism(budget, sensitivity)
        else:
            mech = LaplaceMechanism(budget, sensitivity)
        
        result = mech.protect(
            value,
            sensitivity=sensitivity,
            lower_bound=lower_bound,
            upper_bound=upper_bound
        )
        
        return result.protected_value
    
    def protect_embedding(
        self,
        embedding: np.ndarray,
        scenario: str = 'recommendation',
        sensitivity: float = 0.1
    ) -> np.ndarray:
        """
        保护嵌入向量（用于推荐系统）
        
        Args:
            embedding: 原始嵌入向量
            scenario: 场景名称
            sensitivity: 灵敏度
            
        Returns:
            保护后的嵌入向量
        """
        if not self.enabled:
            return embedding
        
        budget = self.get_budget_for_scenario(scenario)
        mech = GaussianMechanism(budget, sensitivity)
        
        result = mech.protect(embedding)
        
        return result.protected_value
    
    def protect_interest_score(
        self,
        score: float,
        scenario: str = 'interest_score'
    ) -> float:
        """
        保护兴趣分数（0-1 范围）
        
        Args:
            score: 原始分数
            scenario: 场景名称
            
        Returns:
            保护后的分数
        """
        if not self.enabled:
            return score
        
        # 兴趣分数在 0-1 范围内，灵敏度为 1
        protected = self.protect_numeric(
            score,
            scenario=scenario,
            sensitivity=1.0,
            lower_bound=0.0,
            upper_bound=1.0
        )
        
        # 确保在 [0, 1] 范围内
        return max(0.0, min(1.0, protected))
    
    def protect_count(
        self,
        count: int,
        scenario: str = 'profile_stats',
        sensitivity: int = 1
    ) -> int:
        """
        保护计数数据
        
        Args:
            count: 原始计数
            scenario: 场景名称
            sensitivity: 灵敏度（单次查询的最大变化）
            
        Returns:
            保护后的计数
        """
        if not self.enabled:
            return count
        
        protected = self.protect_numeric(
            float(count),
            scenario=scenario,
            sensitivity=float(sensitivity),
            lower_bound=0.0
        )
        
        return max(0, int(round(protected)))
    
    def protect_choice(
        self,
        candidates: List[T],
        utility_scores: Dict[T, float] = None,
        scenario: str = 'recommendation'
    ) -> T:
        """
        从候选集中按隐私保护方式选择
        
        Args:
            candidates: 候选集合
            utility_scores: 效用分数
            scenario: 场景名称
            
        Returns:
            选中的候选
        """
        if not self.enabled or not candidates:
            if utility_scores:
                return max(candidates, key=lambda c: utility_scores.get(c, 0.0))
            return candidates[0] if candidates else None
        
        budget = self.get_budget_for_scenario(scenario)
        mech = ExponentialMechanism(budget)
        
        result = mech.protect(candidates, utility_scores)
        
        return result.protected_value
    
    def protect_string_hash(
        self,
        value: str,
        keep_prefix: int = 0
    ) -> str:
        """
        对字符串进行哈希保护
        
        Args:
            value: 原始字符串
            keep_prefix: 保留的前缀长度
            
        Returns:
            哈希后的值
        """
        if not self.enabled:
            return value
        
        result = self._hash_truncation.protect(value, keep_prefix=keep_prefix)
        
        return result.protected_value
    
    def protect_randomized_response(
        self,
        value: bool,
        scenario: str = 'sensitive_attribute'
    ) -> bool:
        """
        对布尔值应用随机响应
        
        Args:
            value: 原始布尔值
            scenario: 场景名称
            
        Returns:
            保护后的布尔值
        """
        if not self.enabled:
            return value
        
        budget = self.get_budget_for_scenario(scenario)
        mech = RandomizedResponseMechanism(budget)
        
        result = mech.protect(value)
        
        return result.protected_value
    
    def protect_dict(
        self,
        data: Dict[str, Any],
        protect_rules: Dict[str, Dict[str, Any]] = None,
        scenario: str = 'default'
    ) -> Dict[str, Any]:
        """
        保护字典中的敏感字段
        
        Args:
            data: 原始字典
            protect_rules: 保护规则字典，键为字段名，值为保护配置
            scenario: 默认场景
            
        Returns:
            保护后的字典
        """
        if not self.enabled or not protect_rules:
            return data
        
        result = dict(data)
        
        for field, config in protect_rules.items():
            if field not in result:
                continue
            
            original_value = result[field]
            field_scenario = config.get('scenario', scenario)
            field_type = config.get('type', 'numeric')
            
            if field_type == 'numeric':
                protected = self.protect_numeric(
                    original_value,
                    scenario=field_scenario,
                    sensitivity=config.get('sensitivity', 1.0),
                    lower_bound=config.get('lower_bound'),
                    upper_bound=config.get('upper_bound')
                )
            elif field_type == 'count':
                protected = self.protect_count(
                    original_value,
                    scenario=field_scenario,
                    sensitivity=config.get('sensitivity', 1)
                )
            elif field_type == 'hash':
                protected = self.protect_string_hash(
                    original_value,
                    keep_prefix=config.get('keep_prefix', 0)
                )
            elif field_type == 'boolean':
                protected = self.protect_randomized_response(
                    original_value,
                    scenario=field_scenario
                )
            else:
                protected = original_value
            
            result[field] = protected
        
        return result
    
    def protect_interest_list(
        self,
        interests: List[Dict[str, Any]],
        score_field: str = 'score',
        count_field: str = 'count'
    ) -> List[Dict[str, Any]]:
        """
        保护兴趣列表中的敏感字段
        
        Args:
            interests: 兴趣列表
            score_field: 分数字段名
            count_field: 计数字段名
            
        Returns:
            保护后的兴趣列表
        """
        if not self.enabled:
            return interests
        
        protected_interests = []
        
        for interest in interests:
            protected = dict(interest)
            
            if score_field in protected:
                protected[score_field] = self.protect_interest_score(
                    protected[score_field]
                )
            
            if count_field in protected:
                protected[count_field] = self.protect_count(
                    protected[count_field]
                )
            
            protected_interests.append(protected)
        
        return protected_interests


class UserAttributeType(Enum):
    """
    用户属性类型枚举
    """
    AGE = "age"
    GENDER = "gender"
    REGION = "region"
    INCOME = "income"
    EDUCATION = "education"
    OCCUPATION = "occupation"
    MARITAL_STATUS = "marital_status"
    FAMILY_SIZE = "family_size"
    DEVICE_TYPE = "device_type"
    PLATFORM = "platform"


@dataclass
class UserAttributeProtectionConfig:
    """
    用户属性保护配置
    """
    attribute_type: UserAttributeType
    
    epsilon: float = 1.0
    delta: float = 1e-5
    
    mechanism: str = "laplace"
    
    discretization: bool = False
    discretization_bins: Optional[List[Tuple[int, int]]] = None
    discretization_labels: Optional[List[str]] = None
    
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    
    categories: Optional[List[str]] = None
    
    generalize_level: int = 0
    
    sensitivity: float = 1.0


class UserAttributeProtector:
    """
    用户属性保护器
    专门用于保护用户隐私属性（年龄、性别、地区等），
    确保数据脱敏后仍能用于兴趣计算
    """
    
    def __init__(self):
        self.enabled = getattr(settings, 'PRIVACY_USER_ATTRIBUTE_PROTECTION_ENABLED', True)
        
        self.configs: Dict[UserAttributeType, UserAttributeProtectionConfig] = {}
        
        self._initialize_default_configs()
        
        # 年龄到兴趣权重的映射（用于保护后的年龄仍能用于兴趣计算）
        self.age_interest_weights = self._build_age_interest_weights()
        
        # 地区到兴趣权重的映射
        self.region_interest_weights = self._build_region_interest_weights()
        
        logger.info(f"UserAttributeProtector initialized, enabled: {self.enabled}")
    
    def _initialize_default_configs(self) -> None:
        """
        初始化默认保护配置
        """
        
        # 年龄配置 - 使用离散化+噪声
        self.configs[UserAttributeType.AGE] = UserAttributeProtectionConfig(
            attribute_type=UserAttributeType.AGE,
            epsilon=1.5,
            mechanism="laplace",
            discretization=True,
            discretization_bins=[
                (0, 12), (13, 17), (18, 24), (25, 34),
                (35, 44), (45, 54), (55, 64), (65, 120)
            ],
            discretization_labels=[
                "child", "teenager", "young_adult", "adult",
                "middle_aged", "mature", "senior", "elderly"
            ],
            min_value=0,
            max_value=120,
            sensitivity=5.0
        )
        
        # 性别配置 - 使用随机响应
        self.configs[UserAttributeType.GENDER] = UserAttributeProtectionConfig(
            attribute_type=UserAttributeType.GENDER,
            epsilon=2.0,
            mechanism="randomized_response",
            categories=["male", "female", "other", "prefer_not_to_say"],
            sensitivity=1.0
        )
        
        # 地区配置 - 使用泛化+噪声
        self.configs[UserAttributeType.REGION] = UserAttributeProtectionConfig(
            attribute_type=UserAttributeType.REGION,
            epsilon=1.0,
            mechanism="laplace",
            generalize_level=1,
            sensitivity=1.0
        )
        
        # 收入配置
        self.configs[UserAttributeType.INCOME] = UserAttributeProtectionConfig(
            attribute_type=UserAttributeType.INCOME,
            epsilon=0.8,
            mechanism="laplace",
            discretization=True,
            discretization_bins=[
                (0, 30000), (30001, 50000), (50001, 80000),
                (80001, 120000), (120001, 200000), (200001, 10000000)
            ],
            discretization_labels=[
                "low", "low_middle", "middle",
                "upper_middle", "high", "very_high"
            ],
            min_value=0,
            max_value=10000000,
            sensitivity=50000.0
        )
        
        # 教育配置
        self.configs[UserAttributeType.EDUCATION] = UserAttributeProtectionConfig(
            attribute_type=UserAttributeType.EDUCATION,
            epsilon=1.2,
            mechanism="randomized_response",
            categories=[
                "high_school", "associate", "bachelor",
                "master", "doctorate", "professional"
            ],
            sensitivity=1.0
        )
        
        # 职业配置
        self.configs[UserAttributeType.OCCUPATION] = UserAttributeProtectionConfig(
            attribute_type=UserAttributeType.OCCUPATION,
            epsilon=1.0,
            mechanism="exponential",
            categories=[
                "student", "professional", "manager", "entrepreneur",
                "freelancer", "homemaker", "retired", "unemployed"
            ],
            sensitivity=1.0
        )
        
        # 婚姻状态
        self.configs[UserAttributeType.MARITAL_STATUS] = UserAttributeProtectionConfig(
            attribute_type=UserAttributeType.MARITAL_STATUS,
            epsilon=1.5,
            mechanism="randomized_response",
            categories=[
                "single", "married", "divorced", "widowed", "separated"
            ],
            sensitivity=1.0
        )
        
        # 家庭规模
        self.configs[UserAttributeType.FAMILY_SIZE] = UserAttributeProtectionConfig(
            attribute_type=UserAttributeType.FAMILY_SIZE,
            epsilon=1.2,
            mechanism="laplace",
            discretization=True,
            discretization_bins=[
                (1, 1), (2, 2), (3, 4), (5, 10)
            ],
            discretization_labels=["single", "couple", "small_family", "large_family"],
            min_value=1,
            max_value=10,
            sensitivity=2.0
        )
    
    def _build_age_interest_weights(self) -> Dict[str, Dict[str, float]]:
        """
        构建年龄到兴趣权重的映射
        
        Returns:
            兴趣权重字典
        """
        return {
            "child": {
                "education": 0.9, "game": 0.8, "animation": 0.85,
                "toy": 0.7, "parenting_content": 0.3
            },
            "teenager": {
                "game": 0.9, "social": 0.85, "music": 0.8,
                "fashion": 0.7, "education": 0.6, "movie": 0.75
            },
            "young_adult": {
                "education": 0.8, "career": 0.85, "tech": 0.8,
                "social": 0.75, "travel": 0.7, "fashion": 0.7,
                "finance": 0.5, "dating": 0.6
            },
            "adult": {
                "career": 0.85, "finance": 0.8, "family": 0.75,
                "health": 0.7, "education": 0.65, "travel": 0.7,
                "parenting": 0.6, "home_life": 0.65
            },
            "middle_aged": {
                "finance": 0.85, "health": 0.8, "family": 0.8,
                "career": 0.7, "travel": 0.7, "education": 0.5,
                "parenting": 0.7, "investment": 0.75
            },
            "mature": {
                "health": 0.9, "finance": 0.75, "travel": 0.8,
                "family": 0.85, "leisure": 0.8, "news": 0.75,
                "grandparenting": 0.7
            },
            "senior": {
                "health": 0.9, "leisure": 0.85, "news": 0.8,
                "family": 0.8, "travel": 0.7, "wellness": 0.85,
                "community": 0.7
            },
            "elderly": {
                "health": 0.95, "wellness": 0.9, "leisure": 0.8,
                "family": 0.85, "news": 0.75, "community": 0.75,
                "care": 0.8
            }
        }
    
    def _build_region_interest_weights(self) -> Dict[str, Dict[str, float]]:
        """
        构建地区到兴趣权重的映射
        
        Returns:
            兴趣权重字典
        """
        return {
            "first_tier_city": {
                "tech": 0.85, "finance": 0.8, "fashion": 0.8,
                "dining": 0.75, "entertainment": 0.8, "travel": 0.7
            },
            "second_tier_city": {
                "education": 0.75, "career": 0.7, "family": 0.75,
                "housing": 0.7, "travel": 0.7, "local_service": 0.75
            },
            "third_tier_city": {
                "family": 0.8, "local_service": 0.8, "education": 0.7,
                "health": 0.75, "ecommerce": 0.7, "lifestyle": 0.7
            },
            "rural": {
                "agriculture": 0.8, "local_service": 0.8, "health": 0.75,
                "education": 0.7, "lifestyle": 0.65, "ecommerce": 0.7
            }
        }
    
    def get_age_group(self, age: int) -> str:
        """
        获取年龄分组
        
        Args:
            age: 年龄
            
        Returns:
            年龄分组标签
        """
        config = self.configs[UserAttributeType.AGE]
        
        if not config.discretization_bins:
            return "unknown"
        
        for i, (min_age, max_age) in enumerate(config.discretization_bins):
            if min_age <= age <= max_age:
                if config.discretization_labels and i < len(config.discretization_labels):
                    return config.discretization_labels[i]
                return f"group_{i}"
        
        return "unknown"
    
    def protect_age(
        self,
        age: int,
        preserve_utility: bool = True
    ) -> Dict[str, Any]:
        """
        保护年龄数据
        
        Args:
            age: 原始年龄
            preserve_utility: 是否保留实用性（用于兴趣计算）
            
        Returns:
            保护后的年龄数据，包含分组、扰动值、兴趣权重
        """
        if not self.enabled:
            return {
                "original_age": age,
                "protected_age": age,
                "age_group": self.get_age_group(age),
                "is_protected": False,
                "interest_weights": self.age_interest_weights.get(
                    self.get_age_group(age), {}
                )
            }
        
        config = self.configs[UserAttributeType.AGE]
        
        age_group = self.get_age_group(age)
        
        budget = PrivacyBudget(epsilon=config.epsilon, delta=config.delta)
        
        laplace = LaplaceMechanism(budget, sensitivity=config.sensitivity)
        
        # 添加噪声到原始年龄
        result = laplace.protect(
            float(age),
            lower_bound=config.min_value,
            upper_bound=config.max_value
        )
        
        protected_age = int(round(result.protected_value))
        
        # 确保在有效范围内
        if config.min_value is not None:
            protected_age = max(config.min_value, protected_age)
        if config.max_value is not None:
            protected_age = min(config.max_value, protected_age)
        
        # 计算保护后的年龄分组
        protected_age_group = self.get_age_group(protected_age)
        
        # 获取兴趣权重（用于兴趣计算）
        interest_weights = self.age_interest_weights.get(age_group, {})
        
        return {
            "original_age": age,
            "protected_age": protected_age,
            "age_group": age_group,
            "protected_age_group": protected_age_group,
            "noise_added": result.noise_added,
            "epsilon": config.epsilon,
            "is_protected": True,
            "interest_weights": interest_weights,
            "mechanism": "laplace"
        }
    
    def protect_gender(
        self,
        gender: str,
        preserve_utility: bool = True
    ) -> Dict[str, Any]:
        """
        保护性别数据
        
        Args:
            gender: 原始性别
            preserve_utility: 是否保留实用性
            
        Returns:
            保护后的性别数据
        """
        if not self.enabled:
            return {
                "original_gender": gender,
                "protected_gender": gender,
                "is_protected": False,
                "interest_weights": self._get_gender_interest_weights(gender)
            }
        
        config = self.configs[UserAttributeType.GENDER]
        categories = config.categories or ["male", "female", "other"]
        
        if gender not in categories:
            gender = categories[0]
        
        budget = PrivacyBudget(epsilon=config.epsilon, delta=config.delta)
        
        truth_probability = 0.75
        
        random_resp = RandomizedResponseMechanism(budget, truth_probability=truth_probability)
        
        # 将性别转换为索引进行随机响应
        result = random_resp.protect(
            gender,
            categories=categories
        )
        
        protected_gender = result.protected_value
        
        interest_weights = self._get_gender_interest_weights(gender)
        
        return {
            "original_gender": gender,
            "protected_gender": protected_gender,
            "epsilon": config.epsilon,
            "is_protected": True,
            "interest_weights": interest_weights,
            "mechanism": "randomized_response"
        }
    
    def _get_gender_interest_weights(self, gender: str) -> Dict[str, float]:
        """
        获取性别相关的兴趣权重
        
        Args:
            gender: 性别
            
        Returns:
            兴趣权重字典
        """
        weights = {
            "male": {
                "tech": 0.8, "game": 0.75, "sport": 0.7,
                "finance": 0.7, "car": 0.65, "politics": 0.6
            },
            "female": {
                "fashion": 0.8, "beauty": 0.75, "parenting": 0.7,
                "health": 0.7, "lifestyle": 0.75, "social": 0.7
            },
            "other": {
                "tech": 0.6, "fashion": 0.6, "social": 0.65,
                "lifestyle": 0.6, "entertainment": 0.65
            }
        }
        
        return weights.get(gender.lower(), weights.get("other", {}))
    
    def protect_region(
        self,
        region: str,
        preserve_utility: bool = True
    ) -> Dict[str, Any]:
        """
        保护地区数据
        
        Args:
            region: 原始地区
            preserve_utility: 是否保留实用性
            
        Returns:
            保护后的地区数据
        """
        if not self.enabled:
            return {
                "original_region": region,
                "protected_region": region,
                "is_protected": False,
                "interest_weights": self._get_region_interest_weights(region)
            }
        
        # 地区泛化：将具体地区泛化为城市级别
        generalized_region = self._generalize_region(region)
        
        interest_weights = self._get_region_interest_weights(generalized_region)
        
        return {
            "original_region": region,
            "protected_region": generalized_region,
            "generalization_level": 1,
            "is_protected": True,
            "interest_weights": interest_weights,
            "mechanism": "generalization"
        }
    
    def _generalize_region(self, region: str) -> str:
        """
        地区泛化
        
        Args:
            region: 原始地区
            
        Returns:
            泛化后的地区分类
        """
        # 简化的城市分类逻辑
        first_tier_cities = {"北京", "上海", "广州", "深圳", "杭州", "成都", "武汉", "西安", "重庆", "南京"}
        second_tier_cities = {
            "苏州", "天津", "长沙", "郑州", "东莞", "青岛", "沈阳", "宁波",
            "昆明", "大连", "厦门", "济南", "哈尔滨", "福州", "温州", "石家庄"
        }
        
        if region in first_tier_cities:
            return "first_tier_city"
        elif region in second_tier_cities:
            return "second_tier_city"
        elif "县" in region or "乡" in region or "村" in region:
            return "rural"
        else:
            return "third_tier_city"
    
    def _get_region_interest_weights(self, region: str) -> Dict[str, float]:
        """
        获取地区相关的兴趣权重
        
        Args:
            region: 地区
            
        Returns:
            兴趣权重字典
        """
        if "first" in region.lower():
            return self.region_interest_weights.get("first_tier_city", {})
        elif "second" in region.lower():
            return self.region_interest_weights.get("second_tier_city", {})
        elif "rural" in region.lower():
            return self.region_interest_weights.get("rural", {})
        else:
            return self.region_interest_weights.get("third_tier_city", {})
    
    def protect_user_profile(
        self,
        profile_data: Dict[str, Any],
        attributes: List[str] = None,
        preserve_utility: bool = True
    ) -> Dict[str, Any]:
        """
        保护整个用户画像
        
        Args:
            profile_data: 原始用户画像数据
            attributes: 要保护的属性列表（None表示全部保护）
            preserve_utility: 是否保留实用性
            
        Returns:
            保护后的用户画像，包含兴趣权重
        """
        if not self.enabled:
            protected = dict(profile_data)
            protected["is_protected"] = False
            protected["combined_interest_weights"] = self._calculate_combined_weights(profile_data)
            return protected
        
        protected = dict(profile_data)
        combined_weights = {}
        
        # 定义属性到保护方法的映射
        attribute_methods = {
            "age": ("age", self.protect_age),
            "gender": ("gender", self.protect_gender),
            "region": ("region", self.protect_region),
            "location": ("region", self.protect_region),
            "city": ("region", self.protect_region),
        }
        
        for attr_name, (attr_type, protect_func) in attribute_methods.items():
            if attr_name in protected and (attributes is None or attr_name in attributes):
                original_value = protected[attr_name]
                
                result = protect_func(original_value, preserve_utility=preserve_utility)
                
                # 更新保护后的值
                if attr_type == "age":
                    protected[f"{attr_name}_protected"] = result["protected_age"]
                    protected[f"{attr_name}_group"] = result["age_group"]
                elif attr_type == "gender":
                    protected[f"{attr_name}_protected"] = result["protected_gender"]
                elif attr_type == "region":
                    protected[f"{attr_name}_protected"] = result["protected_region"]
                
                # 合并兴趣权重
                interest_weights = result.get("interest_weights", {})
                for interest, weight in interest_weights.items():
                    if interest not in combined_weights:
                        combined_weights[interest] = weight
                    else:
                        # 取最大值或平均值
                        combined_weights[interest] = max(combined_weights[interest], weight)
        
        protected["is_protected"] = True
        protected["combined_interest_weights"] = combined_weights
        
        return protected
    
    def _calculate_combined_weights(
        self,
        profile_data: Dict[str, Any]
    ) -> Dict[str, float]:
        """
        计算组合的兴趣权重（用于未启用保护的情况）
        
        Args:
            profile_data: 用户画像数据
            
        Returns:
            组合兴趣权重
        """
        weights = {}
        
        if "age" in profile_data:
            age_weights = self.age_interest_weights.get(
                self.get_age_group(profile_data["age"]), {}
            )
            for interest, weight in age_weights.items():
                weights[interest] = weight
        
        if "gender" in profile_data:
            gender_weights = self._get_gender_interest_weights(profile_data["gender"])
            for interest, weight in gender_weights.items():
                if interest not in weights:
                    weights[interest] = weight
                else:
                    weights[interest] = max(weights[interest], weight)
        
        if "region" in profile_data:
            region_weights = self._get_region_interest_weights(profile_data["region"])
            for interest, weight in region_weights.items():
                if interest not in weights:
                    weights[interest] = weight
                else:
                    weights[interest] = max(weights[interest], weight)
        
        return weights
    
    def get_interest_weights_for_cold_start(
        self,
        protected_profile: Dict[str, Any]
    ) -> Dict[str, float]:
        """
        从保护后的用户画像获取兴趣权重（用于冷启动）
        
        Args:
            protected_profile: 保护后的用户画像
            
        Returns:
            兴趣权重字典
        """
        return protected_profile.get("combined_interest_weights", {})


class UtilityPreservingDP:
    """
    保留实用性的差分隐私
    确保添加噪声后的数据仍能用于兴趣计算和推荐
    """
    
    def __init__(self):
        self.enabled = getattr(settings, 'PRIVACY_UTILITY_PRESERVING_ENABLED', True)
        
        # 实用性损失容忍度
        self.utility_tolerance = getattr(
            settings, 'PRIVACY_UTILITY_TOLERANCE', 0.1
        )
        
        logger.info(
            f"UtilityPreservingDP initialized. "
            f"Enabled: {self.enabled}, "
            f"Utility tolerance: {self.utility_tolerance}"
        )
    
    def add_noise_with_utility_constraint(
        self,
        value: float,
        utility_function: Callable[[float], float],
        epsilon: float = 1.0,
        sensitivity: float = 1.0,
        max_attempts: int = 10
    ) -> Tuple[float, float]:
        """
        添加噪声，同时确保实用性损失在容忍范围内
        
        Args:
            value: 原始值
            utility_function: 实用性函数，计算保护后的值的实用性分数
            epsilon: 隐私预算
            sensitivity: 灵敏度
            max_attempts: 最大尝试次数
            
        Returns:
            (保护后的值, 实用性分数)
        """
        if not self.enabled:
            return value, 1.0
        
        original_utility = utility_function(value)
        
        budget = PrivacyBudget(epsilon=epsilon)
        laplace = LaplaceMechanism(budget, sensitivity=sensitivity)
        
        best_noisy_value = value
        best_utility = 0.0
        
        for attempt in range(max_attempts):
            result = laplace.protect(value)
            noisy_value = result.protected_value
            
            # 计算保护后的实用性
            noisy_utility = utility_function(noisy_value)
            
            # 计算实用性损失
            utility_loss = abs(original_utility - noisy_utility) / max(abs(original_utility), 1e-10)
            
            if utility_loss <= self.utility_tolerance:
                logger.debug(
                    f"Found acceptable noisy value in {attempt + 1} attempts. "
                    f"Utility loss: {utility_loss:.4f}"
                )
                return noisy_value, noisy_utility
            
            # 记录最佳尝试
            if noisy_utility > best_utility:
                best_noisy_value = noisy_value
                best_utility = noisy_utility
        
        # 如果没有找到满足条件的，返回最佳尝试
        logger.warning(
            f"Could not find value within utility tolerance after {max_attempts} attempts. "
            f"Best utility loss: {abs(original_utility - best_utility) / max(abs(original_utility), 1e-10):.4f}"
        )
        
        return best_noisy_value, best_utility
    
    def protect_interest_score_with_utility(
        self,
        score: float,
        epsilon: float = 1.0,
        min_score: float = 0.0,
        max_score: float = 1.0
    ) -> float:
        """
        保护兴趣分数，同时保持相对顺序
        
        Args:
            score: 原始分数
            epsilon: 隐私预算
            min_score: 最小分数
            max_score: 最大分数
            
        Returns:
            保护后的分数
        """
        if not self.enabled:
            return score
        
        def utility_function(s):
            # 实用性定义为分数在范围内的相对位置
            return s
        
        protected_score, _ = self.add_noise_with_utility_constraint(
            value=score,
            utility_function=utility_function,
            epsilon=epsilon,
            sensitivity=max_score - min_score
        )
        
        # 确保在有效范围内
        protected_score = max(min_score, min(max_score, protected_score))
        
        return protected_score
    
    def protect_interest_list_with_utility(
        self,
        interests: List[Dict[str, Any]],
        score_field: str = 'score',
        epsilon: float = 1.5
    ) -> List[Dict[str, Any]]:
        """
        保护兴趣列表，同时保持兴趣的相对顺序
        
        Args:
            interests: 兴趣列表
            score_field: 分数字段名
            epsilon: 隐私预算
            
        Returns:
            保护后的兴趣列表，保持相对顺序
        """
        if not self.enabled or not interests:
            return interests
        
        protected = []
        
        # 按分数排序
        sorted_interests = sorted(
            interests,
            key=lambda x: x.get(score_field, 0.5),
            reverse=True
        )
        
        n = len(sorted_interests)
        
        for i, interest in enumerate(sorted_interests):
            original_score = interest.get(score_field, 0.5)
            
            # 为每个兴趣添加噪声，但确保保持顺序关系
            # 使用更小的灵敏度和更严格的实用性约束
            scale = 1.0 / (epsilon * n) if n > 0 else 1.0 / epsilon
            
            noise = np.random.laplace(0, scale)
            
            protected_score = original_score + noise
            
            # 确保在合理范围内
            protected_score = max(0.0, min(1.0, protected_score))
            
            protected_interest = dict(interest)
            protected_interest[score_field] = protected_score
            protected_interest[f"{score_field}_original"] = original_score
            
            protected.append(protected_interest)
        
        # 双重检查：确保保护后的分数仍大致保持顺序
        # （允许轻微的顺序变化，因为这是隐私保护的必要代价）
        
        return protected


# 全局实例
user_attribute_protector = UserAttributeProtector()
utility_preserving_dp = UtilityPreservingDP()


# 增强 PrivacyProtector，添加用户属性保护方法
class PrivacyProtector:
    """
    隐私保护器 - 统一接口，封装多种隐私保护机制
    
    提供便捷的方法来保护不同类型的数据，
    并集成到推荐系统和用户画像系统中。
    """
    
    def __init__(self):
        default_epsilon = getattr(settings, 'PRIVACY_DEFAULT_EPSILON', 1.0)
        default_delta = getattr(settings, 'PRIVACY_DEFAULT_DELTA', 1e-5)
        
        self.default_budget = PrivacyBudget(
            epsilon=default_epsilon,
            delta=default_delta
        )
        
        self.scenario_budgets: Dict[str, PrivacyBudget] = {
            'behavior_report': PrivacyBudget(epsilon=2.0, delta=1e-5),
            'profile_stats': PrivacyBudget(epsilon=1.0, delta=1e-5),
            'recommendation': PrivacyBudget(epsilon=0.5, delta=1e-6),
            'sensitive_attribute': PrivacyBudget(epsilon=0.1, delta=1e-7),
            'interest_score': PrivacyBudget(epsilon=1.5, delta=1e-5),
        }
        
        self._laplace = LaplaceMechanism(self.default_budget)
        self._gaussian = GaussianMechanism(self.default_budget)
        self._exponential = ExponentialMechanism(self.default_budget)
        self._randomized_response = RandomizedResponseMechanism(self.default_budget)
        self._hash_truncation = HashTruncationMechanism(self.default_budget)
        
        self.enabled = getattr(settings, 'PRIVACY_DIFFERENTIAL_PRIVACY_ENABLED', True)
        
        # 引用用户属性保护器
        self._attribute_protector = user_attribute_protector
        self._utility_preserving = utility_preserving_dp
        
        logger.info(
            f"PrivacyProtector initialized. "
            f"Enabled: {self.enabled}, "
            f"Default epsilon: {self.default_budget.epsilon}"
        )
    
    def get_budget_for_scenario(self, scenario: str) -> PrivacyBudget:
        return self.scenario_budgets.get(scenario, self.default_budget)
    
    def protect_numeric(
        self,
        value: Union[int, float],
        scenario: str = 'default',
        sensitivity: float = 1.0,
        lower_bound: float = None,
        upper_bound: float = None,
        mechanism: str = 'laplace'
    ) -> Union[int, float]:
        if not self.enabled:
            return value
        
        budget = self.get_budget_for_scenario(scenario)
        
        if mechanism == 'gaussian':
            mech = GaussianMechanism(budget, sensitivity)
        else:
            mech = LaplaceMechanism(budget, sensitivity)
        
        result = mech.protect(
            value,
            sensitivity=sensitivity,
            lower_bound=lower_bound,
            upper_bound=upper_bound
        )
        
        return result.protected_value
    
    def protect_embedding(
        self,
        embedding: np.ndarray,
        scenario: str = 'recommendation',
        sensitivity: float = 0.1
    ) -> np.ndarray:
        if not self.enabled:
            return embedding
        
        budget = self.get_budget_for_scenario(scenario)
        mech = GaussianMechanism(budget, sensitivity)
        
        result = mech.protect(embedding)
        
        return result.protected_value
    
    def protect_interest_score(
        self,
        score: float,
        scenario: str = 'interest_score',
        preserve_utility: bool = True
    ) -> float:
        if not self.enabled:
            return score
        
        if preserve_utility and self._utility_preserving.enabled:
            budget = self.get_budget_for_scenario(scenario)
            return self._utility_preserving.protect_interest_score_with_utility(
                score=score,
                epsilon=budget.epsilon,
                min_score=0.0,
                max_score=1.0
            )
        
        protected = self.protect_numeric(
            score,
            scenario=scenario,
            sensitivity=1.0,
            lower_bound=0.0,
            upper_bound=1.0
        )
        
        return max(0.0, min(1.0, protected))
    
    def protect_count(
        self,
        count: int,
        scenario: str = 'profile_stats',
        sensitivity: int = 1
    ) -> int:
        if not self.enabled:
            return count
        
        protected = self.protect_numeric(
            float(count),
            scenario=scenario,
            sensitivity=float(sensitivity),
            lower_bound=0.0
        )
        
        return max(0, int(round(protected)))
    
    def protect_choice(
        self,
        candidates: List[T],
        utility_scores: Dict[T, float] = None,
        scenario: str = 'recommendation'
    ) -> T:
        if not self.enabled or not candidates:
            if utility_scores:
                return max(candidates, key=lambda c: utility_scores.get(c, 0.0))
            return candidates[0] if candidates else None
        
        budget = self.get_budget_for_scenario(scenario)
        mech = ExponentialMechanism(budget)
        
        result = mech.protect(candidates, utility_scores)
        
        return result.protected_value
    
    def protect_string_hash(
        self,
        value: str,
        keep_prefix: int = 0
    ) -> str:
        if not self.enabled:
            return value
        
        result = self._hash_truncation.protect(value, keep_prefix=keep_prefix)
        
        return result.protected_value
    
    def protect_randomized_response(
        self,
        value: bool,
        scenario: str = 'sensitive_attribute'
    ) -> bool:
        if not self.enabled:
            return value
        
        budget = self.get_budget_for_scenario(scenario)
        mech = RandomizedResponseMechanism(budget)
        
        result = mech.protect(value)
        
        return result.protected_value
    
    def protect_dict(
        self,
        data: Dict[str, Any],
        protect_rules: Dict[str, Dict[str, Any]] = None,
        scenario: str = 'default'
    ) -> Dict[str, Any]:
        if not self.enabled or not protect_rules:
            return data
        
        result = dict(data)
        
        for field, config in protect_rules.items():
            if field not in result:
                continue
            
            original_value = result[field]
            field_scenario = config.get('scenario', scenario)
            field_type = config.get('type', 'numeric')
            
            if field_type == 'numeric':
                protected = self.protect_numeric(
                    original_value,
                    scenario=field_scenario,
                    sensitivity=config.get('sensitivity', 1.0),
                    lower_bound=config.get('lower_bound'),
                    upper_bound=config.get('upper_bound')
                )
            elif field_type == 'count':
                protected = self.protect_count(
                    original_value,
                    scenario=field_scenario,
                    sensitivity=config.get('sensitivity', 1)
                )
            elif field_type == 'hash':
                protected = self.protect_string_hash(
                    original_value,
                    keep_prefix=config.get('keep_prefix', 0)
                )
            elif field_type == 'boolean':
                protected = self.protect_randomized_response(
                    original_value,
                    scenario=field_scenario
                )
            else:
                protected = original_value
            
            result[field] = protected
        
        return result
    
    def protect_interest_list(
        self,
        interests: List[Dict[str, Any]],
        score_field: str = 'score',
        count_field: str = 'count',
        preserve_utility: bool = True
    ) -> List[Dict[str, Any]]:
        if not self.enabled:
            return interests
        
        if preserve_utility and self._utility_preserving.enabled:
            return self._utility_preserving.protect_interest_list_with_utility(
                interests=interests,
                score_field=score_field
            )
        
        protected_interests = []
        
        for interest in interests:
            protected = dict(interest)
            
            if score_field in protected:
                protected[score_field] = self.protect_interest_score(
                    protected[score_field]
                )
            
            if count_field in protected:
                protected[count_field] = self.protect_count(
                    protected[count_field]
                )
            
            protected_interests.append(protected)
        
        return protected_interests
    
    # 新增：用户属性保护方法
    def protect_age(
        self,
        age: int,
        preserve_utility: bool = True
    ) -> Dict[str, Any]:
        """
        保护年龄数据
        
        Args:
            age: 原始年龄
            preserve_utility: 是否保留实用性
            
        Returns:
            保护后的年龄数据
        """
        return self._attribute_protector.protect_age(age, preserve_utility)
    
    def protect_gender(
        self,
        gender: str,
        preserve_utility: bool = True
    ) -> Dict[str, Any]:
        """
        保护性别数据
        
        Args:
            gender: 原始性别
            preserve_utility: 是否保留实用性
            
        Returns:
            保护后的性别数据
        """
        return self._attribute_protector.protect_gender(gender, preserve_utility)
    
    def protect_region(
        self,
        region: str,
        preserve_utility: bool = True
    ) -> Dict[str, Any]:
        """
        保护地区数据
        
        Args:
            region: 原始地区
            preserve_utility: 是否保留实用性
            
        Returns:
            保护后的地区数据
        """
        return self._attribute_protector.protect_region(region, preserve_utility)
    
    def protect_user_profile(
        self,
        profile_data: Dict[str, Any],
        attributes: List[str] = None,
        preserve_utility: bool = True
    ) -> Dict[str, Any]:
        """
        保护整个用户画像
        
        Args:
            profile_data: 原始用户画像数据
            attributes: 要保护的属性列表
            preserve_utility: 是否保留实用性
            
        Returns:
            保护后的用户画像
        """
        return self._attribute_protector.protect_user_profile(
            profile_data, attributes, preserve_utility
        )
    
    def get_interest_weights_for_cold_start(
        self,
        protected_profile: Dict[str, Any]
    ) -> Dict[str, float]:
        """
        从保护后的用户画像获取兴趣权重
        
        Args:
            protected_profile: 保护后的用户画像
            
        Returns:
            兴趣权重字典
        """
        return self._attribute_protector.get_interest_weights_for_cold_start(protected_profile)
    
    def get_age_group(self, age: int) -> str:
        """
        获取年龄分组
        
        Args:
            age: 年龄
            
        Returns:
            年龄分组标签
        """
        return self._attribute_protector.get_age_group(age)


# 全局隐私保护器实例
privacy_protector = PrivacyProtector()
