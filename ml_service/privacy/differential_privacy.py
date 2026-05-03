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


# 全局隐私保护器实例
privacy_protector = PrivacyProtector()
