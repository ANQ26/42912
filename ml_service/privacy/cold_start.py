"""
兴趣冷启动一键生成模块（Interest Cold Start Generation）
解决新用户没有历史行为数据时的推荐问题

冷启动问题是推荐系统中的经典挑战：
1. 新用户没有历史行为数据
2. 无法构建准确的用户画像
3. 无法生成个性化推荐

本模块提供多种解决方案：
1. 基于人口统计学信息的兴趣推断
2. 基于场景的默认兴趣模板
3. 基于显式反馈的快速生成（问卷、选择）
4. 基于热门内容的探索式推荐
5. 一键生成API接口
"""

import math
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np

from ml_service.config import settings
from ml_service.logger import logger


class UserSegment(Enum):
    """
    用户细分群体
    """
    STUDENT = "student"
    PROFESSIONAL = "professional"
    HOMEMAKER = "homemaker"
    RETIRED = "retired"
    ENTREPRENEUR = "entrepreneur"
    FREELANCER = "freelancer"
    PARENT = "parent"
    TEENAGER = "teenager"
    ELDERLY = "elderly"
    GENERAL = "general"


class ContentCategory(Enum):
    """
    内容类别
    """
    NEWS = "news"
    COURSE = "course"
    MOVIE = "movie"
    SERVICE = "service"
    BOOK = "book"
    MUSIC = "music"
    GAME = "game"
    FITNESS = "fitness"
    FOOD = "food"
    TRAVEL = "travel"
    TECH = "tech"
    FINANCE = "finance"
    HEALTH = "health"
    LIFESTYLE = "lifestyle"
    EDUCATION = "education"


@dataclass
class InterestTemplate:
    """
    兴趣模板
    """
    segment: UserSegment
    name: str
    description: str
    
    core_interests: List[Dict[str, Any]]
    secondary_interests: List[Dict[str, Any]]
    exploration_interests: List[Dict[str, Any]]
    
    age_range: Optional[Tuple[int, int]] = None
    gender: Optional[str] = None
    regions: Optional[List[str]] = None
    
    # 优先级权重
    core_weight: float = 0.6
    secondary_weight: float = 0.3
    exploration_weight: float = 0.1
    
    tags: List[str] = field(default_factory=list)


@dataclass
class QuickProfileInput:
    """
    快速画像输入（用于一键生成）
    """
    user_id: str
    
    # 人口统计学信息
    age: Optional[int] = None
    gender: Optional[str] = None
    region: Optional[str] = None
    
    # 职业/身份
    segment: Optional[UserSegment] = None
    occupation: Optional[str] = None
    
    # 显式兴趣选择（用户主动选择的类别）
    selected_categories: List[str] = field(default_factory=list)
    
    # 不感兴趣的类别
    disliked_categories: List[str] = field(default_factory=list)
    
    # 内容偏好
    content_preferences: Dict[str, float] = field(default_factory=dict)
    
    # 时间偏好（何时活跃）
    active_hours: List[int] = field(default_factory=list)
    
    # 设备偏好
    device_preference: Optional[str] = None
    
    # 额外元数据
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GeneratedProfile:
    """
    生成的用户画像
    """
    user_id: str
    generated_at: datetime
    
    # 兴趣列表
    interests: List[Dict[str, Any]]
    
    # 内容偏好分布
    content_preferences: Dict[str, float]
    
    # 来源信息
    source: str
    source_details: Dict[str, Any]
    
    # 置信度
    confidence: float
    
    # 建议的探索内容
    exploration_suggestions: List[Dict[str, Any]]
    
    # 快速生成的模板匹配
    matched_segment: Optional[UserSegment] = None
    
    metadata: Dict[str, Any] = field(default_factory=dict)


class InterestTemplateRepository:
    """
    兴趣模板仓库
    预定义各种用户群体的兴趣模板
    """
    
    def __init__(self):
        self.templates: Dict[UserSegment, InterestTemplate] = {}
        self._initialize_default_templates()
    
    def _initialize_default_templates(self) -> None:
        """
        初始化默认兴趣模板
        """
        
        # 学生模板
        self.templates[UserSegment.STUDENT] = InterestTemplate(
            segment=UserSegment.STUDENT,
            name="学生群体",
            description="在校学生，关注学习、娱乐、社交",
            age_range=(12, 25),
            core_interests=[
                {"category": "education", "sub_category": "course", "base_score": 0.85, "tags": ["learning", "study"]},
                {"category": "entertainment", "sub_category": "game", "base_score": 0.8, "tags": ["gaming", "leisure"]},
                {"category": "social", "sub_category": "lifestyle", "base_score": 0.75, "tags": ["social", "trend"]},
            ],
            secondary_interests=[
                {"category": "news", "sub_category": "tech", "base_score": 0.6, "tags": ["tech", "innovation"]},
                {"category": "lifestyle", "sub_category": "fashion", "base_score": 0.55, "tags": ["fashion", "trend"]},
                {"category": "entertainment", "sub_category": "movie", "base_score": 0.7, "tags": ["movie", "entertainment"]},
            ],
            exploration_interests=[
                {"category": "fitness", "sub_category": "sports", "base_score": 0.4, "tags": ["sports", "fitness"]},
                {"category": "finance", "sub_category": "investment", "base_score": 0.3, "tags": ["finance", "investment"]},
            ],
            tags=["student", "young", "learning", "gaming"]
        )
        
        # 职场人士模板
        self.templates[UserSegment.PROFESSIONAL] = InterestTemplate(
            segment=UserSegment.PROFESSIONAL,
            name="职场人士",
            description="上班族，关注职业发展、效率提升、品质生活",
            age_range=(22, 45),
            core_interests=[
                {"category": "career", "sub_category": "course", "base_score": 0.8, "tags": ["career", "promotion"]},
                {"category": "finance", "sub_category": "investment", "base_score": 0.75, "tags": ["finance", "wealth"]},
                {"category": "news", "sub_category": "business", "base_score": 0.7, "tags": ["business", "economy"]},
            ],
            secondary_interests=[
                {"category": "health", "sub_category": "fitness", "base_score": 0.6, "tags": ["health", "fitness"]},
                {"category": "lifestyle", "sub_category": "food", "base_score": 0.55, "tags": ["food", "dining"]},
                {"category": "travel", "sub_category": "leisure", "base_score": 0.5, "tags": ["travel", "vacation"]},
            ],
            exploration_interests=[
                {"category": "tech", "sub_category": "productivity", "base_score": 0.45, "tags": ["tech", "productivity"]},
                {"category": "education", "sub_category": "certification", "base_score": 0.4, "tags": ["certification", "skill"]},
            ],
            tags=["professional", "working", "career", "finance"]
        )
        
        # 宝妈/家庭主妇模板
        self.templates[UserSegment.PARENT] = InterestTemplate(
            segment=UserSegment.PARENT,
            name="家长群体",
            description="有孩子的家庭，关注育儿、家庭生活、教育",
            age_range=(25, 50),
            core_interests=[
                {"category": "parenting", "sub_category": "education", "base_score": 0.9, "tags": ["parenting", "kids"]},
                {"category": "lifestyle", "sub_category": "family", "base_score": 0.8, "tags": ["family", "home"]},
                {"category": "health", "sub_category": "children", "base_score": 0.75, "tags": ["health", "children"]},
            ],
            secondary_interests=[
                {"category": "education", "sub_category": "tutorial", "base_score": 0.65, "tags": ["education", "tutorial"]},
                {"category": "food", "sub_category": "recipe", "base_score": 0.6, "tags": ["cooking", "recipe"]},
                {"category": "lifestyle", "sub_category": "home", "base_score": 0.55, "tags": ["home", "decor"]},
            ],
            exploration_interests=[
                {"category": "travel", "sub_category": "family", "base_score": 0.4, "tags": ["family", "travel"]},
                {"category": "finance", "sub_category": "saving", "base_score": 0.35, "tags": ["saving", "budget"]},
            ],
            tags=["parent", "family", "kids", "home"]
        )
        
        # 退休人士模板
        self.templates[UserSegment.RETIRED] = InterestTemplate(
            segment=UserSegment.RETIRED,
            name="退休群体",
            description="退休人员，关注健康、休闲、社交",
            age_range=(55, 100),
            core_interests=[
                {"category": "health", "sub_category": "wellness", "base_score": 0.85, "tags": ["health", "wellness"]},
                {"category": "lifestyle", "sub_category": "leisure", "base_score": 0.75, "tags": ["leisure", "hobby"]},
                {"category": "news", "sub_category": "general", "base_score": 0.7, "tags": ["news", "current"]},
            ],
            secondary_interests=[
                {"category": "travel", "sub_category": "leisure", "base_score": 0.55, "tags": ["travel", "tour"]},
                {"category": "finance", "sub_category": "retirement", "base_score": 0.5, "tags": ["retirement", "finance"]},
                {"category": "social", "sub_category": "community", "base_score": 0.5, "tags": ["community", "social"]},
            ],
            exploration_interests=[
                {"category": "education", "sub_category": "hobby", "base_score": 0.35, "tags": ["hobby", "learning"]},
                {"category": "entertainment", "sub_category": "classic", "base_score": 0.3, "tags": ["classic", "nostalgia"]},
            ],
            tags=["retired", "elderly", "health", "leisure"]
        )
        
        # 科技爱好者模板
        self.templates[UserSegment.TECH] = InterestTemplate(
            segment=UserSegment.TECH,
            name="科技爱好者",
            description="关注科技创新、数码产品、编程开发",
            age_range=(18, 45),
            core_interests=[
                {"category": "tech", "sub_category": "news", "base_score": 0.9, "tags": ["tech", "innovation"]},
                {"category": "tech", "sub_category": "programming", "base_score": 0.85, "tags": ["coding", "developer"]},
                {"category": "tech", "sub_category": "gadget", "base_score": 0.8, "tags": ["gadget", "device"]},
            ],
            secondary_interests=[
                {"category": "finance", "sub_category": "crypto", "base_score": 0.55, "tags": ["crypto", "blockchain"]},
                {"category": "game", "sub_category": "pc", "base_score": 0.6, "tags": ["gaming", "pc"]},
                {"category": "education", "sub_category": "tech", "base_score": 0.5, "tags": ["learning", "tech"]},
            ],
            exploration_interests=[
                {"category": "science", "sub_category": "research", "base_score": 0.4, "tags": ["science", "research"]},
                {"category": "lifestyle", "sub_category": "minimalist", "base_score": 0.3, "tags": ["minimalist", "productivity"]},
            ],
            tags=["tech", "developer", "coding", "innovation"]
        )
        
        # 通用模板
        self.templates[UserSegment.GENERAL] = InterestTemplate(
            segment=UserSegment.GENERAL,
            name="通用群体",
            description="通用兴趣模板，适用于大多数用户",
            core_interests=[
                {"category": "news", "sub_category": "general", "base_score": 0.6, "tags": ["news", "current"]},
                {"category": "entertainment", "sub_category": "movie", "base_score": 0.55, "tags": ["movie", "entertainment"]},
                {"category": "lifestyle", "sub_category": "general", "base_score": 0.5, "tags": ["lifestyle", "trend"]},
            ],
            secondary_interests=[
                {"category": "health", "sub_category": "general", "base_score": 0.45, "tags": ["health", "wellness"]},
                {"category": "tech", "sub_category": "news", "base_score": 0.4, "tags": ["tech", "trend"]},
                {"category": "travel", "sub_category": "general", "base_score": 0.35, "tags": ["travel", "leisure"]},
            ],
            exploration_interests=[
                {"category": "education", "sub_category": "general", "base_score": 0.3, "tags": ["learning", "course"]},
                {"category": "finance", "sub_category": "general", "base_score": 0.25, "tags": ["finance", "investment"]},
            ],
            tags=["general", "mixed"]
        )
        
        # 青少年模板
        self.templates[UserSegment.TEENAGER] = InterestTemplate(
            segment=UserSegment.TEENAGER,
            name="青少年群体",
            description="13-18岁青少年，关注娱乐、社交、学习",
            age_range=(13, 18),
            core_interests=[
                {"category": "entertainment", "sub_category": "game", "base_score": 0.85, "tags": ["gaming", "trend"]},
                {"category": "social", "sub_category": "media", "base_score": 0.8, "tags": ["social", "media"]},
                {"category": "entertainment", "sub_category": "music", "base_score": 0.75, "tags": ["music", "trend"]},
            ],
            secondary_interests=[
                {"category": "education", "sub_category": "homework", "base_score": 0.5, "tags": ["study", "homework"]},
                {"category": "lifestyle", "sub_category": "fashion", "base_score": 0.55, "tags": ["fashion", "trend"]},
                {"category": "entertainment", "sub_category": "movie", "base_score": 0.6, "tags": ["movie", "trend"]},
            ],
            exploration_interests=[
                {"category": "tech", "sub_category": "gadget", "base_score": 0.45, "tags": ["gadget", "tech"]},
                {"category": "fitness", "sub_category": "sports", "base_score": 0.4, "tags": ["sports", "fitness"]},
            ],
            tags=["teenager", "young", "gaming", "social"]
        )
        
        logger.info(f"Initialized {len(self.templates)} interest templates")
    
    def get_template(self, segment: UserSegment) -> Optional[InterestTemplate]:
        """
        获取特定群体的兴趣模板
        
        Args:
            segment: 用户细分群体
            
        Returns:
            InterestTemplate 或 None
        """
        return self.templates.get(segment)
    
    def find_best_match(
        self,
        age: Optional[int] = None,
        gender: Optional[str] = None,
        segment: Optional[UserSegment] = None,
        selected_categories: List[str] = None
    ) -> Tuple[InterestTemplate, float]:
        """
        根据用户特征找到最佳匹配的模板
        
        Args:
            age: 年龄
            gender: 性别
            segment: 明确指定的群体
            selected_categories: 用户选择的类别
            
        Returns:
            (最佳模板, 匹配置信度)
        """
        # 如果明确指定了群体，直接使用
        if segment and segment in self.templates:
            return self.templates[segment], 0.9
        
        # 基于年龄和性别进行匹配
        candidates = []
        
        for tmpl_segment, template in self.templates.items():
            score = 0.0
            
            # 年龄匹配
            if age is not None and template.age_range:
                min_age, max_age = template.age_range
                if min_age <= age <= max_age:
                    score += 0.4
                else:
                    # 计算年龄距离的衰减分数
                    distance = min(abs(age - min_age), abs(age - max_age))
                    age_penalty = distance * 0.02
                    score += max(0.0, 0.4 - age_penalty)
            
            # 性别匹配（如果模板有性别偏好）
            if gender and template.gender:
                if gender == template.gender:
                    score += 0.2
            
            # 用户选择的类别匹配
            if selected_categories:
                template_categories = set()
                for interest in template.core_interests + template.secondary_interests:
                    template_categories.add(interest.get("category"))
                    template_categories.add(interest.get("sub_category"))
                
                match_count = 0
                for cat in selected_categories:
                    if cat in template_categories:
                        match_count += 1
                
                if selected_categories:
                    score += 0.4 * (match_count / len(selected_categories))
            
            # 通用模板作为备选
            if tmpl_segment == UserSegment.GENERAL:
                score = max(score, 0.3)
            
            candidates.append((template, score))
        
        # 按分数排序
        candidates.sort(key=lambda x: x[1], reverse=True)
        
        if candidates:
            return candidates[0]
        
        # 兜底返回通用模板
        return self.templates[UserSegment.GENERAL], 0.3


class ColdStartGenerator:
    """
    冷启动生成器
    提供多种方式生成新用户的初始兴趣画像
    """
    
    def __init__(self):
        self.template_repo = InterestTemplateRepository()
        
        # 类别到兴趣的映射
        self.category_to_interest = self._build_category_mapping()
        
        # 预计算的全局兴趣统计（用于基于热门的生成）
        self.global_interest_stats: Dict[str, float] = {}
        
        # 探索式推荐参数
        self.exploration_ratio = getattr(settings, 'COLD_START_EXPLORATION_RATIO', 0.3)
        
        logger.info("ColdStartGenerator initialized")
    
    def _build_category_mapping(self) -> Dict[str, Dict[str, Any]]:
        """
        构建内容类别到兴趣的映射
        
        Returns:
            类别映射字典
        """
        return {
            "news": {
                "category": "news",
                "sub_category": "general",
                "base_score": 0.6,
                "tags": ["news", "current"]
            },
            "tech": {
                "category": "tech",
                "sub_category": "news",
                "base_score": 0.7,
                "tags": ["tech", "innovation"]
            },
            "finance": {
                "category": "finance",
                "sub_category": "investment",
                "base_score": 0.65,
                "tags": ["finance", "wealth"]
            },
            "health": {
                "category": "health",
                "sub_category": "wellness",
                "base_score": 0.7,
                "tags": ["health", "wellness"]
            },
            "education": {
                "category": "education",
                "sub_category": "course",
                "base_score": 0.75,
                "tags": ["learning", "study"]
            },
            "course": {
                "category": "education",
                "sub_category": "course",
                "base_score": 0.75,
                "tags": ["learning", "course"]
            },
            "movie": {
                "category": "entertainment",
                "sub_category": "movie",
                "base_score": 0.65,
                "tags": ["movie", "entertainment"]
            },
            "game": {
                "category": "entertainment",
                "sub_category": "game",
                "base_score": 0.7,
                "tags": ["gaming", "entertainment"]
            },
            "music": {
                "category": "entertainment",
                "sub_category": "music",
                "base_score": 0.6,
                "tags": ["music", "entertainment"]
            },
            "food": {
                "category": "lifestyle",
                "sub_category": "food",
                "base_score": 0.55,
                "tags": ["food", "cooking"]
            },
            "travel": {
                "category": "travel",
                "sub_category": "leisure",
                "base_score": 0.5,
                "tags": ["travel", "vacation"]
            },
            "fitness": {
                "category": "health",
                "sub_category": "fitness",
                "base_score": 0.6,
                "tags": ["fitness", "sports"]
            },
            "sports": {
                "category": "fitness",
                "sub_category": "sports",
                "base_score": 0.6,
                "tags": ["sports", "fitness"]
            },
            "lifestyle": {
                "category": "lifestyle",
                "sub_category": "general",
                "base_score": 0.5,
                "tags": ["lifestyle", "trend"]
            },
            "service": {
                "category": "service",
                "sub_category": "general",
                "base_score": 0.45,
                "tags": ["service", "utility"]
            },
            "book": {
                "category": "education",
                "sub_category": "reading",
                "base_score": 0.55,
                "tags": ["reading", "book"]
            },
        }
    
    def generate_from_template(
        self,
        user_id: str,
        segment: Optional[UserSegment] = None,
        age: Optional[int] = None,
        gender: Optional[str] = None,
        selected_categories: List[str] = None,
        disliked_categories: List[str] = None
    ) -> GeneratedProfile:
        """
        基于模板生成用户画像
        
        Args:
            user_id: 用户ID
            segment: 用户群体
            age: 年龄
            gender: 性别
            selected_categories: 选择的类别
            disliked_categories: 不喜欢的类别
            
        Returns:
            GeneratedProfile
        """
        # 找到最佳匹配的模板
        template, match_score = self.template_repo.find_best_match(
            age=age,
            gender=gender,
            segment=segment,
            selected_categories=selected_categories
        )
        
        logger.info(
            f"Generating profile for user {user_id} using template: {template.name}, "
            f"match score: {match_score:.2f}"
        )
        
        # 生成兴趣列表
        interests = []
        content_preferences = {}
        
        # 核心兴趣（高权重）
        for interest in template.core_interests:
            interest_item = self._create_interest_item(
                interest,
                weight=template.core_weight,
                confidence=match_score,
                is_core=True
            )
            interests.append(interest_item)
            
            # 更新内容偏好
            category = interest.get("category")
            sub_category = interest.get("sub_category")
            content_preferences[f"{category}_{sub_category}"] = (
                interest.get("base_score", 0.5) * template.core_weight
            )
        
        # 次要兴趣
        for interest in template.secondary_interests:
            interest_item = self._create_interest_item(
                interest,
                weight=template.secondary_weight,
                confidence=match_score * 0.8,
                is_core=False
            )
            interests.append(interest_item)
            
            category = interest.get("category")
            sub_category = interest.get("sub_category")
            content_preferences[f"{category}_{sub_category}"] = (
                interest.get("base_score", 0.5) * template.secondary_weight
            )
        
        # 应用用户显式选择
        if selected_categories:
            for category in selected_categories:
                if category in self.category_to_interest:
                    interest_info = self.category_to_interest[category]
                    
                    # 检查是否已存在
                    exists = False
                    for existing in interests:
                        if (existing.get("category") == interest_info.get("category") and
                            existing.get("sub_category") == interest_info.get("sub_category")):
                            # 增强已有兴趣
                            existing["score"] = min(1.0, existing.get("score", 0) + 0.2)
                            existing["confidence"] = min(1.0, existing.get("confidence", 0) + 0.1)
                            exists = True
                            break
                    
                    if not exists:
                        # 添加新兴趣
                        interest_item = self._create_interest_item(
                            interest_info,
                            weight=0.5,
                            confidence=0.8,
                            is_core=False
                        )
                        interests.append(interest_item)
        
        # 应用不喜欢的类别
        if disliked_categories:
            disliked_set = set(disliked_categories)
            interests = [
                i for i in interests
                if i.get("category") not in disliked_set
                and i.get("sub_category") not in disliked_set
            ]
            
            # 从内容偏好中移除
            for key in list(content_preferences.keys()):
                for disliked in disliked_categories:
                    if disliked in key:
                        del content_preferences[key]
                        break
        
        # 生成探索建议
        exploration_suggestions = self._generate_exploration_suggestions(
            template,
            selected_categories,
            disliked_categories
        )
        
        # 按分数排序
        interests.sort(key=lambda x: x.get("score", 0), reverse=True)
        
        # 计算整体置信度
        overall_confidence = min(1.0, match_score + 0.1 * (len(selected_categories or []) > 0))
        
        return GeneratedProfile(
            user_id=user_id,
            generated_at=datetime.now(),
            interests=interests,
            content_preferences=content_preferences,
            source="template",
            source_details={
                "template_name": template.name,
                "template_segment": template.segment.value,
                "match_score": match_score
            },
            confidence=overall_confidence,
            exploration_suggestions=exploration_suggestions,
            matched_segment=template.segment,
            metadata={
                "age": age,
                "gender": gender,
                "selected_categories": selected_categories,
                "disliked_categories": disliked_categories
            }
        )
    
    def generate_from_quick_input(
        self,
        quick_input: QuickProfileInput
    ) -> GeneratedProfile:
        """
        从快速输入（一键生成）生成用户画像
        
        Args:
            quick_input: 快速输入数据
            
        Returns:
            GeneratedProfile
        """
        logger.info(f"Generating quick profile for user {quick_input.user_id}")
        
        # 首先基于模板生成
        profile = self.generate_from_template(
            user_id=quick_input.user_id,
            segment=quick_input.segment,
            age=quick_input.age,
            gender=quick_input.gender,
            selected_categories=quick_input.selected_categories,
            disliked_categories=quick_input.disliked_categories
        )
        
        # 应用额外的内容偏好
        if quick_input.content_preferences:
            for category, preference in quick_input.content_preferences.items():
                # 查找并更新对应的兴趣
                for interest in profile.interests:
                    if interest.get("category") == category or interest.get("sub_category") == category:
                        # 根据偏好调整分数
                        if preference > 0.8:
                            interest["score"] = min(1.0, interest.get("score", 0) * 1.3)
                        elif preference < 0.3:
                            interest["score"] = interest.get("score", 0) * 0.7
                
                # 更新内容偏好
                profile.content_preferences[category] = preference
        
        # 更新元数据
        profile.source = "quick_input"
        profile.source_details["input_fields"] = [
            k for k, v in quick_input.__dict__.items()
            if v is not None and v != [] and v != {}
        ]
        
        # 提升置信度（因为有更多输入信息）
        additional_fields = len([
            v for v in [
                quick_input.occupation,
                quick_input.region,
                quick_input.device_preference,
                quick_input.active_hours
            ] if v
        ])
        
        profile.confidence = min(1.0, profile.confidence + 0.05 * additional_fields)
        
        # 添加活跃时间信息
        if quick_input.active_hours:
            profile.metadata["active_hours"] = quick_input.active_hours
        
        # 重新排序兴趣
        profile.interests.sort(key=lambda x: x.get("score", 0), reverse=True)
        
        return profile
    
    def generate_for_cold_start(
        self,
        user_id: str,
        global_stats: Dict[str, float] = None,
        exploration_ratio: float = None
    ) -> GeneratedProfile:
        """
        纯冷启动生成（没有任何用户信息）
        基于全局热门统计和探索式推荐
        
        Args:
            user_id: 用户ID
            global_stats: 全局兴趣统计
            exploration_ratio: 探索比例
            
        Returns:
            GeneratedProfile
        """
        logger.info(f"Generating cold start profile for user {user_id} (no info)")
        
        if exploration_ratio is None:
            exploration_ratio = self.exploration_ratio
        
        # 使用全局统计或默认值
        if global_stats:
            self.global_interest_stats = global_stats
        
        if not self.global_interest_stats:
            # 默认的热门兴趣分布
            self.global_interest_stats = {
                "news": 0.6,
                "entertainment": 0.55,
                "lifestyle": 0.5,
                "tech": 0.45,
                "health": 0.4,
                "education": 0.35,
            }
        
        # 生成基于热门的兴趣
        interests = []
        content_preferences = {}
        
        for category, popularity in self.global_interest_stats.items():
            if category in self.category_to_interest:
                interest_info = self.category_to_interest[category]
                
                # 基础分数 = 热门度 * (1 - 探索比例)
                base_score = popularity * (1 - exploration_ratio)
                
                interest_item = self._create_interest_item(
                    interest_info,
                    weight=1.0,
                    confidence=0.3,  # 冷启动置信度低
                    is_core=False
                )
                
                # 调整分数
                interest_item["score"] = base_score
                interest_item["is_cold_start"] = True
                
                interests.append(interest_item)
                content_preferences[category] = popularity
        
        # 生成探索建议（高探索比例）
        exploration_suggestions = self._generate_cold_start_exploration(exploration_ratio)
        
        # 按分数排序
        interests.sort(key=lambda x: x.get("score", 0), reverse=True)
        
        return GeneratedProfile(
            user_id=user_id,
            generated_at=datetime.now(),
            interests=interests,
            content_preferences=content_preferences,
            source="cold_start",
            source_details={
                "exploration_ratio": exploration_ratio,
                "based_on_global_stats": True
            },
            confidence=0.2,  # 纯冷启动置信度低
            exploration_suggestions=exploration_suggestions,
            matched_segment=UserSegment.GENERAL,
            metadata={
                "is_pure_cold_start": True,
                "global_stats_used": list(self.global_interest_stats.keys())
            }
        )
    
    def _create_interest_item(
        self,
        interest_data: Dict[str, Any],
        weight: float,
        confidence: float,
        is_core: bool
    ) -> Dict[str, Any]:
        """
        创建兴趣项
        
        Args:
            interest_data: 兴趣数据
            weight: 权重
            confidence: 置信度
            is_core: 是否核心兴趣
            
        Returns:
            兴趣字典
        """
        base_score = interest_data.get("base_score", 0.5)
        final_score = base_score * weight
        
        # 添加一些随机性（探索）
        noise = np.random.normal(0, 0.05)
        final_score = max(0.0, min(1.0, final_score + noise))
        
        return {
            "category": interest_data.get("category", "general"),
            "sub_category": interest_data.get("sub_category", "general"),
            "score": final_score,
            "confidence": confidence,
            "is_core": is_core,
            "tags": interest_data.get("tags", []),
            "first_seen_at": datetime.now().isoformat(),
            "last_updated_at": datetime.now().isoformat(),
            "click_count": 0,
            "view_count": 0,
            "is_long_term": is_core and confidence > 0.7,
        }
    
    def _generate_exploration_suggestions(
        self,
        template: InterestTemplate,
        selected_categories: List[str] = None,
        disliked_categories: List[str] = None
    ) -> List[Dict[str, Any]]:
        """
        生成探索建议
        
        Args:
            template: 兴趣模板
            selected_categories: 已选类别
            disliked_categories: 不喜欢的类别
            
        Returns:
            探索建议列表
        """
        suggestions = []
        disliked_set = set(disliked_categories or [])
        
        for interest in template.exploration_interests:
            category = interest.get("category")
            sub_category = interest.get("sub_category")
            
            if category in disliked_set or sub_category in disliked_set:
                continue
            
            suggestion = {
                "category": category,
                "sub_category": sub_category,
                "suggested_score": interest.get("base_score", 0.3),
                "exploration_priority": "medium",
                "reason": f"Based on {template.name} profile",
                "tags": interest.get("tags", [])
            }
            
            suggestions.append(suggestion)
        
        # 按分数排序
        suggestions.sort(key=lambda x: x.get("suggested_score", 0), reverse=True)
        
        return suggestions[:5]  # 最多返回5个探索建议
    
    def _generate_cold_start_exploration(
        self,
        exploration_ratio: float
    ) -> List[Dict[str, Any]]:
        """
        生成冷启动探索建议
        
        Args:
            exploration_ratio: 探索比例
            
        Returns:
            探索建议列表
        """
        # 对于冷启动，推荐多样化的探索内容
        exploration_categories = [
            ("tech", "news", "Discover tech trends", "high"),
            ("education", "course", "Learn something new", "high"),
            ("health", "fitness", "Explore wellness", "medium"),
            ("travel", "leisure", "Find travel inspiration", "medium"),
            ("finance", "investment", "Learn about finance", "low"),
        ]
        
        suggestions = []
        for category, sub_category, reason, priority in exploration_categories:
            if category in self.category_to_interest:
                base_score = self.category_to_interest[category].get("base_score", 0.3)
                
                suggestions.append({
                    "category": category,
                    "sub_category": sub_category,
                    "suggested_score": base_score * exploration_ratio,
                    "exploration_priority": priority,
                    "reason": reason,
                    "tags": ["exploration", "cold_start"]
                })
        
        return suggestions
    
    def update_global_stats(self, interest_stats: Dict[str, float]) -> None:
        """
        更新全局兴趣统计
        
        Args:
            interest_stats: 兴趣统计字典
        """
        self.global_interest_stats = interest_stats
        logger.info(f"Updated global interest stats with {len(interest_stats)} categories")
    
    def get_available_templates(self) -> List[Dict[str, Any]]:
        """
        获取所有可用的模板信息（用于前端展示）
        
        Returns:
            模板信息列表
        """
        templates_info = []
        
        for segment, template in self.template_repo.templates.items():
            templates_info.append({
                "segment": segment.value,
                "name": template.name,
                "description": template.description,
                "age_range": template.age_range,
                "core_interests_count": len(template.core_interests),
                "tags": template.tags
            })
        
        return templates_info
    
    def get_quick_questions(self) -> List[Dict[str, Any]]:
        """
        获取快速画像问卷问题（用于前端展示）
        
        Returns:
            问题列表
        """
        return [
            {
                "id": "age_group",
                "type": "single_choice",
                "question": "您的年龄段是？",
                "options": [
                    {"value": "13-18", "label": "13-18岁", "segment": "teenager"},
                    {"value": "19-25", "label": "19-25岁", "segment": "student"},
                    {"value": "26-35", "label": "26-35岁", "segment": "professional"},
                    {"value": "36-45", "label": "36-45岁", "segment": "parent"},
                    {"value": "46-55", "label": "46-55岁", "segment": "professional"},
                    {"value": "56+", "label": "56岁以上", "segment": "retired"},
                ]
            },
            {
                "id": "interests",
                "type": "multiple_choice",
                "question": "您感兴趣的内容类型是？（可多选）",
                "options": [
                    {"value": "tech", "label": "科技数码", "icon": "💻"},
                    {"value": "finance", "label": "投资理财", "icon": "💰"},
                    {"value": "health", "label": "健康养生", "icon": "❤️"},
                    {"value": "education", "label": "学习教育", "icon": "📚"},
                    {"value": "entertainment", "label": "娱乐休闲", "icon": "🎮"},
                    {"value": "lifestyle", "label": "生活方式", "icon": "🏠"},
                    {"value": "travel", "label": "旅游出行", "icon": "✈️"},
                    {"value": "food", "label": "美食烹饪", "icon": "🍳"},
                ]
            },
            {
                "id": "occupation",
                "type": "single_choice",
                "question": "您的职业身份是？",
                "options": [
                    {"value": "student", "label": "学生", "segment": "student"},
                    {"value": "professional", "label": "上班族", "segment": "professional"},
                    {"value": "parent", "label": "全职父母", "segment": "parent"},
                    {"value": "freelancer", "label": "自由职业", "segment": "freelancer"},
                    {"value": "retired", "label": "退休人员", "segment": "retired"},
                    {"value": "other", "label": "其他", "segment": "general"},
                ]
            }
        ]


# 全局冷启动生成器实例
cold_start_generator = ColdStartGenerator()


@dataclass
class MultiFeatureCrossTemplate:
    """
    多特征交叉模板
    结合年龄、性别、地区等多维度特征生成更精准的兴趣画像
    
    特征组合类型：
    - 年龄 + 性别
    - 年龄 + 地区
    - 性别 + 地区
    - 年龄 + 性别 + 地区（三特征交叉）
    """
    
    age_group: Optional[str] = None
    gender: Optional[str] = None
    region_type: Optional[str] = None
    
    template_id: str = ""
    description: str = ""
    
    interest_weights: Dict[str, float] = field(default_factory=dict)
    confidence: float = 0.5
    
    core_categories: List[str] = field(default_factory=list)
    secondary_categories: List[str] = field(default_factory=list)
    
    tags: List[str] = field(default_factory=list)
    
    def get_combined_key(self) -> str:
        """
        获取特征组合的唯一键
        
        Returns:
            组合键字符串
        """
        parts = []
        if self.age_group:
            parts.append(f"age:{self.age_group}")
        if self.gender:
            parts.append(f"gender:{self.gender}")
        if self.region_type:
            parts.append(f"region:{self.region_type}")
        return "|".join(parts) if parts else "default"
    
    def generate_interest_list(self) -> List[Dict[str, Any]]:
        """
        生成兴趣列表
        
        Returns:
            兴趣列表
        """
        interests = []
        now = datetime.now().isoformat()
        
        for category, weight in self.interest_weights.items():
            is_core = category in self.core_categories
            
            interest = {
                "category": category,
                "sub_category": "general",
                "score": weight,
                "confidence": self.confidence,
                "is_core": is_core,
                "is_multi_feature": True,
                "template_id": self.template_id,
                "first_seen_at": now,
                "last_updated_at": now,
                "click_count": 0,
                "view_count": 0,
            }
            interests.append(interest)
        
        interests.sort(key=lambda x: x["score"], reverse=True)
        return interests


class MultiFeatureCrossTemplateRepository:
    """
    多特征交叉模板仓库
    预定义各种特征组合的兴趣模板
    
    特征组合策略：
    1. 年龄分组：child, teenager, young_adult, adult, middle_aged, mature, senior, elderly
    2. 性别：male, female, other
    3. 地区类型：first_tier_city, second_tier_city, third_tier_city, rural
    """
    
    def __init__(self):
        self.templates: Dict[str, MultiFeatureCrossTemplate] = {}
        self._initialize_default_templates()
        
        logger.info(f"Initialized {len(self.templates)} multi-feature cross templates")
    
    def _initialize_default_templates(self) -> None:
        """
        初始化默认多特征交叉模板
        """
        
        templates_to_add = []
        
        templates_to_add.append(MultiFeatureCrossTemplate(
            age_group="young_adult",
            gender="male",
            region_type="first_tier_city",
            template_id="young_male_first_tier",
            description="一线城市年轻男性（18-24岁）",
            interest_weights={
                "tech": 0.9, "game": 0.85, "finance": 0.75,
                "career": 0.8, "education": 0.7, "travel": 0.65,
                "sport": 0.7, "fashion": 0.5, "music": 0.6
            },
            confidence=0.75,
            core_categories=["tech", "game", "finance", "career"],
            secondary_categories=["education", "travel", "sport"],
            tags=["young", "male", "first_tier", "tech_savvy"]
        ))
        
        templates_to_add.append(MultiFeatureCrossTemplate(
            age_group="young_adult",
            gender="female",
            region_type="first_tier_city",
            template_id="young_female_first_tier",
            description="一线城市年轻女性（18-24岁）",
            interest_weights={
                "fashion": 0.9, "beauty": 0.85, "social": 0.8,
                "education": 0.75, "career": 0.7, "travel": 0.75,
                "food": 0.7, "lifestyle": 0.8, "entertainment": 0.75
            },
            confidence=0.75,
            core_categories=["fashion", "beauty", "social", "lifestyle"],
            secondary_categories=["education", "travel", "entertainment"],
            tags=["young", "female", "first_tier", "fashion_conscious"]
        ))
        
        templates_to_add.append(MultiFeatureCrossTemplate(
            age_group="adult",
            gender="male",
            region_type="first_tier_city",
            template_id="adult_male_first_tier",
            description="一线城市成年男性（25-34岁）",
            interest_weights={
                "finance": 0.9, "career": 0.85, "tech": 0.8,
                "health": 0.7, "family": 0.75, "travel": 0.7,
                "sport": 0.65, "education": 0.6, "auto": 0.6
            },
            confidence=0.8,
            core_categories=["finance", "career", "tech", "family"],
            secondary_categories=["health", "travel", "education"],
            tags=["adult", "male", "first_tier", "career_focused"]
        ))
        
        templates_to_add.append(MultiFeatureCrossTemplate(
            age_group="adult",
            gender="female",
            region_type="first_tier_city",
            template_id="adult_female_first_tier",
            description="一线城市成年女性（25-34岁）",
            interest_weights={
                "parenting": 0.85, "family": 0.8, "health": 0.75,
                "fashion": 0.7, "beauty": 0.65, "education": 0.7,
                "food": 0.7, "travel": 0.65, "lifestyle": 0.75
            },
            confidence=0.8,
            core_categories=["parenting", "family", "health", "lifestyle"],
            secondary_categories=["fashion", "education", "food"],
            tags=["adult", "female", "first_tier", "family_focused"]
        ))
        
        templates_to_add.append(MultiFeatureCrossTemplate(
            age_group="young_adult",
            gender="male",
            region_type="second_tier_city",
            template_id="young_male_second_tier",
            description="二线城市年轻男性（18-24岁）",
            interest_weights={
                "game": 0.85, "tech": 0.75, "education": 0.7,
                "social": 0.7, "sport": 0.65, "travel": 0.55,
                "finance": 0.5, "music": 0.6, "movie": 0.65
            },
            confidence=0.7,
            core_categories=["game", "tech", "education", "social"],
            secondary_categories=["sport", "music", "movie"],
            tags=["young", "male", "second_tier", "gaming_focused"]
        ))
        
        templates_to_add.append(MultiFeatureCrossTemplate(
            age_group="adult",
            gender="male",
            region_type="third_tier_city",
            template_id="adult_male_third_tier",
            description="三线城市成年男性（25-34岁）",
            interest_weights={
                "family": 0.85, "local_service": 0.8, "health": 0.75,
                "education": 0.7, "lifestyle": 0.7, "sport": 0.6,
                "ecommerce": 0.65, "news": 0.6, "game": 0.55
            },
            confidence=0.7,
            core_categories=["family", "local_service", "health", "lifestyle"],
            secondary_categories=["education", "ecommerce", "sport"],
            tags=["adult", "male", "third_tier", "family_local"]
        ))
        
        templates_to_add.append(MultiFeatureCrossTemplate(
            age_group="middle_aged",
            gender="male",
            region_type="first_tier_city",
            template_id="middle_aged_male_first_tier",
            description="一线城市中年男性（35-44岁）",
            interest_weights={
                "finance": 0.9, "investment": 0.85, "health": 0.8,
                "family": 0.8, "career": 0.75, "travel": 0.7,
                "education": 0.65, "news": 0.7, "sport": 0.6
            },
            confidence=0.85,
            core_categories=["finance", "investment", "health", "family"],
            secondary_categories=["career", "travel", "news"],
            tags=["middle_aged", "male", "first_tier", "investment_focused"]
        ))
        
        templates_to_add.append(MultiFeatureCrossTemplate(
            age_group="middle_aged",
            gender="female",
            region_type="first_tier_city",
            template_id="middle_aged_female_first_tier",
            description="一线城市中年女性（35-44岁）",
            interest_weights={
                "parenting": 0.9, "education": 0.85, "health": 0.8,
                "family": 0.85, "lifestyle": 0.75, "travel": 0.7,
                "fashion": 0.65, "food": 0.7, "beauty": 0.6
            },
            confidence=0.85,
            core_categories=["parenting", "education", "health", "family"],
            secondary_categories=["lifestyle", "travel", "food"],
            tags=["middle_aged", "female", "first_tier", "parenting_focused"]
        ))
        
        templates_to_add.append(MultiFeatureCrossTemplate(
            age_group="senior",
            gender="male",
            region_type="first_tier_city",
            template_id="senior_male_first_tier",
            description="一线城市老年男性（55-64岁）",
            interest_weights={
                "health": 0.9, "finance": 0.75, "news": 0.8,
                "travel": 0.7, "leisure": 0.8, "family": 0.75,
                "community": 0.65, "wellness": 0.85, "investment": 0.7
            },
            confidence=0.8,
            core_categories=["health", "news", "leisure", "wellness"],
            secondary_categories=["finance", "travel", "family"],
            tags=["senior", "male", "first_tier", "health_leisure"]
        ))
        
        templates_to_add.append(MultiFeatureCrossTemplate(
            age_group="senior",
            gender="female",
            region_type="first_tier_city",
            template_id="senior_female_first_tier",
            description="一线城市老年女性（55-64岁）",
            interest_weights={
                "health": 0.9, "wellness": 0.9, "family": 0.85,
                "leisure": 0.8, "travel": 0.75, "community": 0.7,
                "lifestyle": 0.75, "food": 0.7, "news": 0.65
            },
            confidence=0.8,
            core_categories=["health", "wellness", "family", "leisure"],
            secondary_categories=["travel", "community", "lifestyle"],
            tags=["senior", "female", "first_tier", "health_family"]
        ))
        
        templates_to_add.append(MultiFeatureCrossTemplate(
            age_group="young_adult",
            gender="male",
            region_type="rural",
            template_id="young_male_rural",
            description="农村年轻男性（18-24岁）",
            interest_weights={
                "game": 0.8, "ecommerce": 0.75, "local_service": 0.7,
                "education": 0.65, "agriculture": 0.6, "tech": 0.55,
                "sport": 0.6, "music": 0.55, "movie": 0.6
            },
            confidence=0.65,
            core_categories=["game", "ecommerce", "local_service", "education"],
            secondary_categories=["agriculture", "sport", "movie"],
            tags=["young", "male", "rural", "gaming_ecommerce"]
        ))
        
        templates_to_add.append(MultiFeatureCrossTemplate(
            age_group="adult",
            gender="female",
            region_type="rural",
            template_id="adult_female_rural",
            description="农村成年女性（25-34岁）",
            interest_weights={
                "family": 0.9, "local_service": 0.85, "parenting": 0.8,
                "health": 0.75, "ecommerce": 0.7, "lifestyle": 0.7,
                "education": 0.65, "food": 0.65, "agriculture": 0.6
            },
            confidence=0.7,
            core_categories=["family", "local_service", "parenting", "health"],
            secondary_categories=["ecommerce", "education", "food"],
            tags=["adult", "female", "rural", "family_local"]
        ))
        
        for template in templates_to_add:
            self.templates[template.get_combined_key()] = template
    
    def find_best_template(
        self,
        age_group: Optional[str] = None,
        gender: Optional[str] = None,
        region_type: Optional[str] = None
    ) -> Tuple[Optional[MultiFeatureCrossTemplate], float]:
        """
        查找最佳匹配的多特征交叉模板
        
        Args:
            age_group: 年龄分组
            gender: 性别
            region_type: 地区类型
            
        Returns:
            (最佳模板, 匹配置信度)
        """
        if not age_group and not gender and not region_type:
            return None, 0.0
        
        best_score = -1.0
        best_template = None
        
        for key, template in self.templates.items():
            score = 0.0
            match_count = 0
            total_count = 0
            
            if age_group:
                total_count += 1
                if template.age_group == age_group:
                    score += 0.4
                    match_count += 1
                elif template.age_group:
                    score -= 0.1
            
            if gender:
                total_count += 1
                if template.gender == gender:
                    score += 0.3
                    match_count += 1
                elif template.gender:
                    score -= 0.05
            
            if region_type:
                total_count += 1
                if template.region_type == region_type:
                    score += 0.3
                    match_count += 1
                elif template.region_type:
                    score -= 0.05
            
            if match_count == total_count and match_count > 0:
                score += 0.2
            
            if score > best_score:
                best_score = score
                best_template = template
        
        if best_template:
            confidence = max(0.3, min(0.9, best_score))
            return best_template, confidence
        
        return None, 0.0
    
    def get_all_templates(self) -> List[MultiFeatureCrossTemplate]:
        """
        获取所有模板
        
        Returns:
            模板列表
        """
        return list(self.templates.values())


@dataclass
class ColdStartIterationState:
    """
    冷启动迭代状态
    跟踪用户从冷启动到稳定期的状态变化
    """
    
    user_id: str
    
    is_in_cold_start: bool = True
    cold_start_phase: str = "initial"
    
    initial_profile_generated_at: Optional[datetime] = None
    last_iteration_at: Optional[datetime] = None
    
    total_interactions: int = 0
    positive_interactions: int = 0
    negative_interactions: int = 0
    
    initial_interests: List[Dict[str, Any]] = field(default_factory=list)
    current_interests: List[Dict[str, Any]] = field(default_factory=list)
    
    exploration_rate: float = 0.3
    learning_rate: float = 0.1
    
    iteration_count: int = 0
    
    behavior_history: List[Dict[str, Any]] = field(default_factory=list)
    
    confidence_evolution: List[float] = field(default_factory=list)


@dataclass
class InteractionEvent:
    """
    交互事件
    记录用户的行为事件用于冷启动迭代
    """
    
    user_id: str
    event_type: str
    category: str
    sub_category: str
    item_id: str
    
    is_positive: bool
    engagement_score: float
    
    scenario: str = "default"
    timestamp: datetime = field(default_factory=datetime.now)
    
    metadata: Dict[str, Any] = field(default_factory=dict)


class ColdStartIterationManager:
    """
    冷启动后迭代管理器
    根据用户初期行为快速修正兴趣画像
    
    核心功能：
    1. 跟踪用户从冷启动到稳定期的行为
    2. 根据正/负反馈快速调整兴趣权重
    3. 动态调整探索率（初期高探索，后期降低）
    4. 学习率随时间衰减（初期学习快，后期稳定）
    5. 多场景行为融合
    """
    
    def __init__(self):
        self.user_states: Dict[str, ColdStartIterationState] = {}
        
        self.max_behavior_history: int = getattr(
            settings, 'COLD_START_MAX_HISTORY', 50
        )
        
        self.cold_start_threshold_interactions: int = getattr(
            settings, 'COLD_START_THRESHOLD_INTERACTIONS', 20
        )
        
        self.cold_start_threshold_days: int = getattr(
            settings, 'COLD_START_THRESHOLD_DAYS', 7
        )
        
        self.initial_learning_rate: float = getattr(
            settings, 'COLD_START_INITIAL_LEARNING_RATE', 0.15
        )
        self.min_learning_rate: float = getattr(
            settings, 'COLD_START_MIN_LEARNING_RATE', 0.02
        )
        
        self.initial_exploration_rate: float = getattr(
            settings, 'COLD_START_EXPLORATION_RATIO', 0.3
        )
        self.min_exploration_rate: float = getattr(
            settings, 'COLD_START_MIN_EXPLORATION_RATIO', 0.1
        )
        
        self.positive_boost_factor: float = getattr(
            settings, 'COLD_START_POSITIVE_BOOST', 1.5
        )
        self.negative_penalty_factor: float = getattr(
            settings, 'COLD_START_NEGATIVE_PENALTY', 0.7
        )
        
        logger.info(
            f"ColdStartIterationManager initialized. "
            f"Threshold: {self.cold_start_threshold_interactions} interactions "
            f"or {self.cold_start_threshold_days} days"
        )
    
    def _get_or_create_state(self, user_id: str) -> ColdStartIterationState:
        """
        获取或创建用户迭代状态
        
        Args:
            user_id: 用户ID
            
        Returns:
            ColdStartIterationState
        """
        if user_id not in self.user_states:
            self.user_states[user_id] = ColdStartIterationState(
                user_id=user_id,
                initial_profile_generated_at=datetime.now(),
                exploration_rate=self.initial_exploration_rate,
                learning_rate=self.initial_learning_rate
            )
        
        return self.user_states[user_id]
    
    def initialize_cold_start(
        self,
        user_id: str,
        initial_interests: List[Dict[str, Any]]
    ) -> ColdStartIterationState:
        """
        初始化冷启动状态
        
        Args:
            user_id: 用户ID
            initial_interests: 初始兴趣列表（来自冷启动生成）
            
        Returns:
            ColdStartIterationState
        """
        state = self._get_or_create_state(user_id)
        
        state.is_in_cold_start = True
        state.cold_start_phase = "initial"
        state.initial_profile_generated_at = datetime.now()
        state.initial_interests = list(initial_interests)
        state.current_interests = list(initial_interests)
        state.total_interactions = 0
        state.positive_interactions = 0
        state.negative_interactions = 0
        state.exploration_rate = self.initial_exploration_rate
        state.learning_rate = self.initial_learning_rate
        state.iteration_count = 0
        state.behavior_history = []
        state.confidence_evolution = [self._calculate_profile_confidence(initial_interests)]
        
        logger.info(
            f"Initialized cold start for user {user_id}. "
            f"Initial interests: {len(initial_interests)} categories"
        )
        
        return state
    
    def record_interaction(
        self,
        user_id: str,
        event_type: str,
        category: str,
        sub_category: str = "general",
        item_id: str = "",
        is_positive: bool = True,
        engagement_score: float = 1.0,
        scenario: str = "default",
        metadata: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        记录用户交互事件
        
        Args:
            user_id: 用户ID
            event_type: 事件类型（click, view, purchase, like, share, skip, dislike等）
            category: 内容类别
            sub_category: 子类别
            item_id: 项目ID
            is_positive: 是否为正反馈
            engagement_score: 参与度分数（0-1）
            scenario: 场景
            metadata: 额外元数据
            
        Returns:
            更新状态的摘要
        """
        state = self._get_or_create_state(user_id)
        
        event = InteractionEvent(
            user_id=user_id,
            event_type=event_type,
            category=category,
            sub_category=sub_category,
            item_id=item_id,
            is_positive=is_positive,
            engagement_score=engagement_score,
            scenario=scenario,
            metadata=metadata or {}
        )
        
        state.total_interactions += 1
        if is_positive:
            state.positive_interactions += 1
        else:
            state.negative_interactions += 1
        
        history_item = {
            "event_type": event_type,
            "category": category,
            "sub_category": sub_category,
            "is_positive": is_positive,
            "engagement_score": engagement_score,
            "scenario": scenario,
            "timestamp": event.timestamp.isoformat()
        }
        state.behavior_history.append(history_item)
        
        if len(state.behavior_history) > self.max_behavior_history:
            state.behavior_history = state.behavior_history[-self.max_behavior_history:]
        
        update_result = self._update_interests_based_on_behavior(state, event)
        
        state.iteration_count += 1
        state.last_iteration_at = datetime.now()
        
        self._check_cold_start_exit(state)
        
        state.confidence_evolution.append(
            self._calculate_profile_confidence(state.current_interests)
        )
        
        logger.debug(
            f"Recorded interaction for user {user_id}: "
            f"{event_type} on {category}, "
            f"positive={is_positive}, "
            f"total_interactions={state.total_interactions}"
        )
        
        return {
            "user_id": user_id,
            "is_in_cold_start": state.is_in_cold_start,
            "cold_start_phase": state.cold_start_phase,
            "total_interactions": state.total_interactions,
            "exploration_rate": state.exploration_rate,
            "learning_rate": state.learning_rate,
            "interests_updated": update_result.get("interests_modified", 0),
            "new_interests_added": update_result.get("new_interests", 0)
        }
    
    def _update_interests_based_on_behavior(
        self,
        state: ColdStartIterationState,
        event: InteractionEvent
    ) -> Dict[str, Any]:
        """
        基于行为更新兴趣
        
        Args:
            state: 用户状态
            event: 交互事件
            
        Returns:
            更新结果统计
        """
        interests_modified = 0
        new_interests_added = 0
        
        category = event.category
        sub_category = event.sub_category
        
        interest_found = False
        
        for interest in state.current_interests:
            if (interest.get("category") == category and
                interest.get("sub_category") == sub_category):
                interest_found = True
                
                current_score = interest.get("score", 0.5)
                confidence = interest.get("confidence", 0.5)
                
                if event.is_positive:
                    boost = state.learning_rate * event.engagement_score * self.positive_boost_factor
                    new_score = min(1.0, current_score + boost)
                    
                    new_confidence = min(1.0, confidence + state.learning_rate * 0.5)
                    
                    interest["score"] = new_score
                    interest["confidence"] = new_confidence
                    interest["click_count"] = interest.get("click_count", 0) + 1
                    interest["last_updated_at"] = datetime.now().isoformat()
                    
                else:
                    penalty = state.learning_rate * event.engagement_score * self.negative_penalty_factor
                    new_score = max(0.0, current_score - penalty)
                    
                    new_confidence = min(1.0, confidence + state.learning_rate * 0.3)
                    
                    interest["score"] = new_score
                    interest["confidence"] = new_confidence
                    interest["last_updated_at"] = datetime.now().isoformat()
                
                interests_modified += 1
                break
        
        if not interest_found and event.is_positive:
            new_interest = {
                "category": category,
                "sub_category": sub_category,
                "score": 0.3 + (state.learning_rate * event.engagement_score),
                "confidence": 0.3,
                "is_core": False,
                "is_from_behavior": True,
                "first_seen_at": datetime.now().isoformat(),
                "last_updated_at": datetime.now().isoformat(),
                "click_count": 1,
                "view_count": 0
            }
            state.current_interests.append(new_interest)
            new_interests_added += 1
        
        state.current_interests.sort(key=lambda x: x.get("score", 0), reverse=True)
        
        self._adjust_learning_and_exploration_rates(state)
        
        return {
            "interests_modified": interests_modified,
            "new_interests": new_interests_added
        }
    
    def _adjust_learning_and_exploration_rates(self, state: ColdStartIterationState) -> None:
        """
        动态调整学习率和探索率
        
        Args:
            state: 用户状态
        """
        interaction_ratio = min(1.0, state.total_interactions / self.cold_start_threshold_interactions)
        
        decay_factor = 1.0 - (interaction_ratio * 0.8)
        
        state.learning_rate = max(
            self.min_learning_rate,
            self.initial_learning_rate * decay_factor
        )
        
        state.exploration_rate = max(
            self.min_exploration_rate,
            self.initial_exploration_rate * decay_factor
        )
        
        if state.total_interactions < 5:
            state.cold_start_phase = "initial"
        elif state.total_interactions < 15:
            state.cold_start_phase = "learning"
        elif state.is_in_cold_start:
            state.cold_start_phase = "stabilizing"
        else:
            state.cold_start_phase = "stable"
    
    def _check_cold_start_exit(self, state: ColdStartIterationState) -> None:
        """
        检查是否应该退出冷启动状态
        
        Args:
            state: 用户状态
        """
        if not state.is_in_cold_start:
            return
        
        should_exit = False
        exit_reason = ""
        
        if state.total_interactions >= self.cold_start_threshold_interactions:
            should_exit = True
            exit_reason = f"Reached {state.total_interactions} interactions"
        
        if state.initial_profile_generated_at:
            days_since_start = (
                datetime.now() - state.initial_profile_generated_at
            ).total_seconds() / (24 * 3600)
            
            if days_since_start >= self.cold_start_threshold_days:
                should_exit = True
                exit_reason = f"Reached {days_since_start:.1f} days since start"
        
        if should_exit:
            state.is_in_cold_start = False
            state.cold_start_phase = "stable"
            
            logger.info(
                f"User {state.user_id} exited cold start: {exit_reason}. "
                f"Total interactions: {state.total_interactions}"
            )
    
    def _calculate_profile_confidence(self, interests: List[Dict[str, Any]]) -> float:
        """
        计算画像置信度
        
        Args:
            interests: 兴趣列表
            
        Returns:
            置信度分数（0-1）
        """
        if not interests:
            return 0.0
        
        total_confidence = sum(i.get("confidence", 0.5) for i in interests)
        avg_confidence = total_confidence / len(interests)
        
        interaction_factor = min(1.0, len([i for i in interests if i.get("click_count", 0) > 0]) / max(1, len(interests)))
        
        return min(1.0, avg_confidence * 0.7 + interaction_factor * 0.3)
    
    def get_current_profile(self, user_id: str) -> Dict[str, Any]:
        """
        获取当前用户画像
        
        Args:
            user_id: 用户ID
            
        Returns:
            用户画像数据
        """
        state = self._get_or_create_state(user_id)
        
        current_confidence = self._calculate_profile_confidence(state.current_interests)
        
        return {
            "user_id": state.user_id,
            "is_in_cold_start": state.is_in_cold_start,
            "cold_start_phase": state.cold_start_phase,
            "total_interactions": state.total_interactions,
            "positive_interactions": state.positive_interactions,
            "negative_interactions": state.negative_interactions,
            "exploration_rate": state.exploration_rate,
            "learning_rate": state.learning_rate,
            "iteration_count": state.iteration_count,
            "current_confidence": current_confidence,
            "confidence_evolution": state.confidence_evolution[-10:] if state.confidence_evolution else [],
            "interests": state.current_interests,
            "initial_interests": state.initial_interests,
            "recent_behavior": state.behavior_history[-10:] if state.behavior_history else []
        }
    
    def get_exploration_suggestions(
        self,
        user_id: str,
        num_suggestions: int = 5
    ) -> List[Dict[str, Any]]:
        """
        获取探索建议
        
        Args:
            user_id: 用户ID
            num_suggestions: 建议数量
            
        Returns:
            探索建议列表
        """
        state = self._get_or_create_state(user_id)
        
        existing_categories = set()
        for interest in state.current_interests:
            existing_categories.add(interest.get("category"))
            existing_categories.add(interest.get("sub_category"))
        
        all_categories = [
            "tech", "finance", "health", "education", "entertainment",
            "lifestyle", "travel", "food", "sport", "fashion",
            "game", "music", "movie", "book", "service"
        ]
        
        exploration_candidates = [c for c in all_categories if c not in existing_categories]
        
        suggestions = []
        for category in exploration_candidates[:num_suggestions]:
            suggestions.append({
                "category": category,
                "sub_category": "general",
                "exploration_priority": "medium" if state.exploration_rate > 0.2 else "low",
                "reason": "Exploration suggestion based on cold start phase",
                "exploration_rate": state.exploration_rate
            })
        
        return suggestions
    
    def get_iteration_summary(self, user_id: str) -> Dict[str, Any]:
        """
        获取迭代摘要
        
        Args:
            user_id: 用户ID
            
        Returns:
            迭代摘要
        """
        state = self._get_or_create_state(user_id)
        
        positive_ratio = (
            state.positive_interactions / max(1, state.total_interactions)
            if state.total_interactions > 0 else 0.5
        )
        
        current_confidence = self._calculate_profile_confidence(state.current_interests)
        
        return {
            "user_id": state.user_id,
            "status": {
                "is_in_cold_start": state.is_in_cold_start,
                "cold_start_phase": state.cold_start_phase,
                "iteration_count": state.iteration_count
            },
            "interactions": {
                "total": state.total_interactions,
                "positive": state.positive_interactions,
                "negative": state.negative_interactions,
                "positive_ratio": positive_ratio
            },
            "rates": {
                "exploration_rate": state.exploration_rate,
                "learning_rate": state.learning_rate
            },
            "confidence": {
                "current": current_confidence,
                "evolution": state.confidence_evolution[-5:] if state.confidence_evolution else []
            },
            "interests": {
                "initial_count": len(state.initial_interests),
                "current_count": len(state.current_interests),
                "top_interests": [
                    {
                        "category": i.get("category"),
                        "score": i.get("score"),
                        "confidence": i.get("confidence"),
                        "click_count": i.get("click_count", 0)
                    }
                    for i in state.current_interests[:5]
                ]
            },
            "timestamps": {
                "initial_profile_at": state.initial_profile_generated_at.isoformat() if state.initial_profile_generated_at else None,
                "last_iteration_at": state.last_iteration_at.isoformat() if state.last_iteration_at else None
            }
        }


multi_feature_template_repo = MultiFeatureCrossTemplateRepository()
cold_start_iteration_manager = ColdStartIterationManager()
