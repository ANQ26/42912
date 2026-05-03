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
