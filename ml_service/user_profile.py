"""
用户画像动态建模模块
支持动态画像更新、兴趣衰减、长短期兴趣融合
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Set
import numpy as np

from ml_service.config import settings
from ml_service.logger import logger


class InterestCategory(Enum):
    NEWS = "news"
    COURSE = "course"
    MOVIE = "movie"
    SERVICE = "service"
    BOOK = "book"
    SHOPPING = "shopping"
    TRAVEL = "travel"
    HEALTH = "health"
    TECHNOLOGY = "technology"
    FINANCE = "finance"
    ENTERTAINMENT = "entertainment"
    SPORTS = "sports"
    FOOD = "food"
    FASHION = "fashion"
    EDUCATION = "education"


class InterestStrength(Enum):
    WEAK = 0.2
    MEDIUM = 0.5
    STRONG = 0.8
    VERY_STRONG = 0.95


@dataclass
class UserInterest:
    user_id: str
    category: str
    sub_category: Optional[str]
    entity_id: Optional[str]
    entity_type: Optional[str]
    score: float
    confidence: float
    click_count: int = 0
    view_count: int = 0
    time_spent: int = 0
    share_count: int = 0
    first_occurred_at: datetime = field(default_factory=datetime.now)
    last_occurred_at: datetime = field(default_factory=datetime.now)
    decay_rate: float = 0.05
    is_long_term: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def get_decayed_score(self, current_time: Optional[datetime] = None) -> float:
        if current_time is None:
            current_time = datetime.now()
        
        time_delta_days = (current_time - self.last_occurred_at).total_seconds() / (24 * 3600)
        decay_factor = np.exp(-self.decay_rate * time_delta_days)
        
        return self.score * decay_factor
    
    def is_active(self, current_time: Optional[datetime] = None, threshold: float = 0.3) -> bool:
        return self.get_decayed_score(current_time) >= threshold
    
    def update_with_behavior(self, action: str, weight: float = 1.0):
        action_weights = {
            "click": 0.3,
            "view": 0.1,
            "purchase": 1.0,
            "share": 0.5,
            "comment": 0.4,
            "like": 0.3,
            "favorite": 0.6,
            "search": 0.4
        }
        
        action_weight = action_weights.get(action.lower(), 0.2)
        
        self.score = min(1.0, self.score + action_weight * weight * 0.1)
        self.confidence = min(1.0, self.confidence + 0.05)
        self.last_occurred_at = datetime.now()
        
        if action.lower() == "click":
            self.click_count += 1
        elif action.lower() == "view":
            self.view_count += 1
        elif action.lower() == "share":
            self.share_count += 1
        
        total_interactions = self.click_count + self.view_count + self.share_count
        if total_interactions >= 10 and self.score >= 0.7:
            self.is_long_term = True


@dataclass
class DynamicUserProfile:
    user_id: str
    
    basic_attributes: Dict[str, Any] = field(default_factory=dict)
    interests: List[UserInterest] = field(default_factory=list)
    
    long_term_interest_vector: Optional[np.ndarray] = None
    short_term_interest_vector: Optional[np.ndarray] = None
    
    behavior_statistics: Dict[str, Any] = field(default_factory=dict)
    intent_history: List[Dict[str, Any]] = field(default_factory=list)
    
    last_updated_at: datetime = field(default_factory=datetime.now)
    profile_version: int = 1
    
    def get_combined_interest_vector(self, 
                                      long_term_weight: Optional[float] = None,
                                      short_term_weight: Optional[float] = None) -> np.ndarray:
        if long_term_weight is None:
            long_term_weight = settings.LONG_TERM_WEIGHT
        if short_term_weight is None:
            short_term_weight = settings.SHORT_TERM_WEIGHT
        
        if self.long_term_interest_vector is None:
            self.long_term_interest_vector = self._build_long_term_vector()
        
        if self.short_term_interest_vector is None:
            self.short_term_interest_vector = self._build_short_term_vector()
        
        combined = (long_term_weight * self.long_term_interest_vector + 
                   short_term_weight * self.short_term_interest_vector)
        
        norm = np.linalg.norm(combined)
        if norm > 0:
            combined = combined / norm
        
        return combined
    
    def _build_long_term_vector(self, dim: int = 128) -> np.ndarray:
        vector = np.zeros(dim, dtype=np.float32)
        
        long_term_interests = [i for i in self.interests if i.is_long_term]
        
        for idx, interest in enumerate(long_term_interests[:32]):
            vector[idx * 4] = interest.score
            vector[idx * 4 + 1] = interest.confidence
            vector[idx * 4 + 2] = interest.click_count / 100.0 if interest.click_count > 0 else 0
            vector[idx * 4 + 3] = 1.0 if interest.is_long_term else 0.0
        
        return vector
    
    def _build_short_term_vector(self, dim: int = 128) -> np.ndarray:
        vector = np.zeros(dim, dtype=np.float32)
        
        current_time = datetime.now()
        
        recent_interests = [
            i for i in self.interests 
            if (current_time - i.last_occurred_at).total_seconds() < 7 * 24 * 3600
        ]
        recent_interests.sort(key=lambda x: x.get_decayed_score(current_time), reverse=True)
        
        for idx, interest in enumerate(recent_interests[:32]):
            vector[idx * 4] = interest.get_decayed_score(current_time)
            vector[idx * 4 + 1] = interest.confidence
            vector[idx * 4 + 2] = (current_time - interest.last_occurred_at).total_seconds() / (7 * 24 * 3600)
            vector[idx * 4 + 3] = interest.click_count / 50.0 if interest.click_count > 0 else 0.0
        
        return vector
    
    def get_top_interests(self, n: int = 10, category: Optional[str] = None) -> List[UserInterest]:
        current_time = datetime.now()
        
        filtered = self.interests
        if category:
            filtered = [i for i in filtered if i.category == category]
        
        filtered.sort(key=lambda x: x.get_decayed_score(current_time), reverse=True)
        
        return filtered[:n]
    
    def apply_interest_decay(self):
        current_time = datetime.now()
        for interest in self.interests:
            time_delta = (current_time - interest.last_occurred_at).total_seconds() / (24 * 3600)
            if time_delta > 30:
                interest.decay_rate = min(0.15, interest.decay_rate + 0.01)
        
        self.interests = [i for i in self.interests if i.is_active(current_time, 0.1)]
        self.last_updated_at = current_time
        self.profile_version += 1


class BaseProfileUpdater(ABC):
    @abstractmethod
    def update(self, profile: DynamicUserProfile, behavior_data: Dict[str, Any]) -> DynamicUserProfile:
        pass


class BehaviorBasedProfileUpdater(BaseProfileUpdater):
    def __init__(self):
        self.category_mappings = {
            "news": ["article", "news", "blog"],
            "course": ["course", "tutorial", "education", "learning"],
            "movie": ["movie", "video", "entertainment", "film"],
            "service": ["service", "local", "utility"],
            "shopping": ["product", "shopping", "buy", "purchase"],
            "technology": ["tech", "technology", "programming", "software"],
            "health": ["health", "medical", "fitness", "wellness"],
            "finance": ["finance", "money", "investment", "banking"],
            "travel": ["travel", "tourism", "hotel", "flight"],
            "food": ["food", "restaurant", "cooking", "recipe"],
            "fashion": ["fashion", "clothing", "style", "beauty"],
            "sports": ["sports", "game", "fitness", "exercise"],
            "entertainment": ["entertainment", "music", "game", "celebrity"],
            "education": ["education", "learning", "school", "study"],
        }
        
        logger.info("Behavior-based profile updater initialized")
    
    def update(self, profile: DynamicUserProfile, behavior_data: Dict[str, Any]) -> DynamicUserProfile:
        action = behavior_data.get("action", "view")
        category = behavior_data.get("category")
        item_type = behavior_data.get("item_type")
        item_title = behavior_data.get("item_title", "")
        time_spent = behavior_data.get("time_spent", 0)
        scroll_depth = behavior_data.get("scroll_depth", 0)
        
        if not category:
            category = self._infer_category(item_type, item_title)
        
        if not category:
            return profile
        
        interest = self._find_or_create_interest(profile, category, behavior_data)
        
        weight = self._calculate_behavior_weight(action, time_spent, scroll_depth)
        interest.update_with_behavior(action, weight)
        
        profile.last_updated_at = datetime.now()
        profile.profile_version += 1
        
        logger.info(f"Updated profile for user {profile.user_id}: {category} interest score = {interest.score:.2f}")
        
        return profile
    
    def _infer_category(self, item_type: Optional[str], item_title: str) -> Optional[str]:
        if item_type:
            for category, keywords in self.category_mappings.items():
                if item_type.lower() in keywords:
                    return category
        
        title_lower = item_title.lower()
        for category, keywords in self.category_mappings.items():
            for keyword in keywords:
                if keyword in title_lower:
                    return category
        
        return None
    
    def _find_or_create_interest(self, 
                                  profile: DynamicUserProfile, 
                                  category: str,
                                  behavior_data: Dict[str, Any]) -> UserInterest:
        entity_id = behavior_data.get("item_id")
        entity_type = behavior_data.get("item_type")
        sub_category = behavior_data.get("sub_category")
        
        for interest in profile.interests:
            if (interest.category == category and 
                interest.entity_id == entity_id and 
                entity_id is not None):
                return interest
            
            if interest.category == category and entity_id is None:
                return interest
        
        interest = UserInterest(
            user_id=profile.user_id,
            category=category,
            sub_category=sub_category,
            entity_id=entity_id,
            entity_type=entity_type,
            score=0.3,
            confidence=0.5,
            decay_rate=settings.INTEREST_DECAY_RATE
        )
        
        profile.interests.append(interest)
        
        return interest
    
    def _calculate_behavior_weight(self, action: str, time_spent: int, scroll_depth: float) -> float:
        base_weights = {
            "view": 0.5,
            "click": 1.0,
            "purchase": 2.0,
            "share": 1.5,
            "comment": 1.2,
            "like": 1.0,
            "favorite": 1.3,
            "search": 1.0
        }
        
        base = base_weights.get(action.lower(), 0.5)
        
        time_factor = min(time_spent / 300.0, 1.0) * 0.5 + 0.5
        scroll_factor = min(scroll_depth, 1.0) * 0.3 + 0.7
        
        return base * time_factor * scroll_factor


class UserProfileService:
    def __init__(self):
        self.profiles: Dict[str, DynamicUserProfile] = {}
        self.updaters: List[BaseProfileUpdater] = [
            BehaviorBasedProfileUpdater()
        ]
        
        logger.info("User profile service initialized")
    
    def get_or_create_profile(self, user_id: str) -> DynamicUserProfile:
        if user_id not in self.profiles:
            profile = DynamicUserProfile(user_id=user_id)
            self.profiles[user_id] = profile
            logger.info(f"Created new profile for user {user_id}")
        
        return self.profiles[user_id]
    
    def update_profile_with_behavior(self, user_id: str, behavior_data: Dict[str, Any]) -> DynamicUserProfile:
        profile = self.get_or_create_profile(user_id)
        
        for updater in self.updaters:
            profile = updater.update(profile, behavior_data)
        
        profile.long_term_interest_vector = None
        profile.short_term_interest_vector = None
        
        return profile
    
    def batch_update_from_behavior_logs(self, user_id: str, behavior_logs: List[Dict[str, Any]]) -> DynamicUserProfile:
        profile = self.get_or_create_profile(user_id)
        
        for log in behavior_logs:
            for updater in self.updaters:
                profile = updater.update(profile, log)
        
        profile.long_term_interest_vector = None
        profile.short_term_interest_vector = None
        
        return profile
    
    def get_user_embedding(self, user_id: str) -> np.ndarray:
        profile = self.get_or_create_profile(user_id)
        return profile.get_combined_interest_vector()
    
    def decay_all_interests(self):
        for profile in self.profiles.values():
            profile.apply_interest_decay()
        
        logger.info("Applied interest decay to all profiles")
    
    def get_profile_snapshot(self, user_id: str) -> Dict[str, Any]:
        profile = self.get_or_create_profile(user_id)
        
        current_time = datetime.now()
        top_interests = profile.get_top_interests(20)
        
        return {
            "user_id": user_id,
            "basic_attributes": profile.basic_attributes,
            "top_interests": [
                {
                    "category": i.category,
                    "sub_category": i.sub_category,
                    "score": i.get_decayed_score(current_time),
                    "confidence": i.confidence,
                    "is_long_term": i.is_long_term,
                    "last_occurred_at": i.last_occurred_at.isoformat()
                }
                for i in top_interests
            ],
            "behavior_statistics": profile.behavior_statistics,
            "last_updated_at": profile.last_updated_at.isoformat(),
            "profile_version": profile.profile_version
        }


profile_service = UserProfileService()
