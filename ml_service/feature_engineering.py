"""
用户行为特征工程模块
处理用户行为日志，提取特征用于用户画像和推荐
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional
import numpy as np

from ml_service.logger import logger


@dataclass
class BehaviorFeature:
    user_id: str
    feature_type: str
    feature_name: str
    value: Any
    timestamp: datetime
    weight: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseFeatureExtractor(ABC):
    @abstractmethod
    def extract(self, behavior_logs: List[Dict]) -> List[BehaviorFeature]:
        pass
    
    @abstractmethod
    def aggregate(self, features: List[BehaviorFeature]) -> Dict[str, Any]:
        pass


class TimeBasedFeatureExtractor(BaseFeatureExtractor):
    def extract(self, behavior_logs: List[Dict]) -> List[BehaviorFeature]:
        if not behavior_logs:
            return []
        
        features = []
        user_id = behavior_logs[0].get("user_id")
        
        timestamps = [log.get("created_at", datetime.now()) for log in behavior_logs]
        if isinstance(timestamps[0], str):
            timestamps = [datetime.fromisoformat(ts) for ts in timestamps]
        
        hours = [ts.hour for ts in timestamps]
        active_hours = np.bincount(hours, minlength=24)
        peak_hour = int(np.argmax(active_hours))
        
        features.append(BehaviorFeature(
            user_id=user_id,
            feature_type="temporal",
            feature_name="peak_active_hour",
            value=peak_hour,
            timestamp=datetime.now(),
            weight=0.8
        ))
        
        weekdays = [ts.weekday() for ts in timestamps]
        weekday_counts = np.bincount(weekdays, minlength=7)
        is_weekend_preferred = np.sum(weekday_counts[5:]) > np.sum(weekday_counts[:5])
        
        features.append(BehaviorFeature(
            user_id=user_id,
            feature_type="temporal",
            feature_name="weekend_preferred",
            value=is_weekend_preferred,
            timestamp=datetime.now(),
            weight=0.6
        ))
        
        if len(timestamps) > 1:
            intervals = []
            for i in range(1, len(timestamps)):
                delta = timestamps[i] - timestamps[i-1]
                intervals.append(delta.total_seconds() / 60)
            
            if intervals:
                avg_interval = np.mean(intervals)
                features.append(BehaviorFeature(
                    user_id=user_id,
                    feature_type="temporal",
                    feature_name="avg_session_interval_minutes",
                    value=float(avg_interval),
                    timestamp=datetime.now(),
                    weight=0.7
                ))
        
        return features
    
    def aggregate(self, features: List[BehaviorFeature]) -> Dict[str, Any]:
        result = {}
        for feature in features:
            result[feature.feature_name] = feature.value
        return result


class CategoryBasedFeatureExtractor(BaseFeatureExtractor):
    def extract(self, behavior_logs: List[Dict]) -> List[BehaviorFeature]:
        if not behavior_logs:
            return []
        
        features = []
        user_id = behavior_logs[0].get("user_id")
        
        category_counts = {}
        for log in behavior_logs:
            category = log.get("category", "unknown")
            category_counts[category] = category_counts.get(category, 0) + 1
        
        total = sum(category_counts.values())
        if total > 0:
            for category, count in category_counts.items():
                score = count / total
                features.append(BehaviorFeature(
                    user_id=user_id,
                    feature_type="category",
                    feature_name=f"category_{category}",
                    value=score,
                    timestamp=datetime.now(),
                    weight=score
                ))
        
        if category_counts:
            top_category = max(category_counts.keys(), key=lambda k: category_counts[k])
            features.append(BehaviorFeature(
                user_id=user_id,
                feature_type="category",
                feature_name="top_category",
                value=top_category,
                timestamp=datetime.now(),
                weight=1.0
            ))
        
        return features
    
    def aggregate(self, features: List[BehaviorFeature]) -> Dict[str, Any]:
        result = {}
        categories = {}
        top_category = None
        
        for feature in features:
            if feature.feature_name.startswith("category_"):
                cat_name = feature.feature_name[9:]
                categories[cat_name] = feature.value
            elif feature.feature_name == "top_category":
                top_category = feature.value
        
        result["category_distribution"] = categories
        if top_category:
            result["top_category"] = top_category
        
        return result


class ActionBasedFeatureExtractor(BaseFeatureExtractor):
    def extract(self, behavior_logs: List[Dict]) -> List[BehaviorFeature]:
        if not behavior_logs:
            return []
        
        features = []
        user_id = behavior_logs[0].get("user_id")
        
        action_counts = {}
        total_time_spent = 0
        total_scroll_depth = 0
        count_with_depth = 0
        
        for log in behavior_logs:
            action = log.get("action", "unknown")
            action_counts[action] = action_counts.get(action, 0) + 1
            
            time_spent = log.get("time_spent", 0)
            if time_spent:
                total_time_spent += time_spent
            
            scroll_depth = log.get("scroll_depth", 0)
            if scroll_depth > 0:
                total_scroll_depth += scroll_depth
                count_with_depth += 1
        
        total_actions = sum(action_counts.values())
        
        if total_actions > 0:
            for action, count in action_counts.items():
                score = count / total_actions
                features.append(BehaviorFeature(
                    user_id=user_id,
                    feature_type="action",
                    feature_name=f"action_{action}",
                    value=score,
                    timestamp=datetime.now(),
                    weight=score
                ))
        
        avg_time_spent = total_time_spent / total_actions if total_actions > 0 else 0
        features.append(BehaviorFeature(
            user_id=user_id,
            feature_type="action",
            feature_name="avg_time_spent",
            value=float(avg_time_spent),
            timestamp=datetime.now(),
            weight=0.8
        ))
        
        if count_with_depth > 0:
            avg_scroll_depth = total_scroll_depth / count_with_depth
            features.append(BehaviorFeature(
                user_id=user_id,
                feature_type="action",
                feature_name="avg_scroll_depth",
                value=float(avg_scroll_depth),
                timestamp=datetime.now(),
                weight=0.7
            ))
        
        engagement_score = self._calculate_engagement_score(action_counts, total_time_spent)
        features.append(BehaviorFeature(
            user_id=user_id,
            feature_type="action",
            feature_name="engagement_score",
            value=float(engagement_score),
            timestamp=datetime.now(),
            weight=1.0
        ))
        
        return features
    
    def _calculate_engagement_score(self, action_counts: Dict[str, int], total_time: int) -> float:
        click_weight = 1.0
        view_weight = 0.3
        share_weight = 2.0
        purchase_weight = 3.0
        
        score = 0.0
        for action, count in action_counts.items():
            if "click" in action.lower():
                score += count * click_weight
            elif "view" in action.lower():
                score += count * view_weight
            elif "share" in action.lower():
                score += count * share_weight
            elif "purchase" in action.lower() or "buy" in action.lower():
                score += count * purchase_weight
            else:
                score += count * 0.5
        
        time_factor = min(total_time / 3600, 1.0)
        score = score * (1 + time_factor * 0.5)
        
        return min(score, 10.0)
    
    def aggregate(self, features: List[BehaviorFeature]) -> Dict[str, Any]:
        result = {}
        actions = {}
        
        for feature in features:
            if feature.feature_name.startswith("action_"):
                action_name = feature.feature_name[7:]
                actions[action_name] = feature.value
            else:
                result[feature.feature_name] = feature.value
        
        result["action_distribution"] = actions
        return result


class FeatureEngineeringPipeline:
    def __init__(self):
        self.extractors = [
            TimeBasedFeatureExtractor(),
            CategoryBasedFeatureExtractor(),
            ActionBasedFeatureExtractor()
        ]
        logger.info("Feature engineering pipeline initialized")
    
    def process(self, behavior_logs: List[Dict], user_id: Optional[str] = None) -> Dict[str, Any]:
        if not behavior_logs:
            logger.warning("No behavior logs provided for feature extraction")
            return {}
        
        if user_id is None and behavior_logs:
            user_id = behavior_logs[0].get("user_id")
        
        logger.info(f"Processing feature extraction for user {user_id}")
        
        all_features = []
        aggregated = {}
        
        for extractor in self.extractors:
            features = extractor.extract(behavior_logs)
            all_features.extend(features)
            
            agg = extractor.aggregate(features)
            aggregated.update(agg)
        
        aggregated["user_id"] = user_id
        aggregated["feature_count"] = len(all_features)
        aggregated["processed_at"] = datetime.now().isoformat()
        
        logger.info(f"Extracted {len(all_features)} features for user {user_id}")
        
        return aggregated
    
    def extract_user_vector(self, features: Dict[str, Any], dim: int = 128) -> np.ndarray:
        vector = np.zeros(dim, dtype=np.float32)
        
        category_dist = features.get("category_distribution", {})
        if category_dist:
            for i, (cat, score) in enumerate(sorted(category_dist.items(), key=lambda x: -x[1])):
                if i < 32:
                    vector[i] = score
        
        action_dist = features.get("action_distribution", {})
        if action_dist:
            for i, (action, score) in enumerate(sorted(action_dist.items(), key=lambda x: -x[1])):
                if i < 16:
                    vector[32 + i] = score
        
        engagement = features.get("engagement_score", 0)
        vector[48] = engagement / 10.0
        
        avg_time = features.get("avg_time_spent", 0)
        vector[49] = min(avg_time / 600, 1.0)
        
        avg_scroll = features.get("avg_scroll_depth", 0)
        vector[50] = avg_scroll
        
        peak_hour = features.get("peak_active_hour", 12)
        vector[51] = peak_hour / 24.0
        
        weekend = features.get("weekend_preferred", False)
        vector[52] = 1.0 if weekend else 0.0
        
        return vector


feature_pipeline = FeatureEngineeringPipeline()
