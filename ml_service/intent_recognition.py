"""
用户意图识别模块
基于用户行为日志和知识图谱进行深层意图建模
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from ml_service.config import settings
from ml_service.logger import logger


class IntentType(Enum):
    EXPLICIT_SEARCH = "explicit_search"
    IMPLICIT_EXPLORATION = "implicit_exploration"
    COMPARISON = "comparison"
    PURCHASE_INTENT = "purchase_intent"
    LEARNING_INTENT = "learning_intent"
    ENTERTAINMENT_INTENT = "entertainment_intent"
    INFORMATION_SEEKING = "information_seeking"
    SOCIAL_INTERACTION = "social_interaction"
    UNKNOWN = "unknown"


class IntentConfidence(Enum):
    VERY_LOW = 0.1
    LOW = 0.3
    MEDIUM = 0.5
    HIGH = 0.7
    VERY_HIGH = 0.9


@dataclass
class UserIntent:
    user_id: str
    session_id: Optional[str]
    intent_type: IntentType
    confidence: float
    detected_at: datetime
    context: Dict[str, Any] = field(default_factory=dict)
    supporting_entities: List[str] = field(default_factory=list)
    decay_rate: float = 0.05
    is_strong: bool = False
    
    def get_weighted_score(self, current_time: Optional[datetime] = None) -> float:
        if current_time is None:
            current_time = datetime.now()
        
        time_delta = (current_time - self.detected_at).total_seconds() / 3600
        decay_factor = np.exp(-self.decay_rate * time_delta)
        
        return self.confidence * decay_factor


class BaseIntentDetector(ABC):
    @abstractmethod
    def detect(self, behavior_logs: List[Dict], context: Dict[str, Any]) -> List[UserIntent]:
        pass
    
    @abstractmethod
    def validate(self, intent: UserIntent, additional_data: Dict[str, Any]) -> Tuple[bool, float]:
        pass


class KeywordBasedIntentDetector(BaseIntentDetector):
    def __init__(self):
        self.keyword_patterns = {
            IntentType.EXPLICIT_SEARCH: [
                "search", "find", "look for", "query", "search for",
                "搜索", "查找", "找", "查询"
            ],
            IntentType.PURCHASE_INTENT: [
                "buy", "purchase", "order", "checkout", "add to cart", "cart",
                "购买", "下单", "加入购物车", "结算", "想买", "要买"
            ],
            IntentType.LEARNING_INTENT: [
                "learn", "study", "course", "tutorial", "how to", "guide",
                "学习", "教程", "课程", "怎么", "如何", "入门", "精通"
            ],
            IntentType.ENTERTAINMENT_INTENT: [
                "watch", "movie", "play", "game", "entertainment", "fun",
                "看", "电影", "玩", "游戏", "娱乐", "休闲"
            ],
            IntentType.INFORMATION_SEEKING: [
                "what is", "who is", "where is", "when is", "why", "how",
                "是什么", "谁是", "在哪里", "什么时候", "为什么"
            ],
            IntentType.COMPARISON: [
                "compare", "vs", "versus", "better", "difference",
                "比较", "对比", "哪个好", "区别", "vs"
            ]
        }
        
        logger.info("Keyword-based intent detector initialized")
    
    def detect(self, behavior_logs: List[Dict], context: Dict[str, Any]) -> List[UserIntent]:
        if not behavior_logs:
            return []
        
        intents = []
        user_id = behavior_logs[0].get("user_id")
        session_id = behavior_logs[0].get("session_id")
        
        all_text = ""
        for log in behavior_logs:
            item_title = log.get("item_title", "")
            page_url = log.get("page_url", "")
            metadata = log.get("metadata", {})
            if isinstance(metadata, dict):
                query = metadata.get("query", "")
            else:
                query = ""
            
            all_text += f" {item_title} {page_url} {query} "
        
        all_text = all_text.lower()
        
        for intent_type, keywords in self.keyword_patterns.items():
            matches = 0
            matched_keywords = []
            
            for keyword in keywords:
                if keyword.lower() in all_text:
                    matches += 1
                    matched_keywords.append(keyword)
            
            if matches > 0:
                confidence = min(0.3 + matches * 0.15, 0.9)
                
                intent = UserIntent(
                    user_id=user_id,
                    session_id=session_id,
                    intent_type=intent_type,
                    confidence=confidence,
                    detected_at=datetime.now(),
                    context={
                        "matched_keywords": matched_keywords,
                        "match_count": matches,
                        "detector": "keyword"
                    },
                    decay_rate=0.05
                )
                
                intents.append(intent)
                logger.info(f"Detected {intent_type.value} intent with confidence {confidence:.2f}")
        
        return intents
    
    def validate(self, intent: UserIntent, additional_data: Dict[str, Any]) -> Tuple[bool, float]:
        new_text = additional_data.get("text", "").lower()
        keywords = self.keyword_patterns.get(intent.intent_type, [])
        
        additional_matches = 0
        for keyword in keywords:
            if keyword.lower() in new_text:
                additional_matches += 1
        
        if additional_matches > 0:
            new_confidence = min(intent.confidence + additional_matches * 0.1, 0.95)
            return True, new_confidence
        
        return False, intent.confidence


class BehaviorSequenceIntentDetector(BaseIntentDetector):
    def __init__(self):
        self.sequence_patterns = {
            IntentType.PURCHASE_INTENT: [
                ["view", "view", "view", "click"],
                ["search", "view", "view", "add_to_cart"],
                ["view", "compare", "click", "add_to_cart"]
            ],
            IntentType.LEARNING_INTENT: [
                ["search", "view", "view", "view"],
                ["view", "view", "view", "view"],
                ["search", "click", "view", "view"]
            ],
            IntentType.EXPLICIT_SEARCH: [
                ["search", "click", "view"],
                ["search", "search", "click"]
            ],
            IntentType.COMPARISON: [
                ["view", "view", "view"],
                ["search", "view", "view", "view"]
            ]
        }
        
        logger.info("Behavior sequence intent detector initialized")
    
    def detect(self, behavior_logs: List[Dict], context: Dict[str, Any]) -> List[UserIntent]:
        if not behavior_logs or len(behavior_logs) < 3:
            return []
        
        intents = []
        user_id = behavior_logs[0].get("user_id")
        session_id = behavior_logs[0].get("session_id")
        
        action_sequence = [log.get("action", "unknown").lower() for log in behavior_logs]
        
        for intent_type, patterns in self.sequence_patterns.items():
            best_match_score = 0.0
            matched_pattern = None
            
            for pattern in patterns:
                score = self._calculate_sequence_similarity(action_sequence, pattern)
                if score > best_match_score:
                    best_match_score = score
                    matched_pattern = pattern
            
            if best_match_score >= 0.6:
                confidence = best_match_score
                
                intent = UserIntent(
                    user_id=user_id,
                    session_id=session_id,
                    intent_type=intent_type,
                    confidence=confidence,
                    detected_at=datetime.now(),
                    context={
                        "matched_pattern": matched_pattern,
                        "similarity_score": best_match_score,
                        "detector": "sequence"
                    },
                    decay_rate=0.08
                )
                
                intents.append(intent)
                logger.info(f"Detected {intent_type.value} from sequence with confidence {confidence:.2f}")
        
        return intents
    
    def _calculate_sequence_similarity(self, sequence: List[str], pattern: List[str]) -> float:
        if len(sequence) < len(pattern):
            return 0.0
        
        best_score = 0.0
        
        for i in range(len(sequence) - len(pattern) + 1):
            sub_sequence = sequence[i:i+len(pattern)]
            
            matches = sum(1 for a, b in zip(sub_sequence, pattern) if a == b or b in a or a in b)
            score = matches / len(pattern)
            
            if score > best_score:
                best_score = score
        
        return best_score
    
    def validate(self, intent: UserIntent, additional_data: Dict[str, Any]) -> Tuple[bool, float]:
        new_actions = additional_data.get("actions", [])
        if not new_actions:
            return False, intent.confidence
        
        patterns = self.sequence_patterns.get(intent.intent_type, [])
        best_score = 0.0
        
        for pattern in patterns:
            score = self._calculate_sequence_similarity(new_actions, pattern)
            if score > best_score:
                best_score = score
        
        if best_score >= 0.5:
            new_confidence = min(intent.confidence + best_score * 0.2, 0.95)
            return True, new_confidence
        
        return False, intent.confidence


class KGEnhancedIntentDetector(BaseIntentDetector):
    def __init__(self, kg_service=None):
        self.kg_service = kg_service
        self.entity_intent_map = {
            "product": IntentType.PURCHASE_INTENT,
            "course": IntentType.LEARNING_INTENT,
            "movie": IntentType.ENTERTAINMENT_INTENT,
            "book": IntentType.LEARNING_INTENT,
            "article": IntentType.INFORMATION_SEEKING,
            "game": IntentType.ENTERTAINMENT_INTENT,
            "service": IntentType.PURCHASE_INTENT
        }
        
        logger.info("KG-enhanced intent detector initialized")
    
    def detect(self, behavior_logs: List[Dict], context: Dict[str, Any]) -> List[UserIntent]:
        if not behavior_logs:
            return []
        
        intents = []
        user_id = behavior_logs[0].get("user_id")
        session_id = behavior_logs[0].get("session_id")
        
        entity_counts = {}
        entity_types = {}
        
        for log in behavior_logs:
            kg_entities = log.get("kg_entities", [])
            if isinstance(kg_entities, str):
                import json
                try:
                    kg_entities = json.loads(kg_entities)
                except:
                    kg_entities = []
            
            for entity in kg_entities:
                entity_id = entity.get("id") if isinstance(entity, dict) else entity
                if entity_id:
                    entity_counts[entity_id] = entity_counts.get(entity_id, 0) + 1
                    
                    if isinstance(entity, dict):
                        entity_type = entity.get("type", "unknown")
                        entity_types[entity_id] = entity_type
        
        intent_scores = {}
        supporting_entities = {}
        
        for entity_id, count in entity_counts.items():
            entity_type = entity_types.get(entity_id, "unknown")
            intent_type = self.entity_intent_map.get(entity_type)
            
            if intent_type:
                score = count * 0.2
                
                if intent_type not in intent_scores:
                    intent_scores[intent_type] = 0.0
                    supporting_entities[intent_type] = []
                
                intent_scores[intent_type] += score
                supporting_entities[intent_type].append(entity_id)
        
        for intent_type, score in intent_scores.items():
            confidence = min(0.4 + score, 0.9)
            
            intent = UserIntent(
                user_id=user_id,
                session_id=session_id,
                intent_type=intent_type,
                confidence=confidence,
                detected_at=datetime.now(),
                context={
                    "entity_count": len(supporting_entities[intent_type]),
                    "total_score": score,
                    "detector": "kg_enhanced"
                },
                supporting_entities=supporting_entities[intent_type],
                decay_rate=0.03
            )
            
            intents.append(intent)
            logger.info(f"Detected {intent_type.value} from KG with confidence {confidence:.2f}")
        
        return intents
    
    def validate(self, intent: UserIntent, additional_data: Dict[str, Any]) -> Tuple[bool, float]:
        new_entities = additional_data.get("entities", [])
        if not new_entities:
            return False, intent.confidence
        
        relevant_count = 0
        for entity in new_entities:
            entity_type = entity.get("type") if isinstance(entity, dict) else "unknown"
            mapped_intent = self.entity_intent_map.get(entity_type)
            
            if mapped_intent == intent.intent_type:
                relevant_count += 1
        
        if relevant_count > 0:
            new_confidence = min(intent.confidence + relevant_count * 0.1, 0.95)
            return True, new_confidence
        
        return False, intent.confidence


class IntentRecognitionService:
    def __init__(self):
        self.detectors = [
            KeywordBasedIntentDetector(),
            BehaviorSequenceIntentDetector(),
            KGEnhancedIntentDetector()
        ]
        self.intent_history: Dict[str, List[UserIntent]] = {}
        
        logger.info("Intent recognition service initialized")
    
    def recognize(self, user_id: str, behavior_logs: List[Dict], context: Dict[str, Any] = None) -> List[UserIntent]:
        if context is None:
            context = {}
        
        logger.info(f"Recognizing intent for user {user_id}")
        
        all_intents = []
        for detector in self.detectors:
            intents = detector.detect(behavior_logs, context)
            all_intents.extend(intents)
        
        merged_intents = self._merge_intents(all_intents)
        
        if user_id not in self.intent_history:
            self.intent_history[user_id] = []
        
        for intent in merged_intents:
            self.intent_history[user_id].append(intent)
        
        if len(self.intent_history[user_id]) > 100:
            self.intent_history[user_id] = self.intent_history[user_id][-50:]
        
        logger.info(f"Recognized {len(merged_intents)} intents for user {user_id}")
        
        return merged_intents
    
    def _merge_intents(self, intents: List[UserIntent]) -> List[UserIntent]:
        if not intents:
            return []
        
        intent_groups = {}
        for intent in intents:
            key = intent.intent_type
            if key not in intent_groups:
                intent_groups[key] = []
            intent_groups[key].append(intent)
        
        merged = []
        for intent_type, group in intent_groups.items():
            if len(group) == 1:
                merged.append(group[0])
                continue
            
            max_confidence = max(i.confidence for i in group)
            is_strong = any(i.is_strong for i in group)
            
            all_context = {}
            all_entities = []
            for intent in group:
                all_context.update(intent.context)
                all_entities.extend(intent.supporting_entities)
            
            merged_intent = UserIntent(
                user_id=group[0].user_id,
                session_id=group[0].session_id,
                intent_type=intent_type,
                confidence=min(max_confidence + 0.1, 0.95),
                detected_at=max(i.detected_at for i in group),
                context=all_context,
                supporting_entities=list(set(all_entities)),
                decay_rate=min(i.decay_rate for i in group),
                is_strong=is_strong
            )
            
            merged.append(merged_intent)
        
        merged.sort(key=lambda x: x.confidence, reverse=True)
        
        return merged
    
    def get_active_intents(self, user_id: str, current_time: Optional[datetime] = None) -> List[UserIntent]:
        if user_id not in self.intent_history:
            return []
        
        if current_time is None:
            current_time = datetime.now()
        
        active_intents = []
        for intent in self.intent_history[user_id]:
            weighted_score = intent.get_weighted_score(current_time)
            
            if weighted_score >= 0.3:
                active_intents.append(intent)
        
        active_intents.sort(
            key=lambda x: x.get_weighted_score(current_time),
            reverse=True
        )
        
        return active_intents
    
    def get_primary_intent(self, user_id: str) -> Optional[UserIntent]:
        active = self.get_active_intents(user_id)
        return active[0] if active else None


intent_service = IntentRecognitionService()
