"""
推荐算法模块
实现注意力因子分解推荐算法、小样本元学习、知识图谱增强推荐
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from ml_service.config import settings
from ml_service.logger import logger


class ItemType(Enum):
    NEWS = "news"
    COURSE = "course"
    MOVIE = "movie"
    SERVICE = "service"
    BOOK = "book"
    PRODUCT = "product"


@dataclass
class RecommendationItem:
    id: str
    item_id: str
    item_type: str
    title: str
    image_url: Optional[str] = None
    score: float = 0.0
    rank: int = 0
    reason: Optional[str] = None
    explanation: Optional[str] = None
    kg_context: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class UserItemInteraction:
    user_id: str
    item_id: str
    interaction_type: str
    timestamp: datetime
    score: float = 1.0
    time_spent: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseRecommender(ABC):
    def __init__(self, name: str):
        self.name = name
        self.is_trained = False
        logger.info(f"Initialized recommender: {name}")
    
    @abstractmethod
    def recommend(self, user_id: str, top_k: int = 20, context: Dict[str, Any] = None) -> List[RecommendationItem]:
        pass
    
    @abstractmethod
    def train(self, interactions: List[UserItemInteraction], items: Dict[str, Any] = None):
        pass
    
    @abstractmethod
    def predict_score(self, user_id: str, item_id: str) -> float:
        pass


class AttentionFactorizationMachine(BaseRecommender):
    def __init__(self, 
                 embedding_dim: int = 64,
                 attention_dim: int = 32,
                 learning_rate: float = 0.01,
                 regularization: float = 0.001):
        super().__init__("AttentionFM")
        
        self.embedding_dim = embedding_dim
        self.attention_dim = attention_dim
        self.learning_rate = learning_rate
        self.regularization = regularization
        
        self.user_embeddings: Dict[str, np.ndarray] = {}
        self.item_embeddings: Dict[str, np.ndarray] = {}
        self.feature_embeddings: Dict[str, np.ndarray] = {}
        
        self.attention_weights: Optional[np.ndarray] = None
        self.bias: float = 0.0
        
        self.user_features: Dict[str, List[str]] = {}
        self.item_features: Dict[str, List[str]] = {}
        
        logger.info(f"AttentionFM initialized: emb_dim={embedding_dim}, att_dim={attention_dim}")
    
    def train(self, interactions: List[UserItemInteraction], items: Dict[str, Any] = None):
        if not interactions:
            logger.warning("No interactions provided for training")
            return
        
        logger.info(f"Training AttentionFM with {len(interactions)} interactions")
        
        user_ids = set()
        item_ids = set()
        feature_set = set()
        
        for interaction in interactions:
            user_ids.add(interaction.user_id)
            item_ids.add(interaction.item_id)
            
            if interaction.user_id not in self.user_features:
                self.user_features[interaction.user_id] = []
            if interaction.item_id not in self.item_features:
                self.item_features[interaction.item_id] = []
        
        for user_id in user_ids:
            if user_id not in self.user_embeddings:
                self.user_embeddings[user_id] = self._init_embedding()
        
        for item_id in item_ids:
            if item_id not in self.item_embeddings:
                self.item_embeddings[item_id] = self._init_embedding()
        
        all_features = set()
        for features in self.user_features.values():
            all_features.update(features)
        for features in self.item_features.values():
            all_features.update(features)
        
        for feature in all_features:
            if feature not in self.feature_embeddings:
                self.feature_embeddings[feature] = self._init_embedding()
        
        num_features = len(all_features) if all_features else 10
        self.attention_weights = np.random.randn(self.attention_dim, num_features).astype(np.float32) * 0.01
        
        self._train_sgd(interactions)
        
        self.is_trained = True
        logger.info("AttentionFM training completed")
    
    def _init_embedding(self) -> np.ndarray:
        return np.random.randn(self.embedding_dim).astype(np.float32) * 0.01
    
    def _train_sgd(self, interactions: List[UserItemInteraction], epochs: int = 50):
        for epoch in range(epochs):
            total_loss = 0.0
            
            for interaction in interactions:
                user_id = interaction.user_id
                item_id = interaction.item_id
                target = interaction.score
                
                if user_id not in self.user_embeddings or item_id not in self.item_embeddings:
                    continue
                
                pred = self.predict_score(user_id, item_id)
                error = target - pred
                
                total_loss += error ** 2
                
                user_emb = self.user_embeddings[user_id]
                item_emb = self.item_embeddings[item_id]
                
                user_emb += self.learning_rate * (error * item_emb - self.regularization * user_emb)
                item_emb += self.learning_rate * (error * user_emb - self.regularization * item_emb)
                
                self.bias += self.learning_rate * error
            
            if (epoch + 1) % 10 == 0:
                avg_loss = total_loss / len(interactions)
                logger.info(f"AttentionFM Epoch {epoch+1}/{epochs}, Avg Loss: {avg_loss:.4f}")
    
    def predict_score(self, user_id: str, item_id: str) -> float:
        if user_id not in self.user_embeddings or item_id not in self.item_embeddings:
            return 0.5
        
        user_emb = self.user_embeddings[user_id]
        item_emb = self.item_embeddings[item_id]
        
        linear_score = np.dot(user_emb, item_emb)
        
        attention_score = self._compute_attention_score(user_id, item_id)
        
        final_score = self.bias + linear_score * 0.7 + attention_score * 0.3
        
        return float(1.0 / (1.0 + np.exp(-np.clip(final_score, -10, 10))))
    
    def _compute_attention_score(self, user_id: str, item_id: str) -> float:
        user_features = self.user_features.get(user_id, [])
        item_features = self.item_features.get(item_id, [])
        
        if not user_features or not item_features:
            return 0.0
        
        user_feature_embs = []
        for f in user_features:
            if f in self.feature_embeddings:
                user_feature_embs.append(self.feature_embeddings[f])
        
        item_feature_embs = []
        for f in item_features:
            if f in self.feature_embeddings:
                item_feature_embs.append(self.feature_embeddings[f])
        
        if not user_feature_embs or not item_feature_embs:
            return 0.0
        
        user_agg = np.mean(user_feature_embs, axis=0)
        item_agg = np.mean(item_feature_embs, axis=0)
        
        return float(np.dot(user_agg, item_agg))
    
    def recommend(self, user_id: str, top_k: int = 20, context: Dict[str, Any] = None) -> List[RecommendationItem]:
        if user_id not in self.user_embeddings:
            logger.warning(f"User {user_id} not found in embeddings")
            return []
        
        scores = []
        for item_id in self.item_embeddings:
            score = self.predict_score(user_id, item_id)
            scores.append((item_id, score))
        
        scores.sort(key=lambda x: x[1], reverse=True)
        
        recommendations = []
        for rank, (item_id, score) in enumerate(scores[:top_k], 1):
            recommendations.append(RecommendationItem(
                id=f"rec_{user_id}_{item_id}",
                item_id=item_id,
                item_type="general",
                title=f"Item {item_id}",
                score=score,
                rank=rank,
                reason="AttentionFM recommendation",
                explanation="Recommended based on your behavior patterns"
            ))
        
        return recommendations


class KGEnhancedRecommender(BaseRecommender):
    def __init__(self, 
                 kg_service=None,
                 base_recommender: Optional[BaseRecommender] = None):
        super().__init__("KGEnhanced")
        
        self.kg_service = kg_service
        self.base_recommender = base_recommender or AttentionFactorizationMachine()
        
        self.kg_weight: float = 0.4
        self.base_weight: float = 0.6
        
        self.entity_item_map: Dict[str, List[str]] = {}
        self.item_entity_map: Dict[str, str] = {}
        
        logger.info("KG-Enhanced Recommender initialized")
    
    def set_kg_service(self, kg_service):
        self.kg_service = kg_service
    
    def train(self, interactions: List[UserItemInteraction], items: Dict[str, Any] = None):
        logger.info("Training KG-Enhanced Recommender")
        
        self.base_recommender.train(interactions, items)
        
        if items:
            for item_id, item_data in items.items():
                entity_id = item_data.get("entity_id")
                if entity_id:
                    if entity_id not in self.entity_item_map:
                        self.entity_item_map[entity_id] = []
                    self.entity_item_map[entity_id].append(item_id)
                    self.item_entity_map[item_id] = entity_id
        
        self.is_trained = True
        logger.info("KG-Enhanced Recommender training completed")
    
    def recommend(self, user_id: str, top_k: int = 20, context: Dict[str, Any] = None) -> List[RecommendationItem]:
        logger.info(f"Generating KG-enhanced recommendations for user {user_id}")
        
        base_recs = self.base_recommender.recommend(user_id, top_k * 2, context)
        
        kg_recs = self._generate_kg_recommendations(user_id, top_k * 2, context)
        
        merged_scores = {}
        
        for rec in base_recs:
            merged_scores[rec.item_id] = {
                "base_score": rec.score * self.base_weight,
                "kg_score": 0.0,
                "rec": rec
            }
        
        for rec in kg_recs:
            if rec.item_id not in merged_scores:
                merged_scores[rec.item_id] = {
                    "base_score": 0.0,
                    "kg_score": 0.0,
                    "rec": rec
                }
            merged_scores[rec.item_id]["kg_score"] = rec.score * self.kg_weight
        
        final_items = []
        for item_id, scores in merged_scores.items():
            total_score = scores["base_score"] + scores["kg_score"]
            final_items.append((item_id, total_score, scores["rec"]))
        
        final_items.sort(key=lambda x: x[1], reverse=True)
        
        recommendations = []
        for rank, (item_id, score, rec) in enumerate(final_items[:top_k], 1):
            rec.score = score
            rec.rank = rank
            
            if scores["kg_score"] > 0:
                rec.explanation = f"Recommended based on your interests and knowledge graph connections"
            
            recommendations.append(rec)
        
        logger.info(f"Generated {len(recommendations)} KG-enhanced recommendations")
        return recommendations
    
    def _generate_kg_recommendations(self, 
                                       user_id: str, 
                                       top_k: int,
                                       context: Dict[str, Any] = None) -> List[RecommendationItem]:
        if not self.kg_service:
            return []
        
        user_entity = self._get_user_entity(user_id)
        if not user_entity:
            return []
        
        reachable = self.kg_service.get_reachable_entities(
            user_entity, 
            max_hop=settings.MAX_HOPS
        )
        
        candidate_items = []
        
        for entity_id, (path, score) in reachable.items():
            if entity_id in self.entity_item_map:
                for item_id in self.entity_item_map[entity_id]:
                    kg_score = score * 0.5
                    
                    similarity = self._compute_user_item_similarity(user_id, item_id)
                    final_score = kg_score * 0.6 + similarity * 0.4
                    
                    entity = self.kg_service.get_entity(entity_id)
                    
                    candidate_items.append(RecommendationItem(
                        id=f"kg_rec_{user_id}_{item_id}",
                        item_id=item_id,
                        item_type=entity.entity_type if entity else "general",
                        title=entity.name if entity else f"Item {item_id}",
                        score=final_score,
                        rank=0,
                        reason="Knowledge graph connection",
                        explanation=f"Connected via: {' -> '.join(path)}",
                        kg_context={
                            "entity_id": entity_id,
                            "path": path,
                            "path_score": score
                        }
                    ))
        
        candidate_items.sort(key=lambda x: x.score, reverse=True)
        return candidate_items[:top_k]
    
    def _get_user_entity(self, user_id: str) -> Optional[str]:
        return None
    
    def _compute_user_item_similarity(self, user_id: str, item_id: str) -> float:
        if user_id in self.base_recommender.user_embeddings:
            user_emb = self.base_recommender.user_embeddings[user_id]
            if item_id in self.base_recommender.item_embeddings:
                item_emb = self.base_recommender.item_embeddings[item_id]
                
                norm_u = np.linalg.norm(user_emb)
                norm_i = np.linalg.norm(item_emb)
                
                if norm_u > 0 and norm_i > 0:
                    return float(np.dot(user_emb, item_emb) / (norm_u * norm_i))
        
        return 0.5
    
    def predict_score(self, user_id: str, item_id: str) -> float:
        base_score = self.base_recommender.predict_score(user_id, item_id)
        
        kg_score = 0.0
        if self.kg_service and item_id in self.item_entity_map:
            item_entity = self.item_entity_map[item_id]
            user_entity = self._get_user_entity(user_id)
            
            if user_entity:
                similarity = self.kg_service.compute_entity_similarity(user_entity, item_entity)
                kg_score = similarity
        
        final_score = base_score * self.base_weight + kg_score * self.kg_weight
        return final_score


class FewShotMetaLearner:
    def __init__(self, 
                 embedding_dim: int = 128,
                 inner_lr: float = 0.01,
                 outer_lr: float = 0.001):
        self.embedding_dim = embedding_dim
        self.inner_lr = inner_lr
        self.outer_lr = outer_lr
        
        self.prototype_network: Optional[np.ndarray] = None
        self.user_embeddings: Dict[str, np.ndarray] = {}
        self.item_embeddings: Dict[str, np.ndarray] = {}
        
        self.is_trained = False
        logger.info(f"Few-shot Meta Learner initialized: emb_dim={embedding_dim}")
    
    def train(self, 
              support_sets: Dict[str, List[UserItemInteraction]],
              query_sets: Dict[str, List[UserItemInteraction]]):
        logger.info("Training Few-shot Meta Learner")
        
        all_users = set(support_sets.keys()).union(set(query_sets.keys()))
        all_items = set()
        
        for user_id in support_sets:
            for interaction in support_sets[user_id]:
                all_items.add(interaction.item_id)
        
        for user_id in query_sets:
            for interaction in query_sets[user_id]:
                all_items.add(interaction.item_id)
        
        for user_id in all_users:
            if user_id not in self.user_embeddings:
                self.user_embeddings[user_id] = np.random.randn(self.embedding_dim).astype(np.float32) * 0.01
        
        for item_id in all_items:
            if item_id not in self.item_embeddings:
                self.item_embeddings[item_id] = np.random.randn(self.embedding_dim).astype(np.float32) * 0.01
        
        self.prototype_network = np.random.randn(self.embedding_dim, self.embedding_dim).astype(np.float32) * 0.01
        
        for epoch in range(100):
            total_loss = 0.0
            
            for task_id in support_sets:
                support_data = support_sets[task_id]
                query_data = query_sets.get(task_id, [])
                
                if not support_data or not query_data:
                    continue
                
                prototype = self._compute_prototype(support_data)
                
                for interaction in query_data:
                    item_id = interaction.item_id
                    target = interaction.score
                    
                    if item_id not in self.item_embeddings:
                        continue
                    
                    item_emb = self.item_embeddings[item_id]
                    
                    similarity = self._compute_cosine_similarity(prototype, item_emb)
                    pred = self._sigmoid(similarity * 5.0)
                    
                    error = target - pred
                    total_loss += error ** 2
                    
                    grad = error * self._sigmoid_grad(pred)
                    
                    item_emb += self.inner_lr * grad * prototype
                    
                    prototype += self.inner_lr * grad * item_emb
                
                self._update_with_prototype(prototype, support_data)
            
            if (epoch + 1) % 10 == 0:
                logger.info(f"Meta-Learner Epoch {epoch+1}/100, Loss: {total_loss:.4f}")
        
        self.is_trained = True
        logger.info("Few-shot Meta Learner training completed")
    
    def _compute_prototype(self, interactions: List[UserItemInteraction]) -> np.ndarray:
        if not interactions:
            return np.zeros(self.embedding_dim, dtype=np.float32)
        
        embeddings = []
        for interaction in interactions:
            item_id = interaction.item_id
            if item_id in self.item_embeddings:
                weighted_emb = self.item_embeddings[item_id] * interaction.score
                embeddings.append(weighted_emb)
        
        if not embeddings:
            return np.zeros(self.embedding_dim, dtype=np.float32)
        
        return np.mean(embeddings, axis=0)
    
    def _compute_cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
        
        return float(np.dot(a, b) / (norm_a * norm_b))
    
    def _sigmoid(self, x: float) -> float:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -10, 10)))
    
    def _sigmoid_grad(self, y: float) -> float:
        return y * (1 - y)
    
    def _update_with_prototype(self, prototype: np.ndarray, interactions: List[UserItemInteraction]):
        if self.prototype_network is None:
            return
        
        for interaction in interactions:
            item_id = interaction.item_id
            if item_id in self.item_embeddings:
                item_emb = self.item_embeddings[item_id]
                
                adapted = np.dot(prototype.reshape(1, -1), self.prototype_network).flatten()
                
                self.item_embeddings[item_id] = item_emb * 0.7 + adapted * 0.3
    
    def adapt_and_recommend(self, 
                             user_id: str,
                             cold_start_interactions: List[UserItemInteraction],
                             candidate_items: List[str],
                             top_k: int = 20) -> List[RecommendationItem]:
        logger.info(f"Adapting for cold-start user {user_id} with {len(cold_start_interactions)} interactions")
        
        prototype = self._compute_prototype(cold_start_interactions)
        
        if user_id not in self.user_embeddings:
            self.user_embeddings[user_id] = prototype
        
        scores = []
        for item_id in candidate_items:
            if item_id not in self.item_embeddings:
                continue
            
            item_emb = self.item_embeddings[item_id]
            similarity = self._compute_cosine_similarity(prototype, item_emb)
            
            score = self._sigmoid(similarity * 5.0)
            scores.append((item_id, score))
        
        scores.sort(key=lambda x: x[1], reverse=True)
        
        recommendations = []
        for rank, (item_id, score) in enumerate(scores[:top_k], 1):
            recommendations.append(RecommendationItem(
                id=f"meta_rec_{user_id}_{item_id}",
                item_id=item_id,
                item_type="general",
                title=f"Item {item_id}",
                score=score,
                rank=rank,
                reason="Few-shot meta-learning recommendation",
                explanation="Recommended for cold-start user with limited data"
            ))
        
        logger.info(f"Generated {len(recommendations)} meta-learning recommendations")
        return recommendations


class HybridRecommender(BaseRecommender):
    def __init__(self):
        super().__init__("Hybrid")
        
        self.attention_fm = AttentionFactorizationMachine()
        self.kg_recommender = KGEnhancedRecommender()
        self.meta_learner = FewShotMetaLearner()
        
        self.weights = {
            "attention_fm": 0.35,
            "kg": 0.35,
            "popularity": 0.15,
            "freshness": 0.15
        }
        
        self.popular_items: Dict[str, float] = {}
        self.item_freshness: Dict[str, datetime] = {}
        
        logger.info("Hybrid Recommender initialized")
    
    def train(self, interactions: List[UserItemInteraction], items: Dict[str, Any] = None):
        logger.info("Training Hybrid Recommender")
        
        self.attention_fm.train(interactions, items)
        self.kg_recommender.train(interactions, items)
        
        item_counts = {}
        for interaction in interactions:
            item_id = interaction.item_id
            item_counts[item_id] = item_counts.get(item_id, 0) + 1
            
            if item_id not in self.item_freshness:
                self.item_freshness[item_id] = interaction.timestamp
            elif interaction.timestamp > self.item_freshness[item_id]:
                self.item_freshness[item_id] = interaction.timestamp
        
        if item_counts:
            max_count = max(item_counts.values())
            for item_id, count in item_counts.items():
                self.popular_items[item_id] = count / max_count
        
        self.is_trained = True
        logger.info("Hybrid Recommender training completed")
    
    def recommend(self, user_id: str, top_k: int = 20, context: Dict[str, Any] = None) -> List[RecommendationItem]:
        logger.info(f"Generating hybrid recommendations for user {user_id}")
        
        fm_recs = self.attention_fm.recommend(user_id, top_k * 2, context)
        kg_recs = self.kg_recommender.recommend(user_id, top_k * 2, context)
        
        all_scores = {}
        all_recs = {}
        
        for rec in fm_recs:
            all_scores[rec.item_id] = rec.score * self.weights["attention_fm"]
            all_recs[rec.item_id] = rec
        
        for rec in kg_recs:
            if rec.item_id not in all_scores:
                all_scores[rec.item_id] = 0.0
                all_recs[rec.item_id] = rec
            all_scores[rec.item_id] += rec.score * self.weights["kg"]
        
        for item_id, pop_score in self.popular_items.items():
            if item_id not in all_scores:
                all_scores[item_id] = 0.0
            all_scores[item_id] += pop_score * self.weights["popularity"]
        
        current_time = datetime.now()
        for item_id, timestamp in self.item_freshness.items():
            age_days = (current_time - timestamp).total_seconds() / (24 * 3600)
            freshness = np.exp(-age_days / 30.0)
            
            if item_id not in all_scores:
                all_scores[item_id] = 0.0
            all_scores[item_id] += freshness * self.weights["freshness"]
        
        scored_items = [(item_id, score, all_recs.get(item_id)) for item_id, score in all_scores.items()]
        scored_items.sort(key=lambda x: x[1], reverse=True)
        
        recommendations = []
        for rank, (item_id, score, rec) in enumerate(scored_items[:top_k], 1):
            if rec is None:
                rec = RecommendationItem(
                    id=f"hybrid_rec_{user_id}_{item_id}",
                    item_id=item_id,
                    item_type="general",
                    title=f"Item {item_id}",
                    score=score,
                    rank=rank
                )
            
            rec.score = score
            rec.rank = rank
            recommendations.append(rec)
        
        logger.info(f"Generated {len(recommendations)} hybrid recommendations")
        return recommendations
    
    def predict_score(self, user_id: str, item_id: str) -> float:
        fm_score = self.attention_fm.predict_score(user_id, item_id)
        kg_score = self.kg_recommender.predict_score(user_id, item_id)
        
        pop_score = self.popular_items.get(item_id, 0.0)
        
        freshness = 0.5
        if item_id in self.item_freshness:
            current_time = datetime.now()
            age_days = (current_time - self.item_freshness[item_id]).total_seconds() / (24 * 3600)
            freshness = np.exp(-age_days / 30.0)
        
        final_score = (
            fm_score * self.weights["attention_fm"] +
            kg_score * self.weights["kg"] +
            pop_score * self.weights["popularity"] +
            freshness * self.weights["freshness"]
        )
        
        return final_score
    
    def handle_cold_start(self,
                           user_id: str,
                           initial_interactions: List[UserItemInteraction],
                           candidate_items: List[str],
                           top_k: int = 20) -> List[RecommendationItem]:
        logger.info(f"Handling cold-start for user {user_id}")
        
        if len(initial_interactions) < 5:
            return self.meta_learner.adapt_and_recommend(
                user_id, initial_interactions, candidate_items, top_k
            )
        else:
            self.train(initial_interactions)
            return self.recommend(user_id, top_k)


recommender = HybridRecommender()
