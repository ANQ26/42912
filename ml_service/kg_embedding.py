"""
知识图谱嵌入模块
支持 TransE、DistMult、ComplEx 等图谱嵌入算法
结合动态图谱嵌入技术
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np

from ml_service.config import settings
from ml_service.logger import logger


@dataclass
class KGEntity:
    id: str
    name: str
    entity_type: str
    description: Optional[str] = None
    aliases: List[str] = field(default_factory=list)
    categories: List[str] = field(default_factory=list)
    properties: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[np.ndarray] = None
    popularity: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class KGRelation:
    id: str
    subject_id: str
    object_id: str
    predicate: str
    predicate_cn: Optional[str] = None
    weight: float = 1.0
    evidence: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class KGPath:
    entities: List[str]
    relations: List[str]
    score: float
    path_length: int
    explanation: Optional[str] = None


class BaseKGEmbedder(ABC):
    def __init__(self, embedding_dim: int = 128):
        self.embedding_dim = embedding_dim
        self.entity_embeddings: Dict[str, np.ndarray] = {}
        self.relation_embeddings: Dict[str, np.ndarray] = {}
        self.entities: Dict[str, KGEntity] = {}
        self.relations: List[KGRelation] = []
        
        logger.info(f"Initialized KG embedder with dim={embedding_dim}")
    
    @abstractmethod
    def train(self, entities: List[KGEntity], relations: List[KGRelation], epochs: int = 100):
        pass
    
    @abstractmethod
    def compute_similarity(self, entity_id_1: str, entity_id_2: str) -> float:
        pass
    
    @abstractmethod
    def predict_link(self, subject_id: str, predicate: str, object_id: str) -> float:
        pass
    
    def get_entity_embedding(self, entity_id: str) -> Optional[np.ndarray]:
        return self.entity_embeddings.get(entity_id)
    
    def get_relation_embedding(self, predicate: str) -> Optional[np.ndarray]:
        return self.relation_embeddings.get(predicate)


class TransEEmbedder(BaseKGEmbedder):
    def __init__(self, embedding_dim: int = 128, margin: float = 1.0, learning_rate: float = 0.01):
        super().__init__(embedding_dim)
        self.margin = margin
        self.learning_rate = learning_rate
        self.normalize_embeddings = True
        
        logger.info(f"TransE embedder initialized: margin={margin}, lr={learning_rate}")
    
    def train(self, entities: List[KGEntity], relations: List[KGRelation], epochs: int = 100):
        logger.info(f"Training TransE with {len(entities)} entities, {len(relations)} relations")
        
        self.entities = {e.id: e for e in entities}
        self.relations = relations
        
        entity_ids = list(self.entities.keys())
        predicates = list(set(r.predicate for r in relations))
        
        for e_id in entity_ids:
            if e_id not in self.entity_embeddings:
                self.entity_embeddings[e_id] = self._init_embedding()
        
        for pred in predicates:
            if pred not in self.relation_embeddings:
                self.relation_embeddings[pred] = self._init_embedding()
        
        if self.normalize_embeddings:
            for e_id in self.entity_embeddings:
                self._normalize(self.entity_embeddings[e_id])
        
        for epoch in range(epochs):
            total_loss = 0.0
            
            for relation in relations:
                if (relation.subject_id not in self.entity_embeddings or 
                    relation.object_id not in self.entity_embeddings or
                    relation.predicate not in self.relation_embeddings):
                    continue
                
                pos_score = self._compute_score(
                    relation.subject_id,
                    relation.predicate,
                    relation.object_id
                )
                
                neg_subject, neg_object = self._generate_negative_sample(
                    relation, entity_ids
                )
                
                neg_score_1 = self._compute_score(
                    neg_subject,
                    relation.predicate,
                    relation.object_id
                )
                
                neg_score_2 = self._compute_score(
                    relation.subject_id,
                    relation.predicate,
                    neg_object
                )
                
                loss = max(0.0, self.margin + pos_score - neg_score_1)
                loss += max(0.0, self.margin + pos_score - neg_score_2)
                
                total_loss += loss
                
                if loss > 0:
                    self._update_embeddings(
                        relation.subject_id,
                        relation.predicate,
                        relation.object_id,
                        neg_subject,
                        neg_object
                    )
            
            if (epoch + 1) % 10 == 0:
                logger.info(f"TransE Epoch {epoch+1}/{epochs}, Loss: {total_loss:.4f}")
        
        logger.info("TransE training completed")
    
    def _init_embedding(self) -> np.ndarray:
        scale = 6.0 / np.sqrt(self.embedding_dim)
        return np.random.uniform(-scale, scale, self.embedding_dim).astype(np.float32)
    
    def _normalize(self, embedding: np.ndarray):
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding /= norm
    
    def _compute_score(self, subject_id: str, predicate: str, object_id: str) -> float:
        s = self.entity_embeddings[subject_id]
        r = self.relation_embeddings[predicate]
        o = self.entity_embeddings[object_id]
        
        return np.linalg.norm(s + r - o)
    
    def _generate_negative_sample(self, relation: KGRelation, entity_ids: List[str]) -> Tuple[str, str]:
        neg_subject = relation.subject_id
        while neg_subject == relation.subject_id:
            neg_subject = np.random.choice(entity_ids)
        
        neg_object = relation.object_id
        while neg_object == relation.object_id:
            neg_object = np.random.choice(entity_ids)
        
        return neg_subject, neg_object
    
    def _update_embeddings(self, 
                           subject_id: str, 
                           predicate: str, 
                           object_id: str,
                           neg_subject: str,
                           neg_object: str):
        s = self.entity_embeddings[subject_id]
        r = self.relation_embeddings[predicate]
        o = self.entity_embeddings[object_id]
        
        pos_error = s + r - o
        pos_norm = np.linalg.norm(pos_error)
        if pos_norm > 0:
            pos_error /= pos_norm
        
        s_neg = self.entity_embeddings[neg_subject]
        o_neg = self.entity_embeddings[neg_object]
        
        neg_error_1 = s_neg + r - o
        neg_norm_1 = np.linalg.norm(neg_error_1)
        if neg_norm_1 > 0:
            neg_error_1 /= neg_norm_1
        
        neg_error_2 = s + r - o_neg
        neg_norm_2 = np.linalg.norm(neg_error_2)
        if neg_norm_2 > 0:
            neg_error_2 /= neg_norm_2
        
        gradient = self.learning_rate * (pos_error - neg_error_1 - neg_error_2)
        
        s -= gradient
        r -= gradient
        o += gradient
        
        if self.normalize_embeddings:
            self._normalize(s)
            self._normalize(o)
    
    def compute_similarity(self, entity_id_1: str, entity_id_2: str) -> float:
        e1 = self.entity_embeddings.get(entity_id_1)
        e2 = self.entity_embeddings.get(entity_id_2)
        
        if e1 is None or e2 is None:
            return 0.0
        
        norm1 = np.linalg.norm(e1)
        norm2 = np.linalg.norm(e2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(np.dot(e1, e2) / (norm1 * norm2))
    
    def predict_link(self, subject_id: str, predicate: str, object_id: str) -> float:
        if (subject_id not in self.entity_embeddings or
            object_id not in self.entity_embeddings or
            predicate not in self.relation_embeddings):
            return 0.0
        
        score = self._compute_score(subject_id, predicate, object_id)
        
        return float(1.0 / (1.0 + score))


class DistMultEmbedder(BaseKGEmbedder):
    def __init__(self, embedding_dim: int = 128, learning_rate: float = 0.01):
        super().__init__(embedding_dim)
        self.learning_rate = learning_rate
        self.relation_diag: Dict[str, np.ndarray] = {}
        
        logger.info(f"DistMult embedder initialized: lr={learning_rate}")
    
    def train(self, entities: List[KGEntity], relations: List[KGRelation], epochs: int = 100):
        logger.info(f"Training DistMult with {len(entities)} entities, {len(relations)} relations")
        
        self.entities = {e.id: e for e in entities}
        self.relations = relations
        
        entity_ids = list(self.entities.keys())
        predicates = list(set(r.predicate for r in relations))
        
        for e_id in entity_ids:
            if e_id not in self.entity_embeddings:
                self.entity_embeddings[e_id] = np.random.normal(0, 0.1, self.embedding_dim).astype(np.float32)
        
        for pred in predicates:
            if pred not in self.relation_diag:
                self.relation_diag[pred] = np.random.normal(0, 0.1, self.embedding_dim).astype(np.float32)
        
        for epoch in range(epochs):
            total_loss = 0.0
            
            for relation in relations:
                if (relation.subject_id not in self.entity_embeddings or 
                    relation.object_id not in self.entity_embeddings or
                    relation.predicate not in self.relation_diag):
                    continue
                
                pos_score = self._compute_score(
                    relation.subject_id,
                    relation.predicate,
                    relation.object_id
                )
                
                neg_subject, neg_object = self._generate_negative_sample(
                    relation, entity_ids
                )
                
                neg_score_1 = self._compute_score(
                    neg_subject,
                    relation.predicate,
                    relation.object_id
                )
                
                neg_score_2 = self._compute_score(
                    relation.subject_id,
                    relation.predicate,
                    neg_object
                )
                
                pos_loss = -np.log(self._sigmoid(pos_score))
                neg_loss_1 = -np.log(self._sigmoid(-neg_score_1))
                neg_loss_2 = -np.log(self._sigmoid(-neg_score_2))
                
                loss = pos_loss + neg_loss_1 + neg_loss_2
                total_loss += loss
                
                self._update_embeddings(
                    relation.subject_id,
                    relation.predicate,
                    relation.object_id,
                    neg_subject,
                    neg_object,
                    pos_score,
                    neg_score_1,
                    neg_score_2
                )
            
            if (epoch + 1) % 10 == 0:
                logger.info(f"DistMult Epoch {epoch+1}/{epochs}, Loss: {total_loss:.4f}")
        
        logger.info("DistMult training completed")
    
    def _sigmoid(self, x: float) -> float:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -10, 10)))
    
    def _compute_score(self, subject_id: str, predicate: str, object_id: str) -> float:
        s = self.entity_embeddings[subject_id]
        r = self.relation_diag[predicate]
        o = self.entity_embeddings[object_id]
        
        return float(np.sum(s * r * o))
    
    def _generate_negative_sample(self, relation: KGRelation, entity_ids: List[str]) -> Tuple[str, str]:
        neg_subject = relation.subject_id
        while neg_subject == relation.subject_id:
            neg_subject = np.random.choice(entity_ids)
        
        neg_object = relation.object_id
        while neg_object == relation.object_id:
            neg_object = np.random.choice(entity_ids)
        
        return neg_subject, neg_object
    
    def _update_embeddings(self,
                           subject_id: str,
                           predicate: str,
                           object_id: str,
                           neg_subject: str,
                           neg_object: str,
                           pos_score: float,
                           neg_score_1: float,
                           neg_score_2: float):
        s = self.entity_embeddings[subject_id]
        r = self.relation_diag[predicate]
        o = self.entity_embeddings[object_id]
        s_neg = self.entity_embeddings[neg_subject]
        o_neg = self.entity_embeddings[neg_object]
        
        pos_grad = -(1 - self._sigmoid(pos_score))
        neg_grad_1 = self._sigmoid(-neg_score_1)
        neg_grad_2 = self._sigmoid(-neg_score_2)
        
        s -= self.learning_rate * (pos_grad * r * o + neg_grad_1 * r * o + neg_grad_2 * r * o_neg)
        r -= self.learning_rate * (pos_grad * s * o + neg_grad_1 * s_neg * o + neg_grad_2 * s * o_neg)
        o -= self.learning_rate * (pos_grad * s * r + neg_grad_1 * s_neg * r + neg_grad_2 * s * r)
        s_neg -= self.learning_rate * neg_grad_1 * r * o
        o_neg -= self.learning_rate * neg_grad_2 * s * r
    
    def compute_similarity(self, entity_id_1: str, entity_id_2: str) -> float:
        e1 = self.entity_embeddings.get(entity_id_1)
        e2 = self.entity_embeddings.get(entity_id_2)
        
        if e1 is None or e2 is None:
            return 0.0
        
        norm1 = np.linalg.norm(e1)
        norm2 = np.linalg.norm(e2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(np.dot(e1, e2) / (norm1 * norm2))
    
    def predict_link(self, subject_id: str, predicate: str, object_id: str) -> float:
        if (subject_id not in self.entity_embeddings or
            object_id not in self.entity_embeddings or
            predicate not in self.relation_diag):
            return 0.0
        
        score = self._compute_score(subject_id, predicate, object_id)
        return self._sigmoid(score)


class DynamicKGEmbedder(BaseKGEmbedder):
    def __init__(self, embedding_dim: int = 128, base_embedder: Optional[BaseKGEmbedder] = None):
        super().__init__(embedding_dim)
        self.base_embedder = base_embedder or TransEEmbedder(embedding_dim)
        self.temporal_embeddings: Dict[str, Dict[datetime, np.ndarray]] = {}
        self.update_count: Dict[str, int] = {}
        
        logger.info("Dynamic KG embedder initialized")
    
    def train(self, entities: List[KGEntity], relations: List[KGRelation], epochs: int = 100):
        self.base_embedder.train(entities, relations, epochs)
        
        self.entity_embeddings = self.base_embedder.entity_embeddings.copy()
        
        current_time = datetime.now()
        for entity_id, embedding in self.entity_embeddings.items():
            if entity_id not in self.temporal_embeddings:
                self.temporal_embeddings[entity_id] = {}
            self.temporal_embeddings[entity_id][current_time] = embedding.copy()
            self.update_count[entity_id] = 1
        
        logger.info("Dynamic KG training completed")
    
    def update_entity_embedding(self, 
                                 entity_id: str, 
                                 new_evidence: Dict[str, Any],
                                 learning_rate: float = 0.05):
        if entity_id not in self.entity_embeddings:
            logger.warning(f"Entity {entity_id} not found, cannot update embedding")
            return
        
        current_embedding = self.entity_embeddings[entity_id].copy()
        
        if "related_entities" in new_evidence:
            for related_id, weight in new_evidence["related_entities"].items():
                if related_id in self.entity_embeddings:
                    related_emb = self.entity_embeddings[related_id]
                    current_embedding += learning_rate * weight * related_emb
        
        if "behavior_feedback" in new_evidence:
            feedback = new_evidence["behavior_feedback"]
            if feedback.get("positive"):
                current_embedding *= 1.05
            elif feedback.get("negative"):
                current_embedding *= 0.95
        
        norm = np.linalg.norm(current_embedding)
        if norm > 0:
            current_embedding /= norm
        
        self.entity_embeddings[entity_id] = current_embedding
        
        current_time = datetime.now()
        if entity_id not in self.temporal_embeddings:
            self.temporal_embeddings[entity_id] = {}
        self.temporal_embeddings[entity_id][current_time] = current_embedding.copy()
        
        self.update_count[entity_id] = self.update_count.get(entity_id, 0) + 1
        
        logger.info(f"Updated embedding for entity {entity_id} (update #{self.update_count[entity_id]})")
    
    def get_temporal_embedding(self, entity_id: str, time_point: datetime) -> Optional[np.ndarray]:
        if entity_id not in self.temporal_embeddings:
            return self.entity_embeddings.get(entity_id)
        
        timestamps = sorted(self.temporal_embeddings[entity_id].keys())
        
        for i, ts in enumerate(timestamps):
            if ts > time_point:
                if i > 0:
                    return self.temporal_embeddings[entity_id][timestamps[i-1]]
                return self.temporal_embeddings[entity_id][timestamps[0]]
        
        return self.temporal_embeddings[entity_id][timestamps[-1]]
    
    def compute_similarity(self, entity_id_1: str, entity_id_2: str) -> float:
        return self.base_embedder.compute_similarity(entity_id_1, entity_id_2)
    
    def predict_link(self, subject_id: str, predicate: str, object_id: str) -> float:
        return self.base_embedder.predict_link(subject_id, predicate, object_id)


class KnowledgeGraphService:
    def __init__(self):
        self.entities: Dict[str, KGEntity] = {}
        self.relations: List[KGRelation] = []
        self.entity_index: Dict[str, List[str]] = {}
        self.embedder = DynamicKGEmbedder(
            embedding_dim=settings.KG_EMBEDDING_DIM
        )
        
        logger.info("Knowledge graph service initialized")
    
    def add_entity(self, entity: KGEntity):
        self.entities[entity.id] = entity
        
        if entity.name:
            if entity.name not in self.entity_index:
                self.entity_index[entity.name] = []
            if entity.id not in self.entity_index[entity.name]:
                self.entity_index[entity.name].append(entity.id)
        
        for alias in entity.aliases:
            if alias not in self.entity_index:
                self.entity_index[alias] = []
            if entity.id not in self.entity_index[alias]:
                self.entity_index[alias].append(entity.id)
        
        logger.info(f"Added entity: {entity.id} ({entity.name})")
    
    def add_relation(self, relation: KGRelation):
        self.relations.append(relation)
        logger.info(f"Added relation: {relation.subject_id} -{relation.predicate}-> {relation.object_id}")
    
    def get_entity(self, entity_id: str) -> Optional[KGEntity]:
        return self.entities.get(entity_id)
    
    def search_entities(self, query: str, entity_type: Optional[str] = None, limit: int = 20) -> List[KGEntity]:
        results = []
        query_lower = query.lower()
        
        for name, entity_ids in self.entity_index.items():
            if query_lower in name.lower():
                for e_id in entity_ids:
                    entity = self.entities.get(e_id)
                    if entity:
                        if entity_type and entity.entity_type != entity_type:
                            continue
                        results.append(entity)
        
        if not results:
            for entity in self.entities.values():
                if (query_lower in entity.name.lower() or
                    query_lower in (entity.description or "").lower()):
                    if entity_type and entity.entity_type != entity_type:
                        continue
                    results.append(entity)
        
        results.sort(key=lambda e: e.popularity, reverse=True)
        return results[:limit]
    
    def find_path(self, 
                  start_id: str, 
                  end_id: str, 
                  max_hop: int = 3,
                  max_paths: int = 5) -> List[KGPath]:
        if start_id not in self.entities or end_id not in self.entities:
            return []
        
        from collections import deque
        
        paths = []
        visited = set()
        
        queue = deque()
        queue.append((start_id, [start_id], [], 0))
        visited.add(start_id)
        
        while queue:
            current, entity_path, relation_path, score = queue.popleft()
            
            if current == end_id:
                paths.append(KGPath(
                    entities=entity_path,
                    relations=relation_path,
                    score=score,
                    path_length=len(entity_path) - 1
                ))
                if len(paths) >= max_paths:
                    break
                continue
            
            if len(entity_path) - 1 >= max_hop:
                continue
            
            for relation in self.relations:
                if relation.subject_id == current:
                    next_entity = relation.object_id
                    if next_entity not in visited:
                        new_score = score + relation.weight
                        queue.append((
                            next_entity,
                            entity_path + [next_entity],
                            relation_path + [relation.predicate],
                            new_score
                        ))
                        visited.add(next_entity)
        
        paths.sort(key=lambda p: (p.path_length, -p.score))
        return paths[:max_paths]
    
    def get_reachable_entities(self, 
                                start_id: str, 
                                predicate: Optional[str] = None,
                                max_hop: int = 2) -> Dict[str, Tuple[List[str], float]]:
        if start_id not in self.entities:
            return {}
        
        from collections import deque
        
        reachable = {}
        visited = {start_id}
        
        queue = deque()
        queue.append((start_id, [], 0, 1.0))
        
        while queue:
            current, path, hops, score = queue.popleft()
            
            if hops >= max_hop:
                continue
            
            for relation in self.relations:
                if relation.subject_id == current:
                    if predicate and relation.predicate != predicate:
                        continue
                    
                    next_entity = relation.object_id
                    if next_entity not in visited:
                        new_score = score * relation.weight
                        new_path = path + [relation.predicate]
                        
                        if next_entity not in reachable or new_score > reachable[next_entity][1]:
                            reachable[next_entity] = (new_path, new_score)
                        
                        visited.add(next_entity)
                        queue.append((next_entity, new_path, hops + 1, new_score))
        
        return reachable
    
    def train_embeddings(self, epochs: int = 100):
        if not self.entities:
            logger.warning("No entities found for embedding training")
            return
        
        entities_list = list(self.entities.values())
        self.embedder.train(entities_list, self.relations, epochs)
        
        for entity_id, embedding in self.embedder.entity_embeddings.items():
            if entity_id in self.entities:
                self.entities[entity_id].embedding = embedding
        
        logger.info("Embedding training completed")
    
    def get_entity_embedding(self, entity_id: str) -> Optional[np.ndarray]:
        return self.embedder.get_entity_embedding(entity_id)
    
    def compute_entity_similarity(self, entity_id_1: str, entity_id_2: str) -> float:
        return self.embedder.compute_similarity(entity_id_1, entity_id_2)
    
    def reason(self, 
               subject_id: str, 
               predicate: str, 
               threshold: float = 0.6) -> List[Dict[str, Any]]:
        results = []
        
        reachable = self.get_reachable_entities(subject_id, predicate, max_hop=settings.MAX_HOPS)
        
        for object_id, (path, score) in reachable.items():
            if score >= threshold:
                entity = self.entities.get(object_id)
                results.append({
                    "object_id": object_id,
                    "object_name": entity.name if entity else None,
                    "object_type": entity.entity_type if entity else None,
                    "path": path,
                    "score": score,
                    "confidence": min(score, 1.0)
                })
        
        results.sort(key=lambda x: x["score"], reverse=True)
        return results
    
    def explain_recommendation(self, 
                                user_id: str, 
                                item_id: str,
                                user_profile_service=None) -> Dict[str, Any]:
        explanation = {
            "user_id": user_id,
            "item_id": item_id,
            "reasons": [],
            "overall_confidence": 0.0
        }
        
        item_entity = self.entities.get(item_id)
        if not item_entity:
            return explanation
        
        if user_profile_service:
            profile = user_profile_service.get_or_create_profile(user_id)
            
            for interest in profile.interests:
                if interest.entity_id:
                    interest_entity = self.entities.get(interest.entity_id)
                    if interest_entity:
                        similarity = self.compute_entity_similarity(interest.entity_id, item_id)
                        if similarity > 0.5:
                            explanation["reasons"].append({
                                "type": "interest_similarity",
                                "interest_category": interest.category,
                                "interest_entity": interest_entity.name,
                                "item_entity": item_entity.name,
                                "similarity": similarity,
                                "confidence": similarity * interest.score
                            })
                        
                        paths = self.find_path(interest.entity_id, item_id, max_hop=2)
                        for path in paths:
                            explanation["reasons"].append({
                                "type": "kg_path",
                                "path_entities": [self.entities.get(e, {}).name for e in path.entities],
                                "path_relations": path.relations,
                                "score": path.score,
                                "confidence": path.score / 3.0
                            })
        
        if explanation["reasons"]:
            explanation["reasons"].sort(key=lambda x: x["confidence"], reverse=True)
            explanation["overall_confidence"] = max(r["confidence"] for r in explanation["reasons"])
        
        return explanation


kg_service = KnowledgeGraphService()
