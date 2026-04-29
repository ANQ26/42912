"""
ML Service API - FastAPI 入口
提供用户画像、意图识别、推荐算法、知识图谱等服务
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from ml_service.config import settings
from ml_service.logger import logger
from ml_service.feature_engineering import feature_pipeline, BehaviorFeature
from ml_service.intent_recognition import intent_service, IntentType, UserIntent
from ml_service.user_profile import profile_service, DynamicUserProfile, UserInterest
from ml_service.kg_embedding import kg_service, KGEntity, KGRelation, KGPath
from ml_service.recommendation import recommender, RecommendationItem, UserItemInteraction
from ml_service.offline_engine import offline_engine, LightweightModel

app = FastAPI(
    title="KG-RecSys ML Service",
    description="基于知识图谱语义推理的智能推荐系统机器学习服务",
    version=settings.APP_VERSION
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    timestamp: str


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="ok",
        service=settings.APP_NAME,
        version=settings.APP_VERSION,
        timestamp=datetime.now().isoformat()
    )


@app.get("/")
async def root():
    return {
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "endpoints": {
            "health": "/health",
            "docs": "/docs",
            "user_profile": "/api/v1/profile/{user_id}",
            "behavior": "/api/v1/behavior/log",
            "intent": "/api/v1/intent/{user_id}",
            "recommend": "/api/v1/recommend/{user_id}",
            "kg": "/api/v1/kg/entity/{entity_id}"
        }
    }


class BehaviorLogRequest(BaseModel):
    user_id: str
    session_id: Optional[str] = None
    action: str
    action_type: Optional[str] = None
    category: Optional[str] = None
    item_id: Optional[str] = None
    item_type: Optional[str] = None
    item_title: Optional[str] = None
    item_categories: Optional[List[str]] = None
    time_spent: int = 0
    scroll_depth: float = 0.0
    source: Optional[str] = None
    referrer: Optional[str] = None
    page_url: Optional[str] = None
    device: Optional[str] = None
    os: Optional[str] = None
    browser: Optional[str] = None
    ip: Optional[str] = None
    location: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    kg_entities: Optional[List[str]] = None
    timestamp: Optional[datetime] = None


class BehaviorLogResponse(BaseModel):
    log_id: str
    status: str
    profile_updated: bool
    features_extracted: int


@app.post("/api/v1/behavior/log", response_model=BehaviorLogResponse)
async def log_behavior(request: BehaviorLogRequest):
    logger.info(f"Logging behavior for user {request.user_id}: {request.action}")
    
    behavior_data = {
        "user_id": request.user_id,
        "session_id": request.session_id,
        "action": request.action,
        "action_type": request.action_type,
        "category": request.category,
        "item_id": request.item_id,
        "item_type": request.item_type,
        "item_title": request.item_title,
        "item_categories": request.item_categories,
        "time_spent": request.time_spent,
        "scroll_depth": request.scroll_depth,
        "source": request.source,
        "referrer": request.referrer,
        "page_url": request.page_url,
        "device": request.device,
        "os": request.os,
        "browser": request.browser,
        "ip": request.ip,
        "location": request.location,
        "metadata": request.metadata,
        "kg_entities": request.kg_entities,
        "created_at": request.timestamp or datetime.now()
    }
    
    profile = profile_service.update_profile_with_behavior(
        request.user_id, 
        behavior_data
    )
    
    behavior_logs = [behavior_data]
    features = feature_pipeline.process(behavior_logs, request.user_id)
    
    intent_service.recognize(request.user_id, behavior_logs)
    
    return BehaviorLogResponse(
        log_id=f"log_{request.user_id}_{datetime.now().strftime('%Y%m%d%H%M%S')}",
        status="success",
        profile_updated=True,
        features_extracted=features.get("feature_count", 0)
    )


class UserProfileResponse(BaseModel):
    user_id: str
    basic_attributes: Dict[str, Any]
    top_interests: List[Dict[str, Any]]
    behavior_statistics: Dict[str, Any]
    last_updated_at: str
    profile_version: int


@app.get("/api/v1/profile/{user_id}", response_model=UserProfileResponse)
async def get_user_profile(user_id: str):
    logger.info(f"Getting profile for user {user_id}")
    
    snapshot = profile_service.get_profile_snapshot(user_id)
    
    return UserProfileResponse(
        user_id=snapshot["user_id"],
        basic_attributes=snapshot["basic_attributes"],
        top_interests=snapshot["top_interests"],
        behavior_statistics=snapshot["behavior_statistics"],
        last_updated_at=snapshot["last_updated_at"],
        profile_version=snapshot["profile_version"]
    )


class UserInterestResponse(BaseModel):
    user_id: str
    interests: List[Dict[str, Any]]
    count: int


@app.get("/api/v1/profile/{user_id}/interests", response_model=UserInterestResponse)
async def get_user_interests(
    user_id: str,
    category: Optional[str] = Query(None, description="兴趣类别过滤"),
    limit: int = Query(20, ge=1, le=100, description="返回数量限制")
):
    logger.info(f"Getting interests for user {user_id}")
    
    profile = profile_service.get_or_create_profile(user_id)
    top_interests = profile.get_top_interests(limit, category)
    
    current_time = datetime.now()
    interests_list = [
        {
            "category": i.category,
            "sub_category": i.sub_category,
            "entity_id": i.entity_id,
            "score": i.get_decayed_score(current_time),
            "confidence": i.confidence,
            "is_long_term": i.is_long_term,
            "click_count": i.click_count,
            "view_count": i.view_count,
            "last_occurred_at": i.last_occurred_at.isoformat()
        }
        for i in top_interests
    ]
    
    return UserInterestResponse(
        user_id=user_id,
        interests=interests_list,
        count=len(interests_list)
    )


class UserIntentResponse(BaseModel):
    user_id: str
    primary_intent: Optional[Dict[str, Any]]
    active_intents: List[Dict[str, Any]]
    timestamp: str


@app.get("/api/v1/intent/{user_id}", response_model=UserIntentResponse)
async def get_user_intent(user_id: str):
    logger.info(f"Getting intent for user {user_id}")
    
    primary = intent_service.get_primary_intent(user_id)
    active = intent_service.get_active_intents(user_id)
    
    def intent_to_dict(intent):
        if intent is None:
            return None
        return {
            "intent_type": intent.intent_type.value,
            "confidence": intent.confidence,
            "weighted_score": intent.get_weighted_score(),
            "detected_at": intent.detected_at.isoformat(),
            "context": intent.context,
            "supporting_entities": intent.supporting_entities
        }
    
    return UserIntentResponse(
        user_id=user_id,
        primary_intent=intent_to_dict(primary),
        active_intents=[intent_to_dict(i) for i in active],
        timestamp=datetime.now().isoformat()
    )


class RecommendationResponse(BaseModel):
    user_id: str
    recommendations: List[Dict[str, Any]]
    count: int
    timestamp: str


@app.get("/api/v1/recommend/{user_id}", response_model=RecommendationResponse)
async def get_recommendations(
    user_id: str,
    top_k: int = Query(20, ge=1, le=100, description="推荐数量"),
    item_type: Optional[str] = Query(None, description="内容类型过滤: news, course, movie, service"),
    use_offline: bool = Query(False, description="是否使用离线引擎")
):
    logger.info(f"Getting recommendations for user {user_id}")
    
    if use_offline and offline_engine.is_loaded:
        recs = offline_engine.recommend(user_id, top_k, item_type)
    else:
        context = {"item_type": item_type} if item_type else None
        recs = recommender.recommend(user_id, top_k, context)
    
    recs_list = [
        {
            "id": r.id,
            "item_id": r.item_id,
            "item_type": r.item_type,
            "title": r.title,
            "image_url": r.image_url,
            "score": r.score,
            "rank": r.rank,
            "reason": r.reason,
            "explanation": r.explanation,
            "kg_context": r.kg_context
        }
        for r in recs
    ]
    
    return RecommendationResponse(
        user_id=user_id,
        recommendations=recs_list,
        count=len(recs_list),
        timestamp=datetime.now().isoformat()
    )


class KGEntityResponse(BaseModel):
    entity: Dict[str, Any]
    relations: List[Dict[str, Any]]


@app.get("/api/v1/kg/entity/{entity_id}", response_model=KGEntityResponse)
async def get_kg_entity(entity_id: str):
    logger.info(f"Getting KG entity: {entity_id}")
    
    entity = kg_service.get_entity(entity_id)
    if entity is None:
        raise HTTPException(status_code=404, detail=f"Entity {entity_id} not found")
    
    entity_dict = {
        "id": entity.id,
        "name": entity.name,
        "entity_type": entity.entity_type,
        "description": entity.description,
        "aliases": entity.aliases,
        "categories": entity.categories,
        "properties": entity.properties,
        "popularity": entity.popularity
    }
    
    reachable = kg_service.get_reachable_entities(entity_id, max_hop=1)
    relations_list = []
    for obj_id, (path, score) in reachable.items():
        obj_entity = kg_service.get_entity(obj_id)
        relations_list.append({
            "object_id": obj_id,
            "object_name": obj_entity.name if obj_entity else None,
            "path": path,
            "score": score
        })
    
    return KGEntityResponse(
        entity=entity_dict,
        relations=relations_list
    )


class KGSearchResponse(BaseModel):
    query: str
    entities: List[Dict[str, Any]]
    count: int


@app.get("/api/v1/kg/search", response_model=KGSearchResponse)
async def search_kg(
    query: str = Query(..., description="搜索查询"),
    entity_type: Optional[str] = Query(None, description="实体类型过滤"),
    limit: int = Query(20, ge=1, le=100, description="返回数量限制")
):
    logger.info(f"Searching KG for: {query}")
    
    entities = kg_service.search_entities(query, entity_type, limit)
    
    entities_list = [
        {
            "id": e.id,
            "name": e.name,
            "entity_type": e.entity_type,
            "description": e.description,
            "popularity": e.popularity
        }
        for e in entities
    ]
    
    return KGSearchResponse(
        query=query,
        entities=entities_list,
        count=len(entities_list)
    )


class KGReasoningResponse(BaseModel):
    subject_id: str
    predicate: Optional[str]
    results: List[Dict[str, Any]]
    count: int


@app.get("/api/v1/kg/reasoning", response_model=KGReasoningResponse)
async def kg_reasoning(
    subject_id: str = Query(..., description="起始实体ID"),
    predicate: Optional[str] = Query(None, description="关系类型过滤"),
    threshold: float = Query(0.6, ge=0.0, le=1.0, description="置信度阈值")
):
    logger.info(f"KG reasoning from {subject_id}")
    
    results = kg_service.reason(subject_id, predicate, threshold)
    
    return KGReasoningResponse(
        subject_id=subject_id,
        predicate=predicate,
        results=results,
        count=len(results)
    )


class OfflineEngineStatus(BaseModel):
    is_loaded: bool
    model_path: str
    user_count: int
    item_count: int
    model_size_mb: float


@app.get("/api/v1/offline/status", response_model=OfflineEngineStatus)
async def get_offline_engine_status():
    return OfflineEngineStatus(
        is_loaded=offline_engine.is_loaded,
        model_path=offline_engine.model_path,
        user_count=len(offline_engine.user_embeddings),
        item_count=len(offline_engine.item_embeddings),
        model_size_mb=0.0
    )


@app.post("/api/v1/offline/load")
async def load_offline_model():
    logger.info("Loading offline model")
    
    success = offline_engine.load_model()
    
    if success:
        return {"status": "success", "message": "Offline model loaded successfully"}
    else:
        raise HTTPException(status_code=500, detail="Failed to load offline model")


@app.post("/api/v1/offline/update-profile")
async def update_offline_profile(
    user_id: str,
    interactions: List[Dict[str, Any]]
):
    logger.info(f"Updating offline profile for user {user_id}")
    
    success = offline_engine.update_user_profile(user_id, interactions)
    
    if success:
        return {"status": "success", "message": "Profile updated"}
    else:
        raise HTTPException(status_code=500, detail="Failed to update profile")


if __name__ == "__main__":
    import uvicorn
    logger.info(f"Starting ML Service on {settings.HOST}:{settings.PORT}")
    uvicorn.run(app, host=settings.HOST, port=settings.PORT)
