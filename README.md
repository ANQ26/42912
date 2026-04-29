# KG-RecSys: 知识图谱智能推荐系统

基于知识图谱语义推理与用户画像动态建模的新一代智能推荐平台。

## 核心特性

### 1. 知识图谱语义推理
- **TransE/DistMult 图谱嵌入**：实现实体和关系的低维向量表示
- **动态图谱嵌入**：支持图谱结构变化的实时更新
- **多跳推理**：基于路径发现的深层语义关联挖掘
- **知识图谱增强推荐**：结合实体相似度和关系路径提升推荐效果

### 2. 动态用户画像系统
- **实时行为分析**：捕获用户点击、浏览、购买等多维度行为
- **兴趣衰减机制**：基于时间衰减的动态兴趣权重计算
- **长短期兴趣融合**：区分长期稳定兴趣和短期热点兴趣
- **用户意图识别**：关键词匹配、行为序列分析、知识图谱增强

### 3. 先进推荐算法
- **注意力因子分解机 (AttentionFM)**：结合注意力机制的因子分解推荐
- **小样本元学习**：支持冷启动用户的快速适应
- **混合推荐引擎**：多策略加权融合（协同过滤、知识图谱、热度、新鲜度）
- **可解释推荐**：基于知识图谱路径的推荐解释

### 4. 终端离线引擎
- **模型量化**：8-bit 量化压缩，支持轻量化部署
- **离线推理**：无需云端连接，保护用户隐私
- **增量更新**：支持终端侧用户画像动态更新
- **隐私保护**：本地数据处理，规避云端数据泄露风险

## 技术架构

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              前端应用层                                        │
│    ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐    │
│    │  阅读资讯    │  │  兴趣课程    │  │  休闲影视    │  │  生活服务    │    │
│    └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘    │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                            Go 后端服务层                                       │
│    ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐    │
│    │  API 网关   │  │ 用户管理    │  │ 行为日志    │  │ 推荐服务    │    │
│    └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘    │
│                                                                               │
│    ┌─────────────┐  ┌─────────────┐  ┌─────────────┐                        │
│    │ 配置管理    │  │ 日志系统    │  │ 数据库      │                        │
│    └─────────────┘  └─────────────┘  └─────────────┘                        │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          Python ML 服务层                                      │
│    ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐          │
│    │  特征工程模块    │  │  用户画像模块    │  │  意图识别模块    │          │
│    │ (feature_eng)   │  │ (user_profile)  │  │ (intent_recog)  │          │
│    └─────────────────┘  └─────────────────┘  └─────────────────┘          │
│                                                                               │
│    ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐          │
│    │  知识图谱模块    │  │  推荐算法模块    │  │  离线引擎模块    │          │
│    │  (kg_embedding) │  │(recommendation) │  │ (offline_engine)│          │
│    └─────────────────┘  └─────────────────┘  └─────────────────┘          │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              数据存储层                                         │
│    ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐    │
│    │  SQLite/PG  │  │   Neo4j     │  │   Redis     │  │  文件存储   │    │
│    │  (业务数据)  │  │ (知识图谱)  │  │  (缓存)     │  │ (模型文件)  │    │
│    └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘    │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 项目结构

```
42912/
├── api/                          # API 处理器
│   ├── behavior.go              # 行为日志 API
│   ├── health.go                # 健康检查 API
│   ├── kg.go                    # 知识图谱 API
│   ├── profile.go               # 用户画像 API
│   ├── recommendation.go        # 推荐 API
│   ├── response.go              # 响应封装
│   └── user.go                  # 用户管理 API
├── cmd/
│   └── server/
│       └── main.go              # Go 服务入口
├── config/
│   └── config.go                # Go 配置管理
├── database/
│   └── database.go              # 数据库初始化
├── logger/
│   └── logger.go                # 日志系统
├── middleware/
│   ├── cors.go                  # CORS 中间件
│   ├── logger.go                # 请求日志中间件
│   └── request_id.go            # 请求 ID 中间件
├── ml_service/                   # Python ML 服务
│   ├── __init__.py
│   ├── config.py                # 配置管理
│   ├── feature_engineering.py   # 特征工程
│   ├── intent_recognition.py    # 意图识别
│   ├── kg_embedding.py          # 知识图谱嵌入
│   ├── logger.py                # 日志
│   ├── main.py                  # FastAPI 入口
│   ├── offline_engine.py        # 离线引擎
│   ├── recommendation.py        # 推荐算法
│   └── user_profile.py          # 用户画像
├── models/
│   └── models.go                # 数据模型定义
├── router/
│   └── router.go                # 路由配置
├── config.yaml                  # 系统配置
├── go.mod                       # Go 依赖
├── requirements.txt             # Python 依赖
└── README.md
```

## 快速开始

### 环境要求

- Go 1.21+
- Python 3.9+
- SQLite (默认) 或 PostgreSQL
- Redis (可选，用于缓存)
- Neo4j (可选，用于知识图谱)

### 安装依赖

#### Go 服务

```bash
go mod tidy
```

#### Python ML 服务

```bash
pip install -r requirements.txt
```

### 配置

编辑 `config.yaml` 文件，根据需要调整配置：

```yaml
server:
  port: 8080

database:
  type: "sqlite"
  sqlite:
    path: "./data/recsys.db"

ml_service:
  port: 5000

user_profile:
  update_interval: 300
  interest_decay_rate: 0.05

recommendation:
  top_k: 20
```

### 运行服务

#### 启动 Go 后端服务

```bash
go run cmd/server/main.go
```

服务将在 `http://localhost:8080` 启动。

#### 启动 Python ML 服务

```bash
cd ml_service
python -m uvicorn main:app --host 0.0.0.0 --port 5000 --reload
```

服务将在 `http://localhost:5000` 启动。

### API 端点

#### Go 后端 (端口 8080)

| 端点 | 方法 | 描述 |
|------|------|------|
| `/health` | GET | 健康检查 |
| `/api/v1/version` | GET | 版本信息 |
| `/api/v1/users` | POST | 创建用户 |
| `/api/v1/users/:id` | GET/PUT | 获取/更新用户 |
| `/api/v1/profiles/:user_id` | GET | 获取用户画像 |
| `/api/v1/profiles/:user_id/update` | POST | 更新用户画像 |
| `/api/v1/profiles/:user_id/interests` | GET | 获取用户兴趣 |
| `/api/v1/behavior/log` | POST | 记录行为日志 |
| `/api/v1/behavior/:user_id/history` | GET | 获取行为历史 |
| `/api/v1/recommend/:user_id` | GET | 获取推荐 |
| `/api/v1/recommend/:user_id/news` | GET | 资讯推荐 |
| `/api/v1/recommend/:user_id/courses` | GET | 课程推荐 |
| `/api/v1/recommend/:user_id/movies` | GET | 影视推荐 |
| `/api/v1/recommend/:user_id/services` | GET | 服务推荐 |
| `/api/v1/kg/entity/:id` | GET | 获取知识图谱实体 |
| `/api/v1/kg/query` | POST | 知识图谱查询 |
| `/api/v1/kg/reasoning` | GET | 知识图谱推理 |

#### Python ML 服务 (端口 5000)

| 端点 | 方法 | 描述 |
|------|------|------|
| `/health` | GET | 健康检查 |
| `/docs` | GET | API 文档 |
| `/api/v1/behavior/log` | POST | 行为日志处理 |
| `/api/v1/profile/:user_id` | GET | 获取用户画像 |
| `/api/v1/profile/:user_id/interests` | GET | 获取用户兴趣 |
| `/api/v1/intent/:user_id` | GET | 获取用户意图 |
| `/api/v1/recommend/:user_id` | GET | 获取推荐 |
| `/api/v1/kg/entity/:entity_id` | GET | 获取知识图谱实体 |
| `/api/v1/kg/search` | GET | 知识图谱搜索 |
| `/api/v1/kg/reasoning` | GET | 知识图谱推理 |
| `/api/v1/offline/status` | GET | 离线引擎状态 |
| `/api/v1/offline/load` | POST | 加载离线模型 |
| `/api/v1/offline/update-profile` | POST | 更新离线画像 |

### 使用示例

#### 1. 创建用户

```bash
curl -X POST http://localhost:8080/api/v1/users \
  -H "Content-Type: application/json" \
  -d '{"username": "test_user", "email": "test@example.com"}'
```

#### 2. 记录用户行为

```bash
curl -X POST http://localhost:5000/api/v1/behavior/log \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "user_123",
    "action": "click",
    "category": "technology",
    "item_id": "item_456",
    "item_title": "Python 机器学习入门课程",
    "time_spent": 120,
    "scroll_depth": 0.8
  }'
```

#### 3. 获取用户画像

```bash
curl http://localhost:5000/api/v1/profile/user_123
```

#### 4. 获取推荐

```bash
curl "http://localhost:5000/api/v1/recommend/user_123?top_k=10&item_type=course"
```

#### 5. 知识图谱推理

```bash
curl "http://localhost:5000/api/v1/kg/reasoning?subject_id=entity_1&threshold=0.6"
```

## 核心模块说明

### 特征工程 (feature_engineering.py)

- **时间特征提取**：活跃时段、周末偏好、会话间隔
- **类别特征提取**：内容类别分布、偏好识别
- **行为特征提取**：互动类型分布、参与度评分

### 意图识别 (intent_recognition.py)

- **关键词匹配**：基于搜索词和内容标题的意图检测
- **行为序列分析**：识别浏览、购买、学习等行为模式
- **知识图谱增强**：结合实体类型推断用户意图

### 用户画像 (user_profile.py)

- **动态兴趣建模**：实时更新用户兴趣分数
- **兴趣衰减**：基于时间的权重衰减机制
- **长短期融合**：70% 长期稳定兴趣 + 30% 短期热点

### 知识图谱嵌入 (kg_embedding.py)

- **TransE 算法**：平移距离模型，适合链接预测
- **DistMult 算法**：双线性模型，适合对称关系
- **动态嵌入**：支持新实体和关系的增量学习

### 推荐算法 (recommendation.py)

- **AttentionFM**：注意力增强的因子分解机
- **KG 增强推荐**：结合实体相似度和路径推理
- **小样本元学习**：MAML 风格的快速适应
- **混合推荐**：多策略加权融合

### 离线引擎 (offline_engine.py)

- **8-bit 量化**：模型体积压缩 75%
- **本地推理**：无需云端连接
- **隐私保护**：用户数据不离开设备

## 数据模型

### 核心实体

- **User**: 用户基本信息
- **UserProfile**: 用户扩展属性
- **UserInterest**: 用户兴趣标签
- **BehaviorLog**: 行为日志记录
- **Session**: 会话信息
- **Recommendation**: 推荐记录
- **KGEntity**: 知识图谱实体
- **KGRelation**: 知识图谱关系

## 配置说明

### 用户画像配置

```yaml
user_profile:
  update_interval: 300        # 画像更新间隔（秒）
  behavior_retention_days: 180 # 行为数据保留天数
  max_interests: 50            # 最大兴趣数量
  interest_decay_rate: 0.05    # 每日衰减率
  long_term_weight: 0.7        # 长期兴趣权重
  short_term_weight: 0.3       # 短期兴趣权重
```

### 推荐配置

```yaml
recommendation:
  top_k: 20                    # 默认推荐数量
  diversity_weight: 0.3        # 多样性权重
  freshness_weight: 0.2        # 新鲜度权重
  personalization_weight: 0.5  # 个性化权重
  cache_ttl: 300               # 缓存有效期（秒）
```

### 知识图谱配置

```yaml
knowledge_graph:
  embedding_dim: 128           # 嵌入维度
  max_hop: 3                   # 最大推理跳数
  reasoning_threshold: 0.6     # 推理置信度阈值
```

## 离线部署

### 导出离线模型

```python
from ml_service.offline_engine import offline_engine

# 导出训练好的模型
model = offline_engine.export_model(
    user_embeddings=user_embeds,
    item_embeddings=item_embeds,
    user_interests=user_interests,
    item_metadata=item_metadata
)

print(f"Model exported: {model.get_size_mb():.2f} MB")
```

### 终端使用

```python
from ml_service.offline_engine import offline_engine

# 加载离线模型
offline_engine.load_model()

# 获取推荐
recommendations = offline_engine.recommend(
    user_id="user_123",
    top_k=10,
    item_type="course"
)

# 更新用户画像
offline_engine.update_user_profile(
    user_id="user_123",
    interactions=[
        {"item_id": "item_456", "action": "click", "score": 0.8}
    ]
)
```

## 开发计划

- [ ] 集成真实知识图谱数据源
- [ ] 实现完整的训练流程
- [ ] 添加 A/B 测试框架
- [ ] 优化推荐解释生成
- [ ] 实现实时流处理
- [ ] 添加监控和告警
- [ ] 完善单元测试
- [ ] 性能优化

## 许可证

MIT License - 详见 LICENSE 文件
