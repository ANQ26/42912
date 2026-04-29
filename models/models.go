package models

import (
	"time"

	"github.com/google/uuid"
	"gorm.io/gorm"
)

type User struct {
	ID          string         `gorm:"primaryKey;type:varchar(36)" json:"id"`
	Username    string         `gorm:"uniqueIndex;type:varchar(50);not null" json:"username"`
	Email       string         `gorm:"uniqueIndex;type:varchar(100)" json:"email,omitempty"`
	Phone       string         `gorm:"uniqueIndex;type:varchar(20)" json:"phone,omitempty"`
	AvatarURL   string         `gorm:"type:varchar(255)" json:"avatar_url,omitempty"`
	Status      int            `gorm:"default:1" json:"status"`
	CreatedAt   time.Time      `json:"created_at"`
	UpdatedAt   time.Time      `json:"updated_at"`
	DeletedAt   gorm.DeletedAt `gorm:"index" json:"-"`
}

func (u *User) BeforeCreate(tx *gorm.DB) error {
	if u.ID == "" {
		u.ID = uuid.New().String()
	}
	return nil
}

type UserProfile struct {
	ID                 string         `gorm:"primaryKey;type:varchar(36)" json:"id"`
	UserID             string         `gorm:"uniqueIndex;type:varchar(36);not null" json:"user_id"`
	AgeGroup           string         `gorm:"type:varchar(20)" json:"age_group,omitempty"`
	Gender             string         `gorm:"type:varchar(10)" json:"gender,omitempty"`
	Location           string         `gorm:"type:varchar(100)" json:"location,omitempty"`
	Occupation         string         `gorm:"type:varchar(100)" json:"occupation,omitempty"`
	EducationLevel     string         `gorm:"type:varchar(50)" json:"education_level,omitempty"`
	IncomeLevel        string         `gorm:"type:varchar(50)" json:"income_level,omitempty"`
	RelationshipStatus string        `gorm:"type:varchar(20)" json:"relationship_status,omitempty"`
	Devices            string         `gorm:"type:text" json:"devices,omitempty"`
	AppVersion         string         `gorm:"type:varchar(20)" json:"app_version,omitempty"`
	TotalSessions      int64          `gorm:"default:0" json:"total_sessions"`
	TotalTimeSpent     int64          `gorm:"default:0" json:"total_time_spent"`
	AvgSessionDuration float64       `gorm:"default:0" json:"avg_session_duration"`
	LastActiveAt       *time.Time     `json:"last_active_at,omitempty"`
	ProfileUpdatedAt   *time.Time     `json:"profile_updated_at,omitempty"`
	CreatedAt          time.Time      `json:"created_at"`
	UpdatedAt          time.Time      `json:"updated_at"`
}

func (up *UserProfile) BeforeCreate(tx *gorm.DB) error {
	if up.ID == "" {
		up.ID = uuid.New().String()
	}
	return nil
}

type UserInterest struct {
	ID              string         `gorm:"primaryKey;type:varchar(36)" json:"id"`
	UserID          string         `gorm:"index;type:varchar(36);not null" json:"user_id"`
	Category        string         `gorm:"type:varchar(50);not null" json:"category"`
	SubCategory     string         `gorm:"type:varchar(100)" json:"sub_category,omitempty"`
	EntityID        string         `gorm:"type:varchar(36)" json:"entity_id,omitempty"`
	EntityType      string         `gorm:"type:varchar(50)" json:"entity_type,omitempty"`
	Score           float64        `gorm:"not null" json:"score"`
	Confidence      float64        `gorm:"default:0.5" json:"confidence"`
	ClickCount      int64          `gorm:"default:0" json:"click_count"`
	ViewCount       int64          `gorm:"default:0" json:"view_count"`
	TimeSpent       int64          `gorm:"default:0" json:"time_spent"`
	ShareCount      int64          `gorm:"default:0" json:"share_count"`
	FirstOccurredAt time.Time      `json:"first_occurred_at"`
	LastOccurredAt  time.Time      `json:"last_occurred_at"`
	DecayRate       float64        `gorm:"default:0.05" json:"decay_rate"`
	IsLongTerm      bool           `gorm:"default:false" json:"is_long_term"`
	CreatedAt       time.Time      `json:"created_at"`
	UpdatedAt       time.Time      `json:"updated_at"`
}

func (ui *UserInterest) BeforeCreate(tx *gorm.DB) error {
	if ui.ID == "" {
		ui.ID = uuid.New().String()
	}
	return nil
}

type BehaviorLog struct {
	ID             string         `gorm:"primaryKey;type:varchar(36)" json:"id"`
	UserID         string         `gorm:"index;type:varchar(36);not null" json:"user_id"`
	SessionID      string         `gorm:"index;type:varchar(36)" json:"session_id,omitempty"`
	Action         string         `gorm:"type:varchar(50);not null;index" json:"action"`
	ActionType     string         `gorm:"type:varchar(50)" json:"action_type,omitempty"`
	Category       string         `gorm:"type:varchar(50)" json:"category,omitempty"`
	ItemID         string         `gorm:"type:varchar(36)" json:"item_id,omitempty"`
	ItemType       string         `gorm:"type:varchar(50)" json:"item_type,omitempty"`
	ItemTitle      string         `gorm:"type:varchar(255)" json:"item_title,omitempty"`
	ItemCategories string         `gorm:"type:varchar(255)" json:"item_categories,omitempty"`
	TimeSpent      int64          `gorm:"default:0" json:"time_spent"`
	ScrollDepth    float64        `gorm:"default:0" json:"scroll_depth"`
	Source         string         `gorm:"type:varchar(50)" json:"source,omitempty"`
	Referrer       string         `gorm:"type:varchar(255)" json:"referrer,omitempty"`
	PageURL        string         `gorm:"type:varchar(255)" json:"page_url,omitempty"`
	Device         string         `gorm:"type:varchar(100)" json:"device,omitempty"`
	OS             string         `gorm:"type:varchar(50)" json:"os,omitempty"`
	Browser        string         `gorm:"type:varchar(50)" json:"browser,omitempty"`
	IP             string         `gorm:"type:varchar(50)" json:"ip,omitempty"`
	Location       string         `gorm:"type:varchar(100)" json:"location,omitempty"`
	Metadata       string         `gorm:"type:text" json:"metadata,omitempty"`
	KGEntities     string         `gorm:"type:text" json:"kg_entities,omitempty"`
	CreatedAt      time.Time      `json:"created_at"`
}

func (bl *BehaviorLog) BeforeCreate(tx *gorm.DB) error {
	if bl.ID == "" {
		bl.ID = uuid.New().String()
	}
	return nil
}

type Session struct {
	ID           string         `gorm:"primaryKey;type:varchar(36)" json:"id"`
	UserID       string         `gorm:"index;type:varchar(36);not null" json:"user_id"`
	StartTime    time.Time      `json:"start_time"`
	EndTime      *time.Time     `json:"end_time,omitempty"`
	Duration     int64          `gorm:"default:0" json:"duration"`
	PageCount    int            `gorm:"default:0" json:"page_count"`
	ActionCount  int            `gorm:"default:0" json:"action_count"`
	Device       string         `gorm:"type:varchar(100)" json:"device,omitempty"`
	OS           string         `gorm:"type:varchar(50)" json:"os,omitempty"`
	Browser      string         `gorm:"type:varchar(50)" json:"browser,omitempty"`
	IP           string         `gorm:"type:varchar(50)" json:"ip,omitempty"`
	Location     string         `gorm:"type:varchar(100)" json:"location,omitempty"`
	EntryPage    string         `gorm:"type:varchar(255)" json:"entry_page,omitempty"`
	ExitPage     string         `gorm:"type:varchar(255)" json:"exit_page,omitempty"`
	IsActive     bool           `gorm:"default:true" json:"is_active"`
	CreatedAt    time.Time      `json:"created_at"`
	UpdatedAt    time.Time      `json:"updated_at"`
}

func (s *Session) BeforeCreate(tx *gorm.DB) error {
	if s.ID == "" {
		s.ID = uuid.New().String()
	}
	return nil
}

type Recommendation struct {
	ID             string         `gorm:"primaryKey;type:varchar(36)" json:"id"`
	UserID         string         `gorm:"index;type:varchar(36);not null" json:"user_id"`
	ItemID         string         `gorm:"index;type:varchar(36);not null" json:"item_id"`
	ItemType       string         `gorm:"type:varchar(50);not null" json:"item_type"`
	ItemTitle      string         `gorm:"type:varchar(255)" json:"item_title,omitempty"`
	ItemImageURL   string         `gorm:"type:varchar(255)" json:"item_image_url,omitempty"`
	Score          float64        `gorm:"not null" json:"score"`
	Rank           int            `json:"rank"`
	Reason         string         `gorm:"type:text" json:"reason,omitempty"`
	Explanation    string         `gorm:"type:text" json:"explanation,omitempty"`
	KGContext      string         `gorm:"type:text" json:"kg_context,omitempty"`
	ImpressionID   string         `gorm:"type:varchar(36)" json:"impression_id,omitempty"`
	IsClicked      bool           `gorm:"default:false" json:"is_clicked"`
	ClickTime      *time.Time     `json:"click_time,omitempty"`
	TimeSpent      int64          `gorm:"default:0" json:"time_spent"`
	RecommendationType string     `gorm:"type:varchar(50)" json:"recommendation_type,omitempty"`
	ModelVersion   string         `gorm:"type:varchar(50)" json:"model_version,omitempty"`
	CreatedAt      time.Time      `json:"created_at"`
	ExpiresAt      time.Time      `json:"expires_at"`
}

func (r *Recommendation) BeforeCreate(tx *gorm.DB) error {
	if r.ID == "" {
		r.ID = uuid.New().String()
	}
	return nil
}

type KGEntity struct {
	ID          string         `gorm:"primaryKey;type:varchar(36)" json:"id"`
	ExternalID  string         `gorm:"index;type:varchar(100)" json:"external_id,omitempty"`
	Name        string         `gorm:"type:varchar(255);not null" json:"name"`
	NameCN      string         `gorm:"type:varchar(255)" json:"name_cn,omitempty"`
	EntityType  string         `gorm:"index;type:varchar(50);not null" json:"entity_type"`
	Description string         `gorm:"type:text" json:"description,omitempty"`
	Aliases     string         `gorm:"type:text" json:"aliases,omitempty"`
	Categories  string         `gorm:"type:text" json:"categories,omitempty"`
	Tags        string         `gorm:"type:text" json:"tags,omitempty"`
	Properties  string         `gorm:"type:text" json:"properties,omitempty"`
	Embedding   string         `gorm:"type:text" json:"embedding,omitempty"`
	Popularity  float64        `gorm:"default:0" json:"popularity"`
	Source      string         `gorm:"type:varchar(50)" json:"source,omitempty"`
	IsActive    bool           `gorm:"default:true" json:"is_active"`
	CreatedAt   time.Time      `json:"created_at"`
	UpdatedAt   time.Time      `json:"updated_at"`
}

func (ke *KGEntity) BeforeCreate(tx *gorm.DB) error {
	if ke.ID == "" {
		ke.ID = uuid.New().String()
	}
	return nil
}

type KGRelation struct {
	ID          string         `gorm:"primaryKey;type:varchar(36)" json:"id"`
	SubjectID   string         `gorm:"index;type:varchar(36);not null" json:"subject_id"`
	ObjectID    string         `gorm:"index;type:varchar(36);not null" json:"object_id"`
	Predicate   string         `gorm:"type:varchar(100);not null" json:"predicate"`
	PredicateCN string         `gorm:"type:varchar(100)" json:"predicate_cn,omitempty"`
	Weight      float64        `gorm:"default:1.0" json:"weight"`
	Source      string         `gorm:"type:varchar(50)" json:"source,omitempty"`
	Evidence    string         `gorm:"type:text" json:"evidence,omitempty"`
	IsActive    bool           `gorm:"default:true" json:"is_active"`
	CreatedAt   time.Time      `json:"created_at"`
	UpdatedAt   time.Time      `json:"updated_at"`
}

func (kr *KGRelation) BeforeCreate(tx *gorm.DB) error {
	if kr.ID == "" {
		kr.ID = uuid.New().String()
	}
	return nil
}
