"""
API Request/Response Models
Pydantic schemas for FastAPI endpoints
"""
from pydantic import BaseModel, Field, field_validator
from typing import List, Optional, Dict, Any
from datetime import datetime


# ============================================================================
# REQUEST MODELS
# ============================================================================

class SearchRequest(BaseModel):
    """Request model for POST /api/search"""

    query: str = Field(
        ...,
        min_length=3,
        max_length=200,
        description="Search query (e.g., 'laptop for programming')",
        examples=["laptop for gaming under $1500"]
    )

    user_profile: Dict[str, Any] = Field(
        ...,
        description="User's financial profile"
    )

    max_results: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum number of recommendations"
    )

    include_alternatives: bool = Field(
        default=True,
        description="Include alternative financing paths if needed"
    )

    @field_validator('user_profile')
    @classmethod
    def validate_user_profile(cls, v):
        """Validate user profile has required fields"""
        required = ['user_id', 'monthly_income', 'credit_score']
        missing = [f for f in required if f not in v]
        if missing:
            raise ValueError(f"Missing required fields: {missing}")
        return v


class RecommendRequest(BaseModel):
    """Request model for POST /api/recommend (direct recommendations)"""

    user_id: str = Field(..., description="User identifier")

    category: Optional[str] = Field(
        None,
        description="Filter by product category"
    )

    max_price: Optional[float] = Field(
        None,
        gt=0,
        description="Maximum price filter"
    )

    top_k: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Number of recommendations"
    )


# ============================================================================
# RESPONSE MODELS
# ============================================================================

class ProductResponse(BaseModel):
    """Product information in API response"""

    product_id: str
    name: str
    description: Optional[str] = ""
    price: float
    category: str
    brand: str
    rating: float
    num_reviews: int
    in_stock: Optional[bool] = True
    image_url: Optional[str] = None
    financing_available: Optional[bool] = False


class AffordabilityResponse(BaseModel):
    """Affordability analysis in API response"""

    can_afford_cash: bool
    can_afford_financing: bool
    risk_level: str
    recommendation: str

    cash_analysis: Optional[Dict[str, Any]] = None
    financing_paths: Optional[List[Dict[str, Any]]] = None


class ExplanationResponse(BaseModel):
    """Explanation details in API response"""

    text: str
    trust: float = Field(..., ge=0.0, le=1.0)
    verified: bool
    violations: List[str]
    used_llm: bool
    type: str


class RecommendationResponse(BaseModel):
    """Single recommendation in API response"""

    rank: int
    product: ProductResponse
    affordability: AffordabilityResponse
    explanation: ExplanationResponse

    scores: Dict[str, float] = Field(
        default_factory=dict,
        description="Scoring breakdown (thompson, collaborative, etc.)"
    )

    final_score: float = Field(..., ge=0.0, le=100.0)


class SearchResponse(BaseModel):
    """
    Response model for POST /api/search

    Metadata includes routing information:
    - cache_hit: bool - Whether response was served from cache (FAST path)
    - complexity_level: str - "FAST" | "SMART" | "DEEP" routing decision
    - complexity_score: float - Complexity score (0.0-1.0+)
    - routing_reasoning: str - Explanation of routing decision
    - execution_time_ms: int - Total request time
    - agent_timings: Dict - Per-agent execution times
    """

    query: str
    user_id: str

    recommendations: List[RecommendationResponse]

    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Execution metadata (timings, counts, routing info)"
    )

    errors: List[str] = Field(default_factory=list)

    timestamp: datetime = Field(default_factory=datetime.now)


class HealthResponse(BaseModel):
    """Response model for GET /api/health"""

    status: str = Field(..., description="overall | degraded | down")

    services: Dict[str, str] = Field(
        default_factory=dict,
        description="Status of each service (qdrant, redis, etc.)"
    )

    version: str
    uptime_seconds: float


class ErrorResponse(BaseModel):
    """Standard error response"""

    error: str
    detail: Optional[str] = None
    status_code: int
    timestamp: datetime = Field(default_factory=datetime.now)
