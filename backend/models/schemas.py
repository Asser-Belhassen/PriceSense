"""
Pydantic schemas for PriceSense
"""
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any


class UserProfile(BaseModel):
    """User financial profile"""
    user_id: str = "guest"
    monthly_income: float = 0.0
    monthly_expenses: Optional[float] = 0.0
    savings: Optional[float] = 0.0
    current_debt: Optional[float] = 0.0
    credit_score: Optional[int] = 650
    preferences: Optional[Dict[str, Any]] = Field(default_factory=dict)


class Product(BaseModel):
    """Product schema"""
    product_id: str
    name: str
    price: float
    category: str
    brand: str
    rating: float = 0.0
    num_reviews: int = 0
    financing_available: bool = False
    cluster_id: Optional[int] = None
    description: Optional[str] = None
    image_url: Optional[str] = None
    similarity_score: Optional[float] = None
