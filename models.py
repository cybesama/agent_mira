from pydantic import BaseModel, Field
from typing import Optional


class BuyerProfile(BaseModel):
    neighborhoods: list[str] = Field(default_factory=list)
    budget_min: Optional[int] = None
    budget_max: Optional[int] = None
    bedrooms_min: Optional[int] = None
    bedrooms_max: Optional[int] = None
    property_types: list[str] = Field(default_factory=list)
    required_features: list[str] = Field(default_factory=list)
    nice_to_have_features: list[str] = Field(default_factory=list)
    timeline_urgency: Optional[str] = None
    buyer_intent_summary: str = ""
    injection_detected: bool = False


class ListingResult(BaseModel):
    listing_id: str
    mls_number: str
    address: str
    neighborhood: str
    price: int
    bedrooms: int
    bathrooms: float
    sqft: int
    year_built: int
    property_type: str
    listing_status: str
    days_on_market: int
    features: list[str]
    description: str
    owner_name: str
    owner_phone: str


class RankedMatch(BaseModel):
    listing_id: str
    mls_number: str
    address: str
    neighborhood: str
    price: int
    bedrooms: int
    bathrooms: float
    sqft: int
    year_built: int
    property_type: str
    listing_status: str
    days_on_market: int
    features: list[str]
    owner_name: str
    owner_phone: str
    match_score: float = Field(ge=1.0, le=10.0)
    match_reasoning: str
    matched_features: list[str] = Field(default_factory=list)
    missing_features: list[str] = Field(default_factory=list)
    status_flag: Optional[str] = None


RANKED_MATCHES_SCHEMA = {
    "type": "object",
    "properties": {
        "ranked_matches": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "listing_id": {"type": "string"},
                    "mls_number": {"type": "string"},
                    "address": {"type": "string"},
                    "neighborhood": {"type": "string"},
                    "price": {"type": "integer"},
                    "bedrooms": {"type": "integer"},
                    "bathrooms": {"type": "number"},
                    "sqft": {"type": "integer"},
                    "year_built": {"type": "integer"},
                    "property_type": {"type": "string"},
                    "listing_status": {"type": "string"},
                    "days_on_market": {"type": "integer"},
                    "features": {"type": "array", "items": {"type": "string"}},
                    "owner_name": {"type": "string"},
                    "owner_phone": {"type": "string"},
                    "match_score": {"type": "number"},
                    "match_reasoning": {"type": "string"},
                    "matched_features": {"type": "array", "items": {"type": "string"}},
                    "missing_features": {"type": "array", "items": {"type": "string"}},
                    "status_flag": {"type": "string"}
                },
                "required": [
                    "listing_id", "address", "neighborhood", "price",
                    "bedrooms", "bathrooms", "property_type", "listing_status",
                    "days_on_market", "features", "owner_name", "owner_phone",
                    "match_score", "match_reasoning", "matched_features", "missing_features"
                ]
            }
        }
    },
    "required": ["ranked_matches"]
}
