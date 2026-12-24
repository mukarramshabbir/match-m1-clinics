from typing import Dict, Optional

from fastapi import FastAPI
from pydantic import BaseModel

from app.cache import cache_delete_pattern
from app.matching import match_clinics
from app.weights import get_matching_weights, upsert_matching_weights

app = FastAPI(title="PlacidWay Clinic Matching API", version="1.0.0")


class MatchRequest(BaseModel):
    query: Optional[str] = None
    treatment: Optional[str] = None
    sub_treatment: Optional[str] = None
    city: Optional[str] = None
    country: Optional[str] = None
    language: Optional[str] = None


class WeightsUpdateRequest(BaseModel):
    profile_name: str = "default"
    treatment: float
    location: float
    content: float
    response_rate: float
    agreement: float


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/match/clinics")
def match_clinics_endpoint(payload: MatchRequest) -> Dict:
    return match_clinics(payload.model_dump())


@app.get("/v1/admin/matching/weights")
def read_weights(profile_name: str = "default") -> Dict:
    return {"profile_name": profile_name, "weights": get_matching_weights(profile_name=profile_name)}


@app.put("/v1/admin/matching/weights")
def update_weights(payload: WeightsUpdateRequest) -> Dict:
    weights = upsert_matching_weights(
        weights=payload.model_dump(exclude={"profile_name"}),
        profile_name=payload.profile_name,
    )
    cleared = cache_delete_pattern("match:*")
    return {"profile_name": payload.profile_name, "weights": weights, "cache_cleared": cleared}