"""Pydantic v2 request/response schemas with strict validation for academic prediction."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StudentFeaturesInput(BaseModel):
    """Input schema representing a single anonymized student enrollment record."""

    model_config = ConfigDict(extra="forbid")

    school: Literal["GP", "MS"] = Field(..., description="Student school ('GP' or 'MS')")
    sex: Literal["F", "M"] = Field(..., description="Student sex ('F' or 'M')")
    age: int = Field(..., ge=15, le=22, description="Student age in years (15-22)")
    address: Literal["U", "R"] = Field(..., description="Home address type ('U' Urban or 'R' Rural)")
    famsize: Literal["LE3", "GT3"] = Field(..., description="Family size ('LE3' <=3 or 'GT3' >3)")
    Pstatus: Literal["T", "A"] = Field(..., description="Parent cohabitation ('T' together, 'A' apart)")
    Medu: int = Field(..., ge=0, le=4, description="Mother education level (0-4)")
    Fedu: int = Field(..., ge=0, le=4, description="Father education level (0-4)")
    Mjob: Literal["teacher", "health", "services", "at_home", "other"] = Field(..., description="Mother job sector")
    Fjob: Literal["teacher", "health", "services", "at_home", "other"] = Field(..., description="Father job sector")
    reason: Literal["home", "reputation", "course", "other"] = Field(..., description="Reason to choose school")
    guardian: Literal["mother", "father", "other"] = Field(..., description="Primary guardian")
    traveltime: int = Field(..., ge=1, le=4, description="Home-to-school travel time tier (1-4)")
    studytime: int = Field(..., ge=1, le=4, description="Weekly study time tier (1-4)")
    failures: int = Field(..., ge=0, le=4, description="Number of past class failures (0-4)")
    schoolsup: Literal["yes", "no"] = Field(..., description="Extra educational school support")
    famsup: Literal["yes", "no"] = Field(..., description="Family educational support")
    paid: Literal["yes", "no"] = Field(..., description="Extra paid classes in subject")
    activities: Literal["yes", "no"] = Field(..., description="Extra-curricular activities")
    nursery: Literal["yes", "no"] = Field(..., description="Attended nursery school")
    higher: Literal["yes", "no"] = Field(..., description="Wants to pursue higher education")
    internet: Literal["yes", "no"] = Field(..., description="Internet access at home")
    romantic: Literal["yes", "no"] = Field(..., description="In a romantic relationship")
    famrel: int = Field(..., ge=1, le=5, description="Quality of family relationships (1-5)")
    freetime: int = Field(..., ge=1, le=5, description="Free time after school (1-5)")
    goout: int = Field(..., ge=1, le=5, description="Going out with friends (1-5)")
    Dalc: int = Field(..., ge=1, le=5, description="Workday alcohol consumption (1-5)")
    Walc: int = Field(..., ge=1, le=5, description="Weekend alcohol consumption (1-5)")
    health: int = Field(..., ge=1, le=5, description="Current health status (1-5)")
    absences: int = Field(..., ge=0, le=93, description="Number of school absences (0-93)")
    subject: Literal["Math", "Portuguese"] = Field(default="Math", description="Course subject")
    G1: Optional[float] = Field(default=None, ge=0.0, le=20.0, description="Period 1 grade (0-20, optional)")
    G2: Optional[float] = Field(default=None, ge=0.0, le=20.0, description="Period 2 grade (0-20, optional)")

    @model_validator(mode="after")
    def check_grade_pair(self) -> "StudentFeaturesInput":
        if (self.G1 is None) != (self.G2 is None):
            raise ValueError("Provide both G1 and G2 together, or omit both for early-intervention mode.")
        return self


class PredictionRequest(BaseModel):
    """Single-student prediction request wrapper."""

    model_config = ConfigDict(extra="forbid")

    student: StudentFeaturesInput
    mode: Optional[Literal["early", "early_fair", "trajectory"]] = Field(
        default=None,
        description="Optional model variant override ('early', 'early_fair', or 'trajectory').",
    )


class BatchPredictionRequest(BaseModel):
    """Batch prediction request wrapper."""

    model_config = ConfigDict(extra="forbid")

    students: List[StudentFeaturesInput] = Field(..., min_length=1, max_length=500)
    mode: Optional[Literal["early", "early_fair", "trajectory"]] = Field(
        default=None,
        description="Optional model variant override applied to all records in batch.",
    )


class PredictionResponse(BaseModel):
    """Structured prediction output for a single student."""

    predicted_g3: float
    predicted_grade_band: str
    at_risk_probability: float
    at_risk_flag: bool
    risk_tier: str
    model_used: str
    mode_used: str
    anonymized_group_id: str
    recommended_action: str
    inference_latency_ms: float


class BatchPredictionResponse(BaseModel):
    """Structured batch prediction response."""

    count: int
    predictions: List[PredictionResponse]


class HealthResponse(BaseModel):
    """API health status response."""

    status: str
    models_loaded: List[str]
    device: str
    details: Dict[str, Any]
