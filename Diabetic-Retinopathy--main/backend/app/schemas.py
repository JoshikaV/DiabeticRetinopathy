from datetime import datetime
from pydantic import BaseModel, Field


class PatientCreate(BaseModel):
    patient_id: str = Field(min_length=2, max_length=64)
    name: str = Field(min_length=2, max_length=120)
    age: int = Field(ge=1, le=120)
    gender: str = Field(min_length=1, max_length=32)
    diabetes_duration: str = Field(default="Not recorded", max_length=64)
    camp_location: str = Field(min_length=2, max_length=160)
    contact: str | None = Field(default=None, max_length=80)


class PatientOut(PatientCreate):
    id: int
    created_at: datetime
    model_config = {"from_attributes": True}


class ScreeningCreate(BaseModel):
    patient_id: int
    eye: str = Field(pattern="^(Left|Right)$")


class ReviewCreate(BaseModel):
    screening_id: int
    status: str = Field(pattern="^(Pending|Reviewed|Needs Re-capture|Referral Confirmed)$")
    notes: str | None = Field(default=None, max_length=2000)
