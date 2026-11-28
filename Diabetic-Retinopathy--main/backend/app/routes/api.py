import json
from datetime import datetime
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy import select, func
from sqlalchemy.orm import Session
from ..config import settings
from ..database import Patient, Screening, ScreeningImage, Prediction, Referral, SpecialistReview, get_db
from ..schemas import PatientCreate, ScreeningCreate, ReviewCreate
from ..services.image_service import assess_quality, demo_prediction, as_data_url

router = APIRouter(prefix="/api")
ALLOWED_TYPES = {"image/jpeg", "image/png"}
GUIDANCE = {
    "No DR": "Routine follow-up according to local screening protocol.",
    "Mild": "Eye-care review according to local clinical protocol.",
    "Moderate": "Prioritize ophthalmic review and referral.",
    "Severe": "Urgent specialist referral should be considered.",
    "Proliferative DR": "Urgent specialist referral should be considered.",
}


def get_screening(db: Session, screening_id: int):
    screening = db.get(Screening, screening_id)
    if not screening: raise HTTPException(404, "Screening not found")
    return screening


@router.get("/health")
def health(): return {"status": "ok", "demo_mode": settings.demo_mode}


@router.get("/dashboard")
def dashboard(db: Session = Depends(get_db)):
    total = db.scalar(select(func.count(Screening.id))) or 0
    today = datetime.utcnow().date()
    today_count = db.scalar(select(func.count(Screening.id)).where(func.date(Screening.created_at) == today)) or 0
    pending = db.scalar(select(func.count(SpecialistReview.id)).where(SpecialistReview.status == "Pending")) or 0
    completed = db.scalar(select(func.count(Screening.id)).where(Screening.status == "completed")) or 0
    recent = db.scalars(select(Screening).order_by(Screening.created_at.desc()).limit(8)).all()
    return {"total": total, "today": today_count, "pending_reviews": pending, "completed": completed,
            "recent": [{"id": item.id, "patient_id": item.patient_id, "eye": item.eye, "status": item.status,
                        "prediction": item.prediction, "confidence": item.confidence, "created_at": item.created_at} for item in recent]}


@router.post("/patients")
def create_patient(payload: PatientCreate, db: Session = Depends(get_db)):
    if db.scalar(select(Patient).where(Patient.patient_id == payload.patient_id)):
        raise HTTPException(409, "Patient ID already exists")
    patient = Patient(**payload.model_dump())
    db.add(patient); db.commit(); db.refresh(patient)
    return patient


@router.get("/patients")
def list_patients(search: str = "", db: Session = Depends(get_db)):
    query = select(Patient).order_by(Patient.created_at.desc())
    if search: query = query.where(Patient.patient_id.contains(search) | Patient.name.contains(search))
    return db.scalars(query).all()


@router.get("/patients/{patient_id}/history")
def patient_history(patient_id: int, db: Session = Depends(get_db)):
    patient = db.get(Patient, patient_id)
    if not patient: raise HTTPException(404, "Patient not found")
    screenings = db.scalars(select(Screening).where(Screening.patient_id == patient_id).order_by(Screening.created_at.desc())).all()
    return {"patient": patient, "screenings": screenings}


@router.post("/screenings")
def create_screening(payload: ScreeningCreate, db: Session = Depends(get_db)):
    if not db.get(Patient, payload.patient_id): raise HTTPException(404, "Patient not found")
    screening = Screening(**payload.model_dump())
    db.add(screening); db.commit(); db.refresh(screening)
    return screening


@router.post("/screenings/{screening_id}/quality")
async def quality(screening_id: int, file: UploadFile = File(...), db: Session = Depends(get_db)):
    screening = get_screening(db, screening_id)
    if file.content_type not in ALLOWED_TYPES: raise HTTPException(400, "Only JPG, JPEG, and PNG files are supported")
    data = await file.read()
    if len(data) > settings.max_upload_mb * 1024 * 1024: raise HTTPException(413, "File exceeds the 10 MB limit")
    try: result = assess_quality(data)
    except ValueError as exc: raise HTTPException(400, str(exc)) from exc
    image = ScreeningImage(screening_id=screening_id, filename=file.filename or "fundus-image", content_type=file.content_type, image_bytes=data, quality_json=json.dumps(result))
    screening.quality_score = result["quality_score"]
    screening.status = "quality_passed" if result["usable"] else "needs_recapture"
    db.add(image); db.commit()
    return {"screening_id": screening_id, **result}


@router.post("/screenings/{screening_id}/predict")
def predict(screening_id: int, model: str = "EfficientNet-B0", db: Session = Depends(get_db)):
    screening = get_screening(db, screening_id)
    image = db.scalar(select(ScreeningImage).where(ScreeningImage.screening_id == screening_id).order_by(ScreeningImage.id.desc()))
    if not image: raise HTTPException(400, "Upload an image and complete quality assessment first")
    quality_result = json.loads(image.quality_json or "{}")
    if not quality_result.get("usable"): raise HTTPException(422, "Image quality is insufficient for classification")
    result = demo_prediction(image.image_bytes, model)
    screening.prediction = result["prediction"]; screening.confidence = result["confidence"]; screening.model_name = model
    screening.inference_time_ms = result["inference_time_ms"]; screening.status = "completed"
    prediction = Prediction(screening_id=screening_id, probabilities_json=json.dumps(result["probabilities"]), original_data=result["original_image"], heatmap_data=result["heatmap_image"], overlay_data=result["overlay_image"], demo_mode=result["demo_mode"])
    db.add(prediction); db.add(Referral(screening_id=screening_id, guidance=GUIDANCE[result["prediction"]])); db.add(SpecialistReview(screening_id=screening_id)); db.commit()
    return {**result, "referral": GUIDANCE[result["prediction"]]}


@router.get("/screenings/{screening_id}/gradcam")
def gradcam(screening_id: int, db: Session = Depends(get_db)):
    prediction = db.scalar(select(Prediction).where(Prediction.screening_id == screening_id).order_by(Prediction.id.desc()))
    if not prediction: raise HTTPException(404, "Analysis not found")
    return {"original_image": prediction.original_data, "heatmap_image": prediction.heatmap_data, "overlay_image": prediction.overlay_data,
            "explanation": "The highlighted regions indicate image regions that contributed to the model prediction. This visualization is an AI explanation and should not be interpreted as a definitive clinical finding."}


@router.get("/screenings/{screening_id}/report")
def report(screening_id: int, db: Session = Depends(get_db)):
    screening = get_screening(db, screening_id); patient = db.get(Patient, screening.patient_id)
    prediction = db.scalar(select(Prediction).where(Prediction.screening_id == screening_id).order_by(Prediction.id.desc()))
    referral = db.scalar(select(Referral).where(Referral.screening_id == screening_id))
    review = db.scalar(select(SpecialistReview).where(SpecialistReview.screening_id == screening_id))
    return {"screening": screening, "patient": patient, "prediction": json.loads(prediction.probabilities_json) if prediction else {}, "gradcam": {"original_image": prediction.original_data, "heatmap_image": prediction.heatmap_data, "overlay_image": prediction.overlay_data} if prediction else {}, "referral": referral, "review": review, "demo_mode": bool(prediction.demo_mode) if prediction else settings.demo_mode}


@router.post("/specialist-review")
def review(payload: ReviewCreate, db: Session = Depends(get_db)):
    review = db.scalar(select(SpecialistReview).where(SpecialistReview.screening_id == payload.screening_id))
    if not review: review = SpecialistReview(screening_id=payload.screening_id); db.add(review)
    review.status = payload.status; review.notes = payload.notes; review.reviewed_at = datetime.utcnow() if payload.status != "Pending" else None
    db.commit(); db.refresh(review)
    return review
