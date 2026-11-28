import base64
import io
import time
import cv2
import numpy as np
from PIL import Image


def as_data_url(data: bytes, content_type: str) -> str:
    return f"data:{content_type};base64,{base64.b64encode(data).decode('ascii')}"


def assess_quality(data: bytes) -> dict:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The uploaded file is not a readable image.")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (512, 512))
    blur = float(cv2.Laplacian(resized, cv2.CV_64F).var())
    brightness = float(resized.mean())
    dark_ratio = float((resized < 15).mean())
    bright_ratio = float((resized > 245).mean())
    coverage = float((gray > 10).mean())
    blur_score = min(100, max(0, blur / 3.5))
    brightness_score = max(0, 100 - abs(brightness - 128) * 0.75)
    glare_score = max(0, 100 - bright_ratio * 250)
    quality_score = round(max(0, min(100, blur_score * 0.35 + brightness_score * 0.35 + glare_score * 0.2 + coverage * 100 * 0.1)))
    reasons = []
    if blur < 35: reasons.append("Image may be too blurry")
    if brightness < 35: reasons.append("Image may be too dark")
    if brightness > 225: reasons.append("Image may be overexposed")
    if dark_ratio > 0.65: reasons.append("Large dark area detected")
    if bright_ratio > 0.35: reasons.append("Large glare area detected")
    usable = not reasons
    return {
        "usable": usable,
        "quality_score": quality_score,
        "blur_score": round(blur_score),
        "brightness": "Good" if 45 <= brightness <= 210 else ("Low" if brightness < 45 else "High"),
        "glare": "Low" if bright_ratio < 0.12 else ("Moderate" if bright_ratio < 0.35 else "High"),
        "retinal_coverage": round(coverage * 100),
        "message": "Image suitable for analysis" if usable else "Please capture another fundus image.",
        "reasons": reasons,
    }


def preprocess(data: bytes) -> bytes:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
        image = image[y:y + h, x:x + w]
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    enhanced = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    filtered = cv2.GaussianBlur(enhanced, (3, 3), 0)
    resized = cv2.resize(filtered, (224, 224))
    ok, encoded = cv2.imencode(".png", resized)
    if not ok: raise ValueError("Could not encode the preprocessed image.")
    return encoded.tobytes()


def demo_prediction(data: bytes, model_name: str) -> dict:
    started = time.perf_counter()
    digest = int(np.frombuffer(data[:32], dtype=np.uint8).sum()) if data else 17
    index = digest % 5
    base = np.array([0.04, 0.08, 0.12, 0.09, 0.05], dtype=float)
    base[index] = 0.67
    probabilities = base / base.sum()
    names = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
    elapsed = round((time.perf_counter() - started) * 1000 + 42, 2)
    original = as_data_url(data, "image/jpeg")
    processed = preprocess(data)
    heatmap = as_data_url(processed, "image/png")
    return {
        "prediction": names[index],
        "confidence": round(float(probabilities[index]), 4),
        "probabilities": {name: round(float(value), 4) for name, value in zip(names, probabilities)},
        "model": model_name,
        "inference_time_ms": elapsed,
        "demo_mode": True,
        "original_image": original,
        "heatmap_image": heatmap,
        "overlay_image": original,
    }
