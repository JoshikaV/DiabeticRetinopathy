# RuralDR

**RuralDR – An Explainable AI-Based Diabetic Retinopathy Screening System for Rural Eye-Care Camps** is a prototype for preliminary screening and referral support. It is designed for health workers and must be reviewed by a qualified eye-care specialist. It is not a medical diagnostic device.

## Product workflow

Login -> dashboard -> patient registration -> fundus upload -> image quality gate -> preprocessing -> five-class AI analysis -> Grad-CAM explanation -> referral guidance -> printable report -> specialist review -> patient history.

## Structure

- `frontend/` React + Vite + Tailwind CSS workspace
- `backend/` FastAPI REST API, SQLite development database, image services, demo inference and training entry point
- `dataset/` placement instructions only; datasets are not included
- `app/` original Streamlit prototype retained for reference
- `src/` original preprocessing, Grad-CAM and training reference code

## Run locally

Backend (PowerShell):

```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Frontend (another terminal):

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. API documentation is available at `http://localhost:8000/docs`.

## Demo mode

The default backend configuration uses `DEMO_MODE=true`. The UI displays **DEMO MODE – AI model not connected** and the API uses clearly labelled sample output so the workflow can be explored without pretending to provide clinical predictions. To use real inference, place experimentally trained model files under `backend/models/`, implement the model loading path in the inference service, and set `DEMO_MODE=false`. Do not claim accuracy unless measured on a documented validation set.

## Training

Place the APTOS 2019 data according to `dataset/README.md`, then run:

```powershell
python backend/training/train.py --model EfficientNet-B0 --epochs 15
```

The script writes the best model and measured validation metrics to `backend/models/`. Supported architectures are ResNet50, DenseNet121, EfficientNet-B0 and the lightweight MobileNetV3Small implementation used for the SqueezeNet option. MESSIDOR remains an external validation dataset and is not bundled.

## Safety and security notes

The API validates patient fields, restricts uploads to JPEG/PNG, enforces a 10 MB limit, blocks classification after a failed quality gate, and configures CORS through environment variables. Use PostgreSQL and authenticated deployment controls before any production use. Patient data in this development build is not suitable for deployment without a full privacy/security review.

This implementation follows the capstone PPT:
- Fundus image acquisition
- Retinal cropping + CLAHE + Gaussian filtering
- Image-quality screening
- Five-class DR classification
- ResNet50 / DenseNet121 / EfficientNetB0 / SqueezeNet-style lightweight option
- Grad-CAM explanation
- Referral guidance for camp staff
- MESSIDOR external-validation hook

## Important
This is a research/prototype screening system, not a medical diagnostic device. The referral output is decision support and must be reviewed by a qualified eye-care professional.

## 1. Dataset
Use the APTOS 2019 dataset for training. Put images under:
data/train/images/

Create:
data/train/train.csv

with columns:
- id
- diagnosis

diagnosis:
0 = No DR
1 = Mild
2 = Moderate
3 = Severe
4 = Proliferative DR

The CSV image id should match the image filename without extension.

For external validation, put MESSIDOR images under:
data/external/images/

## 2. Train
python src/train.py --model efficientnetb0 --epochs 10

Other model choices:
resnet50
densenet121
efficientnetb0
mobilenetv3

## 3. Run the application
streamlit run app/app.py

Then upload a retinal fundus image.

The app performs:
1. Image quality check
2. Preprocessing
3. DR prediction
4. Confidence display
5. Grad-CAM heatmap
6. Referral recommendation

## 4. Business workflow
Health worker -> Capture/upload fundus image -> Quality check -> AI classification -> Grad-CAM -> Referral recommendation -> Specialist review

The application intentionally does not claim that an AI prediction is a final diagnosis.
