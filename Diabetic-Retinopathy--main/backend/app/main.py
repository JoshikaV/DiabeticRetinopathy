from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .config import settings
from .database import init_db
from .routes.api import router

app = FastAPI(title="RuralDR API", version="1.0.0", description="Preliminary AI-assisted screening and referral support API.")
app.add_middleware(CORSMiddleware, allow_origins=[settings.frontend_origin, "http://127.0.0.1:5173"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
app.include_router(router)

@app.on_event("startup")
def startup(): init_db()

@app.get("/")
def root(): return {"name": "RuralDR", "docs": "/docs", "demo_mode": settings.demo_mode}
