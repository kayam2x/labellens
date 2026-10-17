"""LabelLens FastAPI app (spec 4.5). Run: uvicorn labellens.api:app"""
from .app import app, create_app

__all__ = ["app", "create_app"]
