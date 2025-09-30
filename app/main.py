from fastapi import FastAPI
from .api.endpoints import video_processor

app = FastAPI(
    title="Video Object Extractor API",
    description="API para extraer objetos de videos",
    version="1.0.0",
)

app.include_router(video_processor.router, tags=["video_processing"])


@app.get("/")
def read_root():
    """
    Initial endpoint to welcome API
    """
    return {"message": "Welcome to video processor API!"}
