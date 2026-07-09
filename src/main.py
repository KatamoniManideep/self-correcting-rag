from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from src.database.client import db_manager
from src.api.routes import router

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup logic
    print("Booting up CRAG Optimization Engine...")
    db_manager.connect()
    yield
    # Shutdown logic
    print("Shutting down engine...")
    db_manager.close()

app = FastAPI(
    title="Autonomous Multi-Strategy CRAG Engine",
    description="High-performance, decoupled Corrective RAG platform.",
    version="1.0.0",
    lifespan=lifespan
)

# Configure CORS for the decoupled frontend (Streamlit)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, restrict this to your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include the main router
app.include_router(router, prefix="/api/v1")

@app.get("/health")
async def health_check():
    return {"status": "healthy", "version": "1.0.0"}
