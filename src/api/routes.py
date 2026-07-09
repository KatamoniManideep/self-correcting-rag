from fastapi import APIRouter, HTTPException, BackgroundTasks
from typing import Dict, Any
from src.models.schemas import DocumentIngest, QueryRequest
from src.database.operations import ingest_document
from src.pipeline.orchestrator import crag_app
import time

router = APIRouter()

@router.post("/ingest", response_model=Dict[str, str])
async def ingest_endpoint(doc: DocumentIngest):
    """
    Ingest a new document into the MongoDB Atlas Vector Search index.
    """
    try:
        doc_id = await ingest_document(doc)
        return {"status": "success", "document_id": doc_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/query", response_model=Dict[str, Any])
async def query_endpoint(req: QueryRequest):
    """
    Execute a CRAG optimized search query.
    This triggers the LangGraph state machine to evaluate and optionally rewrite the query.
    """
    try:
        # Initialize the LangGraph state
        initial_state = {
            "query": req.query,
            "category_filter": req.category_filter,
            "documents": [],
            "is_relevant": False,
            "confidence": 0.0,
            "strategy_used": "direct",
            "start_time": time.time(),
            "error": ""
        }
        
        # Invoke the LangGraph pipeline
        final_state = await crag_app.ainvoke(initial_state)
        
        return {
            "query": final_state["query"],
            "strategy_used": final_state.get("strategy_used"),
            "is_relevant": final_state.get("is_relevant"),
            "confidence_score": final_state.get("confidence"),
            "documents": final_state.get("documents", [])
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
