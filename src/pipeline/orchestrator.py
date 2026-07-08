import time
from typing import TypedDict, List, Dict, Any, Literal
from langgraph.graph import StateGraph, END
from src.database.operations import search_vectors, log_execution
from src.llm.gatekeeper import evaluate_document_relevance
from src.llm.rewriter import generate_rewrites
from src.algorithms.fusion import reciprocal_rank_fusion
from src.models.schemas import ExecutionLog

class CRAGState(TypedDict):
    query: str
    category_filter: str
    documents: List[Dict[str, Any]]
    is_relevant: bool
    confidence: float
    strategy_used: str
    start_time: float
    error: str

async def retrieve_initial(state: CRAGState) -> CRAGState:
    """Phase A: Initial Retrieval from MongoDB Atlas."""
    query = state["query"]
    cat_filter = state.get("category_filter")
    
    # Langchain similarity_search_with_score returns List[Tuple[Document, float]]
    raw_results = await search_vectors(query, cat_filter)
    
    formatted_docs = []
    for doc, score in raw_results:
        formatted_docs.append({
            "document": doc.page_content,
            "metadata": doc.metadata,
            "score": score
        })
        
    state["documents"] = formatted_docs
    return state

async def evaluate_gatekeeper(state: CRAGState) -> CRAGState:
    """Phase B: Gatekeeper Evaluation."""
    if not state["documents"]:
        state["is_relevant"] = False
        state["confidence"] = 0.0
        return state
        
    # Evaluate the top document as a proxy for the retrieved context quality
    top_doc = state["documents"][0]["document"]
    eval_result = await evaluate_document_relevance(state["query"], top_doc)
    
    state["is_relevant"] = eval_result.is_relevant
    state["confidence"] = eval_result.confidence
    return state

def route_evaluation(state: CRAGState) -> Literal["rewrite", "finalize"]:
    """Routing logic based on Gatekeeper Confidence."""
    if state["is_relevant"] and state["confidence"] >= 0.70:
        return "finalize"
    return "rewrite"

async def rewrite_and_fuse(state: CRAGState) -> CRAGState:
    """Phase C: Multi-Strategy Rewriter Transition and RRF."""
    # We choose a fallback strategy, e.g., multi_query
    strategy = "multi_query"
    state["strategy_used"] = strategy
    
    rewritten_queries = await generate_rewrites(state["query"], strategy)
    
    # Execute searches concurrently for all rewritten queries
    import asyncio
    cat_filter = state.get("category_filter")
    
    async def fetch_for_query(q):
        raw = await search_vectors(q, cat_filter)
        return [{"document": doc.page_content, "metadata": doc.metadata, "score": score} for doc, score in raw]
        
    tasks = [fetch_for_query(q) for q in rewritten_queries]
    all_results = await asyncio.gather(*tasks)
    
    # Fuse results using RRF
    fused_docs = reciprocal_rank_fusion(all_results)
    
    # Update state with the fused top documents (e.g., top 4)
    state["documents"] = fused_docs[:4]
    return state

async def finalize(state: CRAGState) -> CRAGState:
    """Update Persistent Audit State."""
    latency = (time.time() - state["start_time"]) * 1000
    
    log = ExecutionLog(
        query=state["query"],
        phase="completed",
        latency_ms=latency,
        strategy_used=state.get("strategy_used", "direct"),
        documents_retrieved=len(state["documents"]),
        success=True
    )
    # Fire and forget log execution
    import asyncio
    asyncio.create_task(log_execution(log))
    
    return state

# Compile the LangGraph
workflow = StateGraph(CRAGState)

workflow.add_node("retrieve", retrieve_initial)
workflow.add_node("evaluate", evaluate_gatekeeper)
workflow.add_node("rewrite", rewrite_and_fuse)
workflow.add_node("finalize", finalize)

workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "evaluate")
workflow.add_conditional_edges(
    "evaluate",
    route_evaluation,
    {
        "rewrite": "rewrite",
        "finalize": "finalize"
    }
)
workflow.add_edge("rewrite", "finalize")
workflow.add_edge("finalize", END)

crag_app = workflow.compile()
