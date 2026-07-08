from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime

class DocumentIngest(BaseModel):
    """Schema for incoming documents to be vectorized."""
    text: str = Field(..., description="The raw text content of the document.")
    category: str = Field(..., description="Categorical field for pre-filtering (e.g., 'finance', 'tech').")
    metadata: Optional[dict] = Field(default_factory=dict, description="Any additional metadata.")

class QueryRequest(BaseModel):
    """Schema for an incoming search/CRAG query."""
    query: str = Field(..., description="The user's raw query.")
    category_filter: Optional[str] = Field(None, description="Optional category to filter results.")

class ExecutionLog(BaseModel):
    """Schema for the system audit logs."""
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    query: str
    phase: str
    latency_ms: float
    strategy_used: str = "direct"
    documents_retrieved: int
    success: bool
    error_message: Optional[str] = None
