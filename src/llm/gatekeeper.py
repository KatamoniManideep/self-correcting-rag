from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field
from src.core.config import settings

class RelevanceScore(BaseModel):
    is_relevant: bool = Field(description="True if the document is relevant to the query, False otherwise.")
    confidence: float = Field(description="Confidence score between 0.0 and 1.0.")

def get_gatekeeper_llm():
    """Returns the Gemini 2.5 Flash model for strict relevance grading."""
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.0,
        google_api_key=settings.gemini_api_key
    ).with_structured_output(RelevanceScore)

async def evaluate_document_relevance(query: str, document_text: str) -> RelevanceScore:
    """Evaluates if a document is relevant to the given query."""
    llm = get_gatekeeper_llm()
    prompt = f"Query: {query}\n\nDocument: {document_text}\n\nAssess if the document is relevant to the query."
    result = await llm.ainvoke(prompt)
    return result
