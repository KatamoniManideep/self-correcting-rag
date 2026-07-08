from langchain_google_genai import GoogleGenerativeAIEmbeddings
from src.core.config import settings

def get_embeddings_model():
    """Returns the configured Gemini Embeddings model."""
    return GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004", 
        google_api_key=settings.gemini_api_key
    )
