from langchain_mongodb import MongoDBAtlasVectorSearch
from pymongo.collection import Collection
from src.database.client import db_manager
from src.llm.embeddings import get_embeddings_model
from src.models.schemas import DocumentIngest, ExecutionLog

def get_vector_store() -> MongoDBAtlasVectorSearch:
    """Initialize and return the MongoDB Atlas Vector Search."""
    db = db_manager.get_db()
    collection = db["document_vectors"]
    embeddings = get_embeddings_model()
    
    vector_store = MongoDBAtlasVectorSearch(
        collection=collection,
        embedding=embeddings,
        index_name="vector_index",
        relevance_score_fn="cosine",
        text_key="text",
        embedding_key="embedding"
    )
    return vector_store

async def ingest_document(doc: DocumentIngest) -> str:
    """Ingests a document into the vector store."""
    vector_store = get_vector_store()
    
    # We combine the category into the metadata for filtering
    metadata = doc.metadata.copy() if doc.metadata else {}
    metadata["category"] = doc.category
    
    # Add text to vector store
    ids = await vector_store.aadd_texts(
        texts=[doc.text],
        metadatas=[metadata]
    )
    return ids[0] if ids else ""

async def log_execution(log: ExecutionLog):
    """Saves a system audit log to the relational collection."""
    db = db_manager.get_db()
    collection: Collection = db["job_execution_logs"]
    await collection.insert_one(log.model_dump())
    
async def search_vectors(query: str, category_filter: str = None, top_k: int = 4):
    """Performs a vector search, optionally filtered by category."""
    vector_store = get_vector_store()
    
    pre_filter = None
    if category_filter:
        pre_filter = {"category": {"$eq": category_filter}}
        
    results = await vector_store.asimilarity_search_with_score(
        query=query,
        k=top_k,
        pre_filter=pre_filter
    )
    return results
