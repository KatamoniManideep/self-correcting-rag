import numpy as np
from typing import List, Dict, Any

def reciprocal_rank_fusion(results: List[List[Dict[str, Any]]], k: int = 60) -> List[Dict[str, Any]]:
    """
    Implements Reciprocal Rank Fusion (RRF) using NumPy to mathematically 
    merge distances from multiple query iterations.
    
    Args:
        results: A list of result sets (one per query rewrite). Each result set is a list of dicts.
                 Expected dict format: {"document": doc_content, "metadata": metadata, "score": float}
        k: The RRF constant (typically 60).
        
    Returns:
        A single fused list of documents sorted by the RRF consensus score.
    """
    doc_scores = {}
    
    for result_set in results:
        for rank, item in enumerate(result_set):
            # We use a unique identifier from metadata or fallback to the text snippet hash
            doc_id = item["metadata"].get("id") or hash(item["document"])
            
            if doc_id not in doc_scores:
                doc_scores[doc_id] = {"item": item, "score": 0.0}
                
            # RRF Formula: 1 / (k + rank)
            # We add it as rank+1 since rank is 0-indexed
            doc_scores[doc_id]["score"] += 1.0 / (k + rank + 1)
            
    # Sort the dictionary by the fused score descending using NumPy argsort logic equivalent
    # Convert to list for sorting
    scored_items = list(doc_scores.values())
    
    # Sort by score descending
    scored_items.sort(key=lambda x: x["score"], reverse=True)
    
    # Extract the original items, injecting the fused score
    fused_results = []
    for entry in scored_items:
        doc = entry["item"].copy()
        doc["fused_score"] = entry["score"]
        fused_results.append(doc)
        
    return fused_results
