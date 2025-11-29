# retrieval.py - Local SPLADE Index + Dense Reranking
import os
import json
import sys
import numpy as np
from supabase import create_client
from dotenv import load_dotenv
from functools import lru_cache
from pathlib import Path

# Add parent directory to path for utils import
sys.path.insert(0, str(Path(__file__).parent.parent))

from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from utils.splade_utils import SpladeEmbedder
from heapq import nlargest

load_dotenv()

# ---------------------------------------------
# Supabase Client
# ---------------------------------------------
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))

# ---------------------------------------------
# Embedding Models
# ---------------------------------------------
dense_model = HuggingFaceEmbedding(model_name="BAAI/bge-large-en-v1.5")
splade_model = SpladeEmbedder()


# ---------------------------------------------
# Cache embeddings for repeated queries
# ---------------------------------------------
@lru_cache(maxsize=5000)
def get_dense_embedding_cached(text: str):
    return dense_model.get_text_embedding(text)


@lru_cache(maxsize=5000)
def get_sparse_embedding_cached(text: str):
    return splade_model.get_sparse_embedding(text)


# ---------------------------------------------
# LOAD LOCAL SPLADE INDEX
# ---------------------------------------------
# Format:
# splade_index.json = {
#   "doc_id": {"token_13": 0.34, "token_42": 1.98, ...}
# }

SPLADE_INDEX_PATH = "local_cache/splade_index.json"

def load_splade_index():
    """Load local SPLADE index if it exists."""
    if not Path(SPLADE_INDEX_PATH).exists():
        print(f"⚠️  Warning: SPLADE index not found at {SPLADE_INDEX_PATH}")
        print(f"   Run: python scripts/build_splade_index.py to create it")
        print(f"   Falling back to Supabase SPLADE search...\n")
        return None
    
    print("📥 Loading local SPLADE cache...")
    with open(SPLADE_INDEX_PATH, "r", encoding="utf-8") as f:
        index = json.load(f)
    print(f"  ✓ Loaded SPLADE vectors for {len(index)} documents\n")
    return index


# Load index at module initialization
SPLADE_INDEX = load_splade_index()


# ------------------------------------------------------
# Local SPLADE Similarity (sparse dot-product)
# ------------------------------------------------------
def sparse_dot(q_sparse: dict, d_sparse: dict) -> float:
    """
    Compute dot-product between two sparse dicts of {token: weight}.
    Optimized to iterate over smaller vector.
    """
    score = 0.0
    
    # Iterate over smaller vector for speed
    if len(q_sparse) < len(d_sparse):
        for tok, wq in q_sparse.items():
            if tok in d_sparse:
                score += wq * d_sparse[tok]
    else:
        for tok, wd in d_sparse.items():
            if tok in q_sparse:
                score += wd * q_sparse[tok]
    
    return score


# ------------------------------------------------------
# RRF Fusion
# ------------------------------------------------------
def rrf_fuse(dense_scores: dict, sparse_scores: dict, k: int = 60) -> dict:
    """
    Reciprocal Rank Fusion to combine dense and sparse scores.
    
    Args:
        dense_scores: {doc_id: similarity_score}
        sparse_scores: {doc_id: similarity_score}
        k: RRF constant (default 60)
    
    Returns:
        Fused scores {doc_id: fused_score}
    """
    # Convert scores to ranks
    dense_rank = {
        doc_id: rank for rank, (doc_id, _) in enumerate(
            sorted(dense_scores.items(), key=lambda x: x[1], reverse=True), start=1
        )
    }
    
    sparse_rank = {
        doc_id: rank for rank, (doc_id, _) in enumerate(
            sorted(sparse_scores.items(), key=lambda x: x[1], reverse=True), start=1
        )
    }
    
    # RRF formula: score = 1/(k + rank_dense) + 1/(k + rank_sparse)
    fused = {}
    for doc_id in set(dense_scores.keys()).union(sparse_scores.keys()):
        dr = dense_rank.get(doc_id, 9999)
        sr = sparse_rank.get(doc_id, 9999)
        fused[doc_id] = 1/(k + dr) + 1/(k + sr)
    
    return fused


# ------------------------------------------------------
# Local SPLADE Search
# ------------------------------------------------------
def local_splade_search(query_sparse: dict, top_k: int = 80) -> dict:
    """
    Search local SPLADE index for top candidates.
    
    Args:
        query_sparse: Query sparse embedding {token: weight}
        top_k: Number of candidates to return
    
    Returns:
        {doc_id: splade_score} for top candidates
    """
    if SPLADE_INDEX is None:
        raise RuntimeError("SPLADE index not loaded. Cannot perform local search.")
    
    sparse_scores = {}
    
    # Compute sparse dot-product for all documents
    for doc_id_str, d_sparse in SPLADE_INDEX.items():
        score = sparse_dot(query_sparse, d_sparse)
        if score > 0:
            sparse_scores[int(doc_id_str)] = score
    
    if not sparse_scores:
        return {}
    
    # Return top K candidates
    top_candidates = dict(
        nlargest(top_k, sparse_scores.items(), key=lambda x: x[1])
    )
    
    return top_candidates


# ------------------------------------------------------
# Supabase SPLADE Search (fallback)
# ------------------------------------------------------
def supabase_splade_search(query_sparse: dict, top_k: int = 80) -> dict:
    """
    Fallback to Supabase SPLADE search if local index unavailable.
    
    Args:
        query_sparse: Query sparse embedding
        top_k: Number of candidates to return
    
    Returns:
        {doc_id: splade_score}
    """
    sparse_resp = supabase.rpc(
        "splade_match",
        {
            "query_sparse": query_sparse,
            "match_count": top_k
        }
    ).execute()
    
    sparse_rows = sparse_resp.data or []
    return {row["id"]: row["splade_sim"] for row in sparse_rows}


# ------------------------------------------------------
# MAIN RETRIEVAL (Adaptive: local SPLADE if available)
# ------------------------------------------------------
def retrieve(query: str, top_k: int = 5, splade_candidates: int = 80, use_local: bool = True):
    """
    Hybrid retrieval: SPLADE-first filtering + dense reranking + RRF fusion.
    
    Args:
        query: Search query
        top_k: Number of final results
        splade_candidates: Number of SPLADE candidates before reranking
        use_local: If True, use local SPLADE index (faster). If False, use Supabase.
    
    Returns:
        List of top K documents with content
    """
    # 1. Compute query embeddings
    q_dense = get_dense_embedding_cached(query)
    q_sparse = get_sparse_embedding_cached(query)
    
    # 2. SPLADE search (local or Supabase)
    if use_local and SPLADE_INDEX is not None:
        # Fast local SPLADE search
        sparse_scores = local_splade_search(q_sparse, top_k=splade_candidates)
    else:
        # Fallback to Supabase SPLADE
        sparse_scores = supabase_splade_search(q_sparse, top_k=splade_candidates)
    
    # Early exit if no candidates
    if not sparse_scores:
        return []
    
    candidate_ids = list(sparse_scores.keys())
    
    # 3. Dense similarity reranking (only for SPLADE candidates)
    dense_resp = supabase.rpc(
        "dense_rerank",
        {
            "query_embedding": q_dense,
            "candidate_ids": candidate_ids
        }
    ).execute()
    
    dense_rows = dense_resp.data or []
    dense_scores = {row["id"]: row["vec_sim"] for row in dense_rows}
    
    # 4. Hybrid RRF fusion
    fused = rrf_fuse(dense_scores, sparse_scores)
    
    # Sort by fused score
    ranked_ids = sorted(fused.items(), key=lambda x: x[1], reverse=True)
    best_ids = [doc_id for doc_id, _ in ranked_ids[:top_k]]
    
    # 5. Fetch final documents
    content_resp = supabase.table("documents").select(
        "id, content, metadata"
    ).in_("id", best_ids).execute()
    
    docs = content_resp.data or []
    
    # Maintain ranking order
    id_map = {d["id"]: d for d in docs}
    final_docs = [id_map[i] for i in best_ids if i in id_map]
    
    return final_docs


def build_context(results):
    """Build context string from retrieval results."""
    return "\n\n---\n\n".join([doc["content"] for doc in results])


# ------------------------------------------------------
# Statistics (debugging)
# ------------------------------------------------------
def get_retrieval_stats():
    """Get statistics about retrieval system."""
    stats = {
        "splade_index_loaded": SPLADE_INDEX is not None,
        "num_documents_indexed": len(SPLADE_INDEX) if SPLADE_INDEX else 0,
        "cache_info_dense": get_dense_embedding_cached.cache_info(),
        "cache_info_sparse": get_sparse_embedding_cached.cache_info()
    }
    return stats


if __name__ == "__main__":
    # Test retrieval
    print("Testing retrieval system...")
    print(f"SPLADE index loaded: {SPLADE_INDEX is not None}")
    
    test_query = "What are the fundamental rights in the Indian Constitution?"
    results = retrieve(test_query, top_k=3)
    
    print(f"\nQuery: {test_query}")
    print(f"Retrieved {len(results)} documents")
    
    for i, doc in enumerate(results, 1):
        print(f"\n{i}. Doc ID: {doc['id']}")
        print(f"   Content preview: {doc['content'][:150]}...")
