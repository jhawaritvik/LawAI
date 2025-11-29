"""
Deduplicator 2.0 — Embedding-Based, Version-Aware, Metadata-Aware
Drop-in replacement for your existing deduplicator.
Works with your test harness without any changes.
"""

import json
import re
import numpy as np
import hashlib
from typing import Dict, List, Any, Tuple, Set
from sentence_transformers import SentenceTransformer
from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from tqdm import tqdm


# ---------------------------------------------------------
# MODEL (change if needed)
# ---------------------------------------------------------
MODEL = SentenceTransformer("BAAI/bge-small-en-v1.5")


# ---------------------------------------------------------
# Exact hashing (fast dedupe)
# ---------------------------------------------------------
def compute_text_hash(text: str) -> str:
    normalized = " ".join(text.split())
    return hashlib.md5(normalized.encode("utf-8")).hexdigest()


# ---------------------------------------------------------
# Version extractor 
# ---------------------------------------------------------
VERSION_PATTERNS = [
    r"as amended in (\d{4})",
    r"amended (\d{4})",
    r"(\d{4}) version",
    r"Act[,\s]+(\d{4})",
    r"updated upto (\d{4})",
    r"revised on (\d{1,2}[/-]\d{1,2}[/-]\d{4})",
    r"substituted by Act (\d{1,2}) of (\d{4})",
]

def extract_version_info(text: str) -> Set[str]:
    versions = set()
    for pat in VERSION_PATTERNS:
        found = re.findall(pat, text, flags=re.IGNORECASE)
        for f in found:
            if isinstance(f, tuple):
                versions.update(f)
            else:
                versions.add(f)
    return versions


# ---------------------------------------------------------
# Metadata conflict checker
# ---------------------------------------------------------
def are_metadata_compatible(m1: Dict[str, Any], m2: Dict[str, Any]) -> bool:
    """
    If metadata conflicts (different case, different act, different section, 
    different part/chapter/etc.), then these must NOT be deduplicated.
    
    Handles hierarchical structures common in legal documents:
    - Parts (Part I, Part II, etc.)
    - Chapters (Chapter 1, Chapter 2, etc.)
    - Sections (Section 1, Section 2, etc.)
    - Articles (Article 1, Article 2, etc.)
    - Sub-sections, Clauses, Schedules, Rules
    """

    # Different doc types → never dedupe
    if m1.get("doc_type") and m2.get("doc_type"):
        if m1["doc_type"] != m2["doc_type"]:
            return False

    # Case-law → case_number must match
    if m1.get("case_number") and m2.get("case_number"):
        if m1["case_number"] != m2["case_number"]:
            return False

    # Acts/Legislation → act_name must match
    if m1.get("act_name") and m2.get("act_name"):
        if m1["act_name"] != m2["act_name"]:
            return False

    # ==========================================
    # HIERARCHICAL STRUCTURE CHECKS
    # ==========================================
    
    # Part (e.g., "Part I", "Part II", "Part III")
    if m1.get("part") and m2.get("part"):
        if m1["part"] != m2["part"]:
            return False
    
    # Chapter (e.g., "Chapter 1", "Chapter 2")
    if m1.get("chapter") and m2.get("chapter"):
        if m1["chapter"] != m2["chapter"]:
            return False
    
    # Section (e.g., "Section 125", "Section 302")
    if m1.get("section") and m2.get("section"):
        if m1["section"] != m2["section"]:
            return False
    
    # Article (common in Constitution, e.g., "Article 14", "Article 21")
    if m1.get("article") and m2.get("article"):
        if m1["article"] != m2["article"]:
            return False
    
    # Sub-section (e.g., "Sub-section (1)", "(2)", "(3)")
    if m1.get("subsection") and m2.get("subsection"):
        if m1["subsection"] != m2["subsection"]:
            return False
    
    # Clause (e.g., "Clause (a)", "Clause (b)")
    if m1.get("clause") and m2.get("clause"):
        if m1["clause"] != m2["clause"]:
            return False
    
    # Schedule (e.g., "First Schedule", "Second Schedule")
    if m1.get("schedule") and m2.get("schedule"):
        if m1["schedule"] != m2["schedule"]:
            return False
    
    # Rule (e.g., "Rule 5", "Rule 10")
    if m1.get("rule") and m2.get("rule"):
        if m1["rule"] != m2["rule"]:
            return False
    
    # Regulation (e.g., "Regulation 3", "Regulation 7")
    if m1.get("regulation") and m2.get("regulation"):
        if m1["regulation"] != m2["regulation"]:
            return False
    
    # Order (e.g., "Order 1", "Order XXI")
    if m1.get("order") and m2.get("order"):
        if m1["order"] != m2["order"]:
            return False

    return True


# ---------------------------------------------------------
# Main deduplicator (drop-in API)
# ---------------------------------------------------------
def deduplicate_documents(
    input_path: str,
    output_path: str = None,
    similarity_threshold: float = 0.90,
    chunk_size: int = 900,
    chunk_overlap: int = 80,
    verbose: bool = True
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Chunks documents, then applies embedding-based, metadata-aware, 
    version-aware deduplication to the chunks.
    """

    if verbose:
        print(f"Loading: {input_path}")

    with open(input_path, "r", encoding="utf-8") as f:
        docs = json.load(f)

    if verbose:
        print(f"Total documents: {len(docs)}")
        print(f"\n📄 Chunking documents (chunk_size={chunk_size}, overlap={chunk_overlap})...")

    # ---- CHUNKING STEP ----
    node_parser = SentenceSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    
    all_chunks = []
    for item in docs:
        doc = Document(text=item["text"], metadata=item.get("metadata", {}))
        chunks = node_parser.get_nodes_from_documents([doc])
        
        # Convert LlamaIndex nodes to our document format
        for chunk in chunks:
            all_chunks.append({
                "text": chunk.get_content(),
                "metadata": chunk.metadata
            })
    
    if verbose:
        print(f"  ✓ Generated {len(all_chunks)} chunks from {len(docs)} documents\n")
    
    # Now deduplicate the chunks
    docs = all_chunks
    original_count = len(docs)

    if verbose:
        print(f"Total docs: {original_count}")
        print("Encoding embeddings...")

    embeddings = MODEL.encode(
        [d["text"] for d in docs],
        normalize_embeddings=True,
        show_progress_bar=True
    )
    embeddings = np.array(embeddings)

    exact_seen = set()
    unique_docs = []
    unique_embeds = []

    exact_dup = 0
    semantic_dup = 0
    version_conflict_kept = 0
    metadata_conflict_kept = 0

    for i, doc in tqdm(list(enumerate(docs)), total=len(docs)):
        text = doc["text"]
        meta = doc.get("metadata", {})
        emb = embeddings[i]

        # ---------- 1. Exact duplicate ----------
        h = compute_text_hash(text)
        if h in exact_seen:
            exact_dup += 1
            continue

        # ---------- 2. Semantic similarity ----------
        is_duplicate = False
        curr_versions = extract_version_info(text)
        
        # Flags
        metadata_blocked = 0
        version_blocked = 0

        for j, u_doc in enumerate(unique_docs):
            u_meta = u_doc.get("metadata", {})
            u_text = u_doc["text"]
            u_emb = unique_embeds[j]

            # (A) Check metadata compatibility
            if not are_metadata_compatible(meta, u_meta):
                # This blocked dedupe *only if* similarity is high
                sim = float(np.dot(emb, u_emb))
                if sim >= similarity_threshold:
                    metadata_blocked += 1
                continue

            # (B) Version-aware block
            u_versions = extract_version_info(u_text)
            if curr_versions != u_versions and (curr_versions or u_versions):
                sim = float(np.dot(emb, u_emb))
                if sim >= similarity_threshold:
                    version_blocked += 1
                continue

            # (C) Now safe to check similarity
            sim = float(np.dot(emb, u_emb))
            if sim >= similarity_threshold:
                semantic_dup += 1
                is_duplicate = True
                break

        if not is_duplicate:
            unique_docs.append(doc)
            unique_embeds.append(emb)
            exact_seen.add(h)

            # Count blocks only if doc was kept
            metadata_conflict_kept += metadata_blocked
            version_conflict_kept += version_blocked

    # ---------- Stats ----------
    stats = {
        "original_count": original_count,
        "unique_count": len(unique_docs),
        "exact_duplicates": exact_dup,
        "semantic_duplicates": semantic_dup,
        "version_conflicts_kept": version_conflict_kept,
        "metadata_conflicts_kept": metadata_conflict_kept,
        "reduction_percentage": round((exact_dup + semantic_dup) / original_count * 100, 2)
    }

    if verbose:
        print("\nDedup Stats:")
        for k, v in stats.items():
            print(f"- {k}: {v}")

    # ---------- Save ----------
    if output_path is None:
        output_path = input_path

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(unique_docs, f, indent=2, ensure_ascii=False)

    if verbose:
        print(f"\nSaved deduplicated docs to: {output_path}")

    return unique_docs, stats


# ---------------------------------------------------------
# CLI interface
# ---------------------------------------------------------
def main():
    """Command-line interface for the deduplicator."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Embedding-based deduplicator with version and metadata awareness'
    )
    parser.add_argument(
        'input_file',
        nargs='?',
        default='output/02_with_metadata.json',
        help='Path to input file with metadata (default: output/02_with_metadata.json)'
    )
    parser.add_argument(
        '-o', '--output',
        help='Path to output file (default: output/03_chunked.json)',
        default='output/03_chunked.json'
    )
    parser.add_argument(
        '-t', '--threshold',
        type=float,
        default=0.90,
        help='Similarity threshold for semantic duplicates (default: 0.90)'
    )
    parser.add_argument(
        '--chunk-size',
        type=int,
        default=900,
        help='Chunk size for splitting documents (default: 900)'
    )
    parser.add_argument(
        '--chunk-overlap',
        type=int,
        default=80,
        help='Overlap between chunks (default: 80)'
    )
    parser.add_argument(
        '-q', '--quiet',
        action='store_true',
        help='Suppress output messages'
    )
    
    args = parser.parse_args()
    
    deduplicate_documents(
        input_path=args.input_file,
        output_path=args.output,
        similarity_threshold=args.threshold,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        verbose=not args.quiet
    )


if __name__ == '__main__':
    main()
