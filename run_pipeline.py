"""
Unified LawAI Pipeline - One Script to Rule Them All

Orchestrates the complete document processing pipeline:
1. Parsing - Extract text from PDFs
2. Metadata Extraction - Add document structure metadata
3. Chunking & Deduplication - Chunk and remove duplicates (version-aware, metadata-aware)
4. Indexing - Generate embeddings and upload to Supabase
5. Build Local SPLADE Index - Create local SPLADE index for faster retrieval (optional)

Usage:
    python run_pipeline.py                          # Run complete pipeline (stages 1-4)
    python run_pipeline.py --build-splade-index     # Run complete pipeline + build SPLADE index
    python run_pipeline.py --from-stage 3           # Resume from stage 3
    python run_pipeline.py --skip-dedup             # Skip deduplication
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from typing import List, Dict, Any
from glob import glob

# Import pipeline components
from pipeline.parsing import parse_multiple_documents
from pipeline.generic_metadata_extraction import extract_metadata_for_documents
from pipeline.deduplicator import deduplicate_documents


def ensure_output_dir():
    """Create output directory if it doesn't exist."""
    os.makedirs("output", exist_ok=True)
    print("📁 Output directory ready\n")


def stage_1_parsing(input_dir: str = "Documents/input", verbose: bool = True) -> List[Dict[str, Any]]:
    """
    Stage 1: Parse all PDFs from input directory.
    
    Args:
        input_dir: Directory containing PDF files
        verbose: Print progress
        
    Returns:
        List of parsed documents
    """
    if verbose:
        print("="*80)
        print("STAGE 1: PARSING")
        print("="*80)
    
    # Check if directory exists
    if not os.path.exists(input_dir):
        raise FileNotFoundError(
            f"\n❌ Input directory not found: {input_dir}\n"
            f"   Create it with: mkdir {input_dir}\n"
            f"   Then add your PDF files to that directory."
        )
    
    # Find all PDF files
    pdf_files = glob(os.path.join(input_dir, "*.pdf"))
    
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {input_dir}")
    
    if verbose:
        print(f"\n📚 Found {len(pdf_files)} PDF files")
        for pdf in pdf_files:
            print(f"  • {Path(pdf).name}")
        print()
    
    # Parse all documents
    documents = parse_multiple_documents(pdf_files, split_by_page=False)
    
    # Save output
    output_file = "output/01_parsed.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(documents, f, ensure_ascii=False, indent=2)
    
    if verbose:
        print(f"\n✅ Stage 1 Complete: {len(documents)} documents parsed")
        print(f"   Saved to: {output_file}\n")
    
    return documents


def stage_2_metadata_extraction(documents: List[Dict[str, Any]] = None, verbose: bool = True) -> List[Dict[str, Any]]:
    """
    Stage 2: Extract metadata from documents.
    
    Args:
        documents: List of parsed documents (if None, loads from file)
        verbose: Print progress
        
    Returns:
        List of documents with enriched metadata
    """
    if verbose:
        print("="*80)
        print("STAGE 2: METADATA EXTRACTION")
        print("="*80)
    
    # Load from file if not provided
    if documents is None:
        with open("output/01_parsed.json", "r", encoding="utf-8") as f:
            documents = json.load(f)
    
    # Extract metadata
    enriched_docs = extract_metadata_for_documents(documents, verbose=verbose)
    
    # Save output
    output_file = "output/02_with_metadata.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(enriched_docs, f, ensure_ascii=False, indent=2)
    
    if verbose:
        print(f"✅ Stage 2 Complete: Metadata extracted for {len(enriched_docs)} documents")
        print(f"   Saved to: {output_file}\n")
    
    return enriched_docs


def stage_3_chunk_and_deduplicate(
    documents: List[Dict[str, Any]] = None,
    chunk_size: int = 900,
    chunk_overlap: int = 80,
    similarity_threshold: float = 0.90,
    verbose: bool = True
) -> List[Dict[str, Any]]:
    """
    Stage 3: Chunk documents and remove duplicates (combined stage).
    
    Args:
        documents: List of documents with metadata (if None, loads from file)
        chunk_size: Maximum chunk size
        chunk_overlap: Overlap between chunks
        similarity_threshold: Similarity threshold for deduplication
        verbose: Print progress
        
    Returns:
        List of deduplicated chunks
    """
    if verbose:
        print("="*80)
        print("STAGE 3: CHUNKING & DEDUPLICATION")
        print("="*80)
    
    # Load from file if not provided
    input_file = "output/02_with_metadata.json"
    if documents is None:
        with open(input_file, "r", encoding="utf-8") as f:
            documents = json.load(f)
    else:
        # Save documents first
        with open(input_file, "w", encoding="utf-8") as f:
            json.dump(documents, f, ensure_ascii=False, indent=2)
    
    # Chunk and deduplicate (deduplicator now handles chunking)
    output_file = "output/03_chunked.json"
    unique_docs, stats = deduplicate_documents(
        input_path=input_file,
        output_path=output_file,
        similarity_threshold=similarity_threshold,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        verbose=verbose
    )
    
    if verbose:
        print(f"\n✅ Stage 3 Complete: {stats['unique_count']} deduplicated chunks")
        print(f"   Saved to: {output_file}\n")
    
    return unique_docs


def stage_4_indexing(verbose: bool = True):
    """
    Stage 4: Generate embeddings and upload to Supabase.
    
    Args:
        verbose: Print progress
    """
    if verbose:
        print("="*80)
        print("STAGE 4: INDEXING & VECTOR EMBEDDINGS")
        print("="*80)
        print("\n🚀 Running indexing script...\n")
    
    # Import and run indexing
    try:
        import subprocess
        result = subprocess.run(
            [sys.executable, "pipeline/indexing.py"],
            cwd=os.getcwd(),
            capture_output=False,
            text=True
        )
        
        if result.returncode == 0:
            if verbose:
                print("\n✅ Stage 4 Complete: Vector embeddings uploaded to Supabase\n")
        else:
            print("\n⚠️ Stage 4 had issues. Check logs above.\n")
            
    except Exception as e:
        print(f"\n❌ Stage 4 Failed: {e}\n")
        raise


def stage_5_build_splade_index(verbose: bool = True):
    """
    Stage 5 (Optional): Build local SPLADE index from Supabase.
    
    This creates a local cache of SPLADE vectors for faster retrieval.
    Only needed if you're using SPLADE-based retrieval.
    
    Args:
        verbose: Print progress
    """
    if verbose:
        print("="*80)
        print("STAGE 5: BUILD LOCAL SPLADE INDEX (OPTIONAL)")
        print("="*80)
        print("\n🔍 Building local SPLADE index from Supabase...\n")
    
    try:
        import subprocess
        result = subprocess.run(
            [sys.executable, "pipeline/build_splade_index.py"],
            cwd=os.getcwd(),
            capture_output=False,
            text=True
        )
        
        if result.returncode == 0:
            if verbose:
                print("\n✅ Stage 5 Complete: Local SPLADE index built\n")
        else:
            print("\n⚠️ Stage 5 had issues. Check logs above.\n")
            
    except Exception as e:
        print(f"\n❌ Stage 5 Failed: {e}\n")
        raise


def run_complete_pipeline(
    input_dir: str = "Documents/input",
    chunk_size: int = 900,
    chunk_overlap: int = 80,
    similarity_threshold: float = 0.90,
    skip_dedup: bool = False,
    build_splade_index: bool = False,
    from_stage: int = 1,
    verbose: bool = True
):
    """
    Run the complete pipeline from start to finish.
    
    Args:
        input_dir: Directory containing input PDFs
        chunk_size: Chunk size for text splitting
        chunk_overlap: Overlap between chunks
        similarity_threshold: Threshold for deduplication
        skip_dedup: Skip deduplication stage
        build_splade_index: Build local SPLADE index (stage 5)
        from_stage: Start from specific stage (1-5)
        verbose: Print detailed progress
    """
    start_time = time.time()
    
    print("\n" + "="*80)
    print("🚀 LAWAI UNIFIED PIPELINE")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  • Input directory: {input_dir}")
    print(f"  • Chunk size: {chunk_size}")
    print(f"  • Chunk overlap: {chunk_overlap}")
    print(f"  • Dedup threshold: {similarity_threshold}")
    print(f"  • Skip deduplication: {skip_dedup}")
    print(f"  • Build SPLADE index: {build_splade_index}")
    print(f"  • Start from stage: {from_stage}")
    print()
    
    ensure_output_dir()
    
    try:
        # Stage 1: Parsing
        if from_stage <= 1:
            documents = stage_1_parsing(input_dir, verbose)
        else:
            documents = None
        
        # Stage 2: Metadata Extraction
        if from_stage <= 2:
            enriched_docs = stage_2_metadata_extraction(documents, verbose)
        else:
            enriched_docs = None
        
        # Stage 3: Chunking & Deduplication
        if from_stage <= 3 and not skip_dedup:
            unique_docs = stage_3_chunk_and_deduplicate(
                enriched_docs, chunk_size, chunk_overlap, similarity_threshold, verbose
            )
        elif skip_dedup and from_stage <= 3:
            print("⏭️  Skipping deduplication (as requested)\n")
        
        # Stage 4: Indexing
        if from_stage <= 4:
            stage_4_indexing(verbose)
        
        # Stage 5: Build Local SPLADE Index (Optional)
        if build_splade_index and from_stage <= 5:
            stage_5_build_splade_index(verbose)
        
        # Summary
        elapsed = time.time() - start_time
        print("\n" + "="*80)
        print("🎉 PIPELINE COMPLETE!")
        print("="*80)
        print(f"\n⏱️  Total time: {elapsed:.2f} seconds")
        print(f"📊 Final output: output/03_chunked.json")
        print(f"🗄️  Vector index: Supabase 'documents' table")
        if build_splade_index:
            print(f"🔍 SPLADE index: local_cache/splade_index.json")
        print("\n" + "="*80 + "\n")
        
    except Exception as e:
        print(f"\n❌ Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def main():
    """Command-line interface."""
    parser = argparse.ArgumentParser(
        description="LawAI Unified Pipeline - Process legal documents end-to-end",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        "--input-dir",
        default="Documents/input",
        help="Directory containing input PDF files (default: Documents/input)"
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=900,
        help="Chunk size for text splitting (default: 900)"
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=80,
        help="Overlap between chunks (default: 80)"
    )
    parser.add_argument(
        "--dedup-threshold",
        type=float,
        default=0.90,
        help="Similarity threshold for deduplication (default: 0.90)"
    )
    parser.add_argument(
        "--skip-dedup",
        action="store_true",
        help="Skip the deduplication stage"
    )
    parser.add_argument(
        "--build-splade-index",
        action="store_true",
        help="Build local SPLADE index after indexing (stage 5)"
    )
    parser.add_argument(
        "--from-stage",
        type=int,
        choices=[1, 2, 3, 4, 5],
        default=1,
        help="Start from specific stage (1=parsing, 2=metadata, 3=chunk+dedup, 4=indexing, 5=build-splade-index)"
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress detailed output"
    )
    
    args = parser.parse_args()
    
    run_complete_pipeline(
        input_dir=args.input_dir,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        similarity_threshold=args.dedup_threshold,
        skip_dedup=args.skip_dedup,
        build_splade_index=args.build_splade_index,
        from_stage=args.from_stage,
        verbose=not args.quiet
    )


if __name__ == "__main__":
    main()
