# ragas_eval.py
"""
Ragas evaluation script for RAG system quality assessment.
Tests faithfulness, answer relevancy, context precision, and context recall.
"""

import os
import sys
import pandas as pd
import json
import argparse
import logging
from dotenv import load_dotenv
from typing import Dict, List
from pathlib import Path

# Add retrieval-chat directory to path
retrieval_chat_path = Path(__file__).parent.parent / "retrieval-chat"
sys.path.insert(0, str(retrieval_chat_path))

# Load .env immediately
load_dotenv()

from datasets import Dataset
from ragas import evaluate
from langchain_openai import ChatOpenAI

from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)

from chat import ask

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# -----------------------------
# Load dataset (CSV)
# -----------------------------
def load_dataset(path: str, limit: int = None) -> pd.DataFrame:
    """Load evaluation dataset from CSV."""
    df = pd.read_csv(path)
    if "query" not in df.columns:
        raise ValueError("CSV must contain a 'query' column.")
    
    # Remove empty rows
    df = df.dropna(subset=["query"])
    
    if limit:
        logger.info(f"Limiting evaluation to first {limit} queries")
        df = df.head(limit)
    
    logger.info(f"Loaded {len(df)} queries from {path}")
    return df


# -----------------------------
# Generate Q&A data
# -----------------------------
def generate_qa_data(df: pd.DataFrame) -> Dict[str, List]:
    """Generate questions, answers, and contexts from queries."""
    questions = []
    answers = []
    contexts_list = []
    ground_truths_list = []
    references_list = []

    logger.info("Generating answers and retrieving contexts...")
    
    for idx, row in df.iterrows():
        query = row["query"]
        reference = row.get("reference", None) if "reference" in df.columns else None
        
        try:
            logger.info(f"Processing query {idx + 1}/{len(df)}: {query[:60]}...")
            qa = ask(query, return_chunks=True)
            
            questions.append(query)
            answers.append(qa["answer"])
            contexts_list.append(qa["contexts"])

            # Ragas expects a list of strings for ground_truths
            if isinstance(reference, str) and reference.strip():
                ground_truths_list.append([reference])
                references_list.append(reference)
            else:
                # Empty ground truth - will affect context_precision/recall
                ground_truths_list.append([])
                references_list.append("")
                logger.warning(f"No reference for query: {query[:60]}...")
        
        except Exception as e:
            logger.error(f"Failed to process query {idx + 1}: {e}")
            # Add placeholder data to maintain alignment
            questions.append(query)
            answers.append("Error generating answer")
            contexts_list.append([])
            ground_truths_list.append([])
            references_list.append("")

    return {
        "question": questions,
        "answer": answers,
        "contexts": contexts_list,
        "ground_truths": ground_truths_list,
        "reference": references_list,
    }


# -----------------------------
# Main evaluation
# -----------------------------
def main(csv_path: str = None, limit: int = None):
    """Run Ragas evaluation on the dataset."""
    
    # Default to datasets folder if no path provided
    if csv_path is None:
        csv_path = Path(__file__).parent.parent / "datasets" / "queries_with_references.csv"
        csv_path = str(csv_path)
    
    # Check API key
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set in environment or .env file.")

    # Load dataset
    df = load_dataset(csv_path, limit=limit)

    # Generate Q&A data
    data_dict = generate_qa_data(df)
    dataset = Dataset.from_dict(data_dict)

    # ---------------------------------------------------------
    # Configure LLM for evaluation
    # ---------------------------------------------------------
    logger.info("Configuring evaluation LLM...")
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.3,  # Slightly higher for better classification
        max_tokens=2000,
        timeout=120,  # 2 minute timeout
        request_timeout=120,  # Request timeout
        api_key=os.getenv("OPENAI_API_KEY"),
        max_retries=2,  # Retry on failures
    )
    
    # Define metrics to evaluate
    metrics = [
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    ]

    # ---------------------------------------------------------
    # Run evaluation
    # ---------------------------------------------------------
    logger.info("Running Ragas evaluation...")
    try:
        result = evaluate(
            dataset=dataset,
            metrics=metrics,
            llm=llm,
            raise_exceptions=False  # Don't fail entire eval on single error
        )
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        raise

    # ---------------------------------------------------------
    # Save and display results
    # ---------------------------------------------------------
    result_df = result.to_pandas()
    output_file = "ragas_results.csv"
    result_df.to_csv(output_file, index=False)
    logger.info(f"Detailed results saved to {output_file}")

    # Display scores
    print("\n" + "="*60)
    print("RAGAS EVALUATION RESULTS")
    print("="*60)
    
    # Average scores
    print("\n=== Average Scores ===")
    scores = {}
    for metric in metrics:
        m_name = metric.name
        if m_name in result_df.columns:
            avg_score = result_df[m_name].mean()
            scores[m_name] = avg_score
            print(f"{m_name:20s}: {avg_score:.4f}")
        else:
            print(f"{m_name:20s}: Not found")
    
    # Save scores as JSON
    scores_file = "ragas_scores.json"
    with open(scores_file, "w") as f:
        json.dump(scores, f, indent=2)
    logger.info(f"Scores saved to {scores_file}")
    
    # Display per-query results summary
    print("\n=== Per-Query Summary ===")
    print(f"Total queries evaluated: {len(result_df)}")
    
    # Count failures
    for metric in metrics:
        m_name = metric.name
        if m_name in result_df.columns:
            null_count = result_df[m_name].isna().sum()
            if null_count > 0:
                print(f"⚠️  {m_name}: {null_count} queries failed")
    
    print("\n" + "="*60)
    
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Ragas evaluation on RAG system")
    parser.add_argument(
        "--csv",
        default=None,
        help="Path to CSV file with queries and references (default: datasets/queries_with_references.csv)"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of queries to evaluate (for testing)"
    )
    
    args = parser.parse_args()
    
    try:
        main(csv_path=args.csv, limit=args.limit)
    except Exception:
        import traceback
        error_log = "debug_error.log"
        with open(error_log, "w") as f:
            f.write(traceback.format_exc())
        logger.error(f"Fatal error - see {error_log}")
        traceback.print_exc()
        sys.exit(1)

