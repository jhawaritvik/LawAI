# test_retrieval.py
"""
Test script to validate SPLADE-first hybrid retrieval quality.
This helps diagnose if low Ragas scores are due to poor retrieval or evaluation issues.
"""

import pandas as pd
from retrieval import retrieve
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

console = Console()

def test_retrieval_quality():
    """Test retrieval on all queries and display results."""
    
    # Load queries
    df = pd.read_csv("queries.csv")
    queries = df["query"].dropna().tolist()
    
    console.print(f"\n[bold cyan]Testing SPLADE-First Hybrid Retrieval[/bold cyan]")
    console.print(f"Total queries: {len(queries)}\n")
    
    for idx, query in enumerate(queries, 1):
        console.print(f"\n[bold yellow]Query {idx}:[/bold yellow] {query}")
        console.print("=" * 80)
        
        # Retrieve top 10 contexts
        results = retrieve(query, top_k=10)
        
        if not results:
            console.print("[bold red]❌ No results retrieved![/bold red]\n")
            continue
        
        # Display results in a table
        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("Rank", style="dim", width=6)
        table.add_column("Context Preview", width=70)
        
        for rank, doc in enumerate(results, 1):
            content = doc["content"]
            preview = content[:200] + "..." if len(content) > 200 else content
            preview = preview.replace("\n", " ")
            table.add_row(str(rank), preview)
        
        console.print(table)
        
        # Manual relevance check
        console.print("\n[bold green]✓[/bold green] Retrieved {} contexts".format(len(results)))
        
        # Ask for manual inspection
        if idx < len(queries):
            input("\nPress Enter to continue to next query...")
    
    console.print("\n[bold cyan]✅ Retrieval test complete![/bold cyan]")


def test_single_query(query: str, top_k: int = 10):
    """Test a single query in detail."""
    console.print(Panel(f"[bold]Query:[/bold] {query}", expand=False))
    
    results = retrieve(query, top_k=top_k)
    
    console.print(f"\n[bold cyan]Retrieved {len(results)} contexts:[/bold cyan]\n")
    
    for idx, doc in enumerate(results, 1):
        content = doc["content"]
        console.print(f"\n[bold yellow]Context {idx}:[/bold yellow]")
        console.print(Panel(content, expand=False))
    
    return results


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # Test single query from command line
        query = " ".join(sys.argv[1:])
        test_single_query(query)
    else:
        # Test all queries from CSV
        test_retrieval_quality()
