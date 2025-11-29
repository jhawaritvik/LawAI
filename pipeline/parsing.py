import os
import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# PyMuPDF for better PDF parsing
import fitz  # PyMuPDF
# DOCX support
from docx import Document


def clean_text(text: str) -> str:
    """
    Clean extracted text to improve quality.
    
    Args:
        text: Raw extracted text
        
    Returns:
        Cleaned text
    """
    if not text:
        return ""
    
    # Fix hyphenation at line breaks (common in legal documents)
    # e.g., "exam-\nple" -> "example"
    text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)
    
    # Normalize whitespace while preserving paragraph breaks
    # Replace multiple spaces with single space
    text = re.sub(r' +', ' ', text)
    
    # Replace multiple newlines with double newline (paragraph break)
    text = re.sub(r'\n\n+', '\n\n', text)
    
    # Remove trailing/leading whitespace from each line
    lines = [line.strip() for line in text.split('\n')]
    text = '\n'.join(lines)
    
    # Normalize unicode characters
    text = text.replace('\u2018', "'").replace('\u2019', "'")  # Smart quotes
    text = text.replace('\u201c', '"').replace('\u201d', '"')  # Smart double quotes
    text = text.replace('\u2013', '-').replace('\u2014', '-')  # En/em dashes
    text = text.replace('\xa0', ' ')  # Non-breaking space
    
    return text.strip()


def parse_pdf(file_path: str, split_by_page: bool = False) -> List[Dict[str, Any]]:
    """
    Parse a PDF file using PyMuPDF (faster and better quality than pypdf).
    
    Args:
        file_path: Path to the PDF file
        split_by_page: If True, return one document per page. If False, combine all pages.
    
    Returns:
        List of dictionaries containing text and metadata
    """
    documents = []
    
    try:
        # Open PDF with PyMuPDF
        doc = fitz.open(file_path)
        total_pages = len(doc)
        
        if split_by_page:
            # Create separate document for each page
            for page_num in range(total_pages):
                page = doc[page_num]
                text = page.get_text()
                
                if text.strip():  # Only add non-empty pages
                    cleaned_text = clean_text(text)
                    documents.append({
                        "text": cleaned_text,
                        "metadata": {
                            "page": page_num + 1,
                            "total_pages": total_pages,
                            "source": file_path,
                            "file_type": "pdf"
                        }
                    })
        else:
            # Combine all pages into one document
            full_text = ""
            for page_num in range(total_pages):
                page = doc[page_num]
                text = page.get_text()
                if text.strip():
                    full_text += text + "\n\n"
            
            cleaned_text = clean_text(full_text)
            documents.append({
                "text": cleaned_text,
                "metadata": {
                    "total_pages": total_pages,
                    "source": file_path,
                    "file_type": "pdf"
                }
            })
        
        doc.close()
        print(f"  ✓ PDF parsed: {total_pages} pages")
        
    except Exception as e:
        print(f"  ✗ Error parsing PDF: {e}")
        raise
    
    return documents


def parse_docx(file_path: str) -> List[Dict[str, Any]]:
    """
    Parse a DOCX file using python-docx.
    
    Args:
        file_path: Path to the DOCX file
    
    Returns:
        List containing a single dictionary with text and metadata
    """
    documents = []
    
    try:
        doc = Document(file_path)
        
        # Extract all paragraphs
        paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
        full_text = "\n\n".join(paragraphs)
        
        # Clean the text
        cleaned_text = clean_text(full_text)
        
        documents.append({
            "text": cleaned_text,
            "metadata": {
                "paragraphs": len(paragraphs),
                "source": file_path,
                "file_type": "docx"
            }
        })
        
        print(f"  ✓ DOCX parsed: {len(paragraphs)} paragraphs")
        
    except Exception as e:
        print(f"  ✗ Error parsing DOCX: {e}")
        raise
    
    return documents


def parse_txt(file_path: str) -> List[Dict[str, Any]]:
    """
    Parse a plain text file.
    
    Args:
        file_path: Path to the text file
    
    Returns:
        List containing a single dictionary with text and metadata
    """
    documents = []
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        # Clean the text
        cleaned_text = clean_text(text)
        
        documents.append({
            "text": cleaned_text,
            "metadata": {
                "source": file_path,
                "file_type": "txt"
            }
        })
        
        print(f"  ✓ Text file parsed")
        
    except Exception as e:
        print(f"  ✗ Error parsing text file: {e}")
        raise
    
    return documents


def parse_document(file_path: str, split_by_page: bool = False) -> List[Dict[str, Any]]:
    """
    Parse a document based on its file extension.
    Supports: PDF, DOCX, TXT
    
    Args:
        file_path: Path to the document
        split_by_page: For PDFs, whether to split by page
    
    Returns:
        List of parsed document dictionaries
    """
    path = Path(file_path)
    
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    extension = path.suffix.lower()
    
    print(f"📄 Parsing {extension} file: {path.name}")
    
    if extension == '.pdf':
        return parse_pdf(file_path, split_by_page)
    elif extension == '.docx':
        return parse_docx(file_path)
    elif extension == '.txt':
        return parse_txt(file_path)
    else:
        raise ValueError(f"Unsupported file format: {extension}. Supported formats: .pdf, .docx, .txt")


def _parse_single_file(file_path: str, split_by_page: bool = False) -> tuple:
    """
    Helper function to parse a single file (for parallel processing).
    
    Returns:
        Tuple of (file_path, documents, error)
    """
    try:
        docs = parse_document(file_path, split_by_page)
        return (file_path, docs, None)
    except Exception as e:
        return (file_path, [], str(e))


def parse_multiple_documents(
    file_paths: List[str], 
    split_by_page: bool = False,
    max_workers: int = 4,
    show_progress: bool = True
) -> List[Dict[str, Any]]:
    """
    Parse multiple documents in parallel for better performance.
    
    Args:
        file_paths: List of paths to documents
        split_by_page: For PDFs, whether to split by page
        max_workers: Maximum number of parallel workers
        show_progress: Whether to show progress bar
    
    Returns:
        Combined list of parsed document dictionaries from all files
    """
    all_documents = []
    failed_files = []
    
    print(f"\n{'='*60}")
    print(f"📚 Parsing {len(file_paths)} file(s) in parallel...")
    print(f"{'='*60}\n")
    
    # Use ThreadPoolExecutor for parallel processing
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_file = {
            executor.submit(_parse_single_file, file_path, split_by_page): file_path
            for file_path in file_paths
        }
        
        # Process completed tasks with progress bar
        if show_progress:
            futures = tqdm(as_completed(future_to_file), total=len(file_paths), desc="Parsing files")
        else:
            futures = as_completed(future_to_file)
        
        for future in futures:
            file_path, docs, error = future.result()
            
            if error:
                failed_files.append((file_path, error))
                print(f"  ⚠️  Skipping {Path(file_path).name}: {error}")
            else:
                all_documents.extend(docs)
    
    print(f"\n{'='*60}")
    print(f"✅ Successfully parsed: {len(file_paths) - len(failed_files)}/{len(file_paths)} files")
    print(f"   Total documents: {len(all_documents)}")
    
    if failed_files:
        print(f"\n⚠️  Failed files: {len(failed_files)}")
        for file_path, error in failed_files:
            print(f"   • {Path(file_path).name}: {error}")
    
    print(f"{'='*60}\n")
    
    return all_documents


if __name__ == "__main__":
    """Example usage: Parse PDF files."""
    # Example single file
    file_path = r"C:\Python\LawAI\constitution.pdf"
    
    # Example multiple files
    # file_paths = [
    #     r"C:\Python\LawAI\constitution.pdf",
    #     r"C:\Python\LawAI\indianpenalcode.pdf",
    # ]
    
    try:
        print("="*60)
        print("PDF PARSING EXAMPLE (PyMuPDF)")
        print("="*60)
        
        documents = parse_document(file_path, split_by_page=False)
        
        # Save output
        os.makedirs("output", exist_ok=True)
        output_file = "output/01_parsed.json"
        
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(documents, f, ensure_ascii=False, indent=2)
        
        print(f"\n✅ Saved {len(documents)} document(s) → {output_file}")
        print(f"\nℹ️  Using PyMuPDF for faster, higher-quality extraction")
        print(f"   Chunking is now handled by the deduplicator.")
        print(f"   Run the full pipeline with: python run_pipeline.py\n")
        
    except Exception as e:
        print(f"\n❌ Parsing failed: {e}")
        raise