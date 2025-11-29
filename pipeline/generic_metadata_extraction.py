"""
Generic metadata extraction for Indian legal documents.
Handles multiple document types: Constitution, Acts, Codes, etc.
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional


# Filename-to-metadata mapping for all 19 PDFs
DOCUMENT_METADATA = {
    "constitution": {
        "doc_type": "act",
        "act_name": "Constitution of India",
        "act_year": "1950"
    },
    "indianpenalcode": {
        "doc_type": "act",
        "act_name": "Indian Penal Code",
        "act_year": "1860"
    },
    "the_code_of_criminal_procedure": {
        "doc_type": "act",
        "act_name": "Code of Criminal Procedure",
        "act_year": "1973"
    },
    "the_code_of_civil_procedure": {
        "doc_type": "act",
        "act_name": "Code of Civil Procedure",
        "act_year": "1908"
    },
    "indianevidenceact": {
        "doc_type": "act",
        "act_name": "Indian Evidence Act",
        "act_year": "1872"
    },
    "the_indian_contract_act": {
        "doc_type": "act",
        "act_name": "Indian Contract Act",
        "act_year": "1872"
    },
    "companies_act": {
        "doc_type": "act",
        "act_name": "Companies Act",
        "act_year": "2013"
    },
    "competition_act": {
        "doc_type": "act",
        "act_name": "Competition Act",
        "act_year": "2003"
    },
    "income_tax_act": {
        "doc_type": "act",
        "act_name": "Income Tax Act",
        "act_year": "1961"
    },
    "juvenile_justice_act": {
        "doc_type": "act",
        "act_name": "Juvenile Justice Act",
        "act_year": "2015"
    },
    "llp_act": {
        "doc_type": "act",
        "act_name": "Limited Liability Partnership Act",
        "act_year": "2008"
    },
    "limitationact": {
        "doc_type": "act",
        "act_name": "Limitation Act",
        "act_year": "1963"
    },
    "pocso": {
        "doc_type": "act",
        "act_name": "Protection of Children from Sexual Offences Act",
        "act_year": "2012"
    },
    "thespecialreliefact": {
        "doc_type": "act",
        "act_name": "Specific Relief Act",
        "act_year": "1963"
    },
    "indian_partnership_act": {
        "doc_type": "act",
        "act_name": "Indian Partnership Act",
        "act_year": "1932"
    },
    "narcotic-drugs-and-psychotropic-substances-act": {
        "doc_type": "act",
        "act_name": "Narcotic Drugs and Psychotropic Substances Act",
        "act_year": "1985"
    },
    "protection_of_women_from_domestic_violence_act": {
        "doc_type": "act",
        "act_name": "Protection of Women from Domestic Violence Act",
        "act_year": "2005"
    },
    "scheduled_castes_and_the_scheduled_tribes": {
        "doc_type": "act",
        "act_name": "Prevention of Atrocities Act",
        "act_year": "1989"
    },
    "the_arbitration_and_conciliation_act": {
        "doc_type": "act",
        "act_name": "Arbitration and Conciliation Act",
        "act_year": "1996"
    }
}


def get_base_metadata(source_file: str) -> Dict[str, Any]:
    """
    Get base metadata from filename.
    
    Args:
        source_file: Path to source file
        
    Returns:
        Dictionary with doc_type, act_name, act_year
    """
    filename = Path(source_file).stem.lower()
    
    # Try exact match first
    if filename in DOCUMENT_METADATA:
        return DOCUMENT_METADATA[filename].copy()
    
    # Try partial match
    for key, metadata in DOCUMENT_METADATA.items():
        if key in filename or filename in key:
            return metadata.copy()
    
    # Default fallback
    return {
        "doc_type": "act",
        "act_name": "Unknown",
        "act_year": None
    }


def extract_structural_metadata(text: str) -> Dict[str, Optional[str]]:
    """
    Extract hierarchical structure from text chunk.
    Finds Part, Chapter, Section, Article, etc.
    
    Args:
        text: Text chunk to analyze
        
    Returns:
        Dictionary with structural metadata
    """
    metadata = {}
    
    # Part (e.g., "PART III" or "Part 3")
    part_match = re.search(r'\bPART\s+([IVXLC]+|\d+)\b', text, re.IGNORECASE)
    if part_match:
        metadata['part'] = part_match.group(1)
    
    # Chapter (e.g., "CHAPTER XVI" or "Chapter 16")
    chapter_match = re.search(r'\bCHAPTER\s+([IVXLC]+|\d+)\b', text, re.IGNORECASE)
    if chapter_match:
        metadata['chapter'] = chapter_match.group(1)
    
    # Section (e.g., "Section 125" or "125.")
    section_match = re.search(r'\bSection\s+(\d+[A-Z]?)\b', text, re.IGNORECASE)
    if section_match:
        metadata['section'] = section_match.group(1)
    
    # Article (e.g., "Article 14" or "14.")
    article_match = re.search(r'\bArticle\s+(\d+[A-Z]?)\b', text, re.IGNORECASE)
    if article_match:
        metadata['article'] = article_match.group(1)
    
    # Subsection (e.g., "(1)", "(2)")
    subsection_match = re.search(r'\((\d+)\)', text)
    if subsection_match:
        metadata['subsection'] = f"({subsection_match.group(1)})"
    
    # Schedule (e.g., "First Schedule", "Schedule I")
    schedule_match = re.search(r'\b(First|Second|Third|Fourth|Fifth|Sixth|Seventh|Eighth|Ninth|Tenth|Eleventh|Twelfth)\s+Schedule\b', text, re.IGNORECASE)
    if not schedule_match:
        schedule_match = re.search(r'\bSchedule\s+([IVXLC]+|\d+)\b', text, re.IGNORECASE)
    if schedule_match:
        metadata['schedule'] = schedule_match.group(0)
    
    # Order (for CPC, e.g., "Order XXI")
    order_match = re.search(r'\bOrder\s+([IVXLC]+|\d+)\b', text, re.IGNORECASE)
    if order_match:
        metadata['order'] = order_match.group(0)
    
    # Rule (e.g., "Rule 10")
    rule_match = re.search(r'\bRule\s+(\d+)\b', text, re.IGNORECASE)
    if rule_match:
        metadata['rule'] = rule_match.group(1)
    
    return metadata


def extract_metadata_for_documents(
    documents: List[Dict[str, Any]],
    verbose: bool = True
) -> List[Dict[str, Any]]:
    """
    Extract and enrich metadata for a list of documents.
    
    Args:
        documents: List of documents with text and basic metadata
        verbose: Whether to print progress
        
    Returns:
        List of documents with enriched metadata
    """
    if verbose:
        print(f"\n🔍 Extracting metadata for {len(documents)} documents...")
    
    enriched_docs = []
    
    for doc in documents:
        text = doc.get("text", "")
        existing_meta = doc.get("metadata", {})
        source_file = existing_meta.get("source", "")
        
        # Get base metadata from filename
        base_meta = get_base_metadata(source_file)
        
        # Extract structural metadata from text
        structural_meta = extract_structural_metadata(text)
        
        # Merge all metadata (existing → base → structural)
        final_metadata = {
            **existing_meta,
            **base_meta,
            **structural_meta
        }
        
        enriched_docs.append({
            "text": text,
            "metadata": final_metadata
        })
    
    if verbose:
        print(f"  ✓ Metadata extraction complete\n")
    
    return enriched_docs


def main():
    """Process documents from parsing output."""
    import sys
    
    input_file = "output/01_parsed.json"
    output_file = "output/02_with_metadata.json"
    
    if len(sys.argv) > 1:
        input_file = sys.argv[1]
    if len(sys.argv) > 2:
        output_file = sys.argv[2]
    
    print(f"Loading from: {input_file}")
    
    with open(input_file, "r", encoding="utf-8") as f:
        documents = json.load(f)
    
    # Extract metadata
    enriched_docs = extract_metadata_for_documents(documents, verbose=True)
    
    # Save output
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(enriched_docs, f, ensure_ascii=False, indent=2)
    
    print(f"✅ Saved enriched documents to: {output_file}")
    print(f"   Total documents: {len(enriched_docs)}")


if __name__ == "__main__":
    main()
