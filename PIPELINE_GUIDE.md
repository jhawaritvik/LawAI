# LawAI Unified Pipeline

## Quick Start

Run the complete pipeline on all PDFs in Documents/input:

```bash
python run_pipeline.py
```

## What It Does

The pipeline processes your 19 PDF legal documents through 4 stages:

### Stage 1: Parsing
- Extracts text from all PDFs in `Documents/input/`
- Preserves source file information
- Output: `output/01_parsed.json`

### Stage 2: Metadata Extraction
- Identifies document type (Constitution, IPC, CrPC, etc.)
- Extracts structural elements (Parts, Chapters, Sections, Articles)
- Enriches with act name, year, and hierarchy
- Output: `output/02_with_metadata.json`

### Stage 3: Chunking & Deduplication
- Splits documents into ~900 character chunks with 80 char overlap
- Removes exact duplicates
- Removes semantic duplicates using embeddings
- **Version-aware**: Keeps different amendments separate
- **Metadata-aware**: Preserves different sections/chapters
- Preserves all metadata in each chunk
- Output: `output/03_chunked.json`

### Stage 4: Indexing
- Generates dense embeddings (BGE-large)
- Generates sparse embeddings (SPLADE)
- Uploads to Supabase `documents` table
- Creates searchable vector index

---

## Advanced Usage

### Resume from Specific Stage
```bash
# Resume from chunking & deduplication (stage 3)
python run_pipeline.py --from-stage 3

# Resume from indexing only
python run_pipeline.py --from-stage 4
```

### Skip Deduplication
```bash
python run_pipeline.py --skip-dedup
```

### Custom Parameters
```bash
python run_pipeline.py \
  --chunk-size 512 \
  --chunk-overlap 50 \
  --dedup-threshold 0.85 \
  --input-dir "path/to/pdfs"
```

### Quiet Mode
```bash
python run_pipeline.py --quiet
```

---

## Output Files

All outputs are saved in the `output/` directory:

- `01_parsed.json` - Raw extracted text
- `02_with_metadata.json` - Text + metadata
- `03_chunked.json` - Chunked & deduplicated dataset
- `pipeline_stats.json` - Processing statistics (future)

---

## Requirements

Ensure these are installed:
```bash
pip install pypdf python-docx llama-index sentence-transformers supabase python-dotenv
```

Environment variables in `.env`:
```
SUPABASE_URL=your_supabase_url
SUPABASE_KEY=your_supabase_key
```

---

## Document Support

Currently processes 19 legal PDFs:
- Constitution of India
- Indian Penal Code (IPC)
- Code of Criminal Procedure (CrPC)
- Code of Civil Procedure (CPC)
- Indian Evidence Act
- Indian Contract Act
- Companies Act 2013
- Competition Act 2003
- Income Tax Act 1961
- Juvenile Justice Act
- LLP Act 2008
- Limitation Act 1963
- POCSO Act 2012
- Specific Relief Act 1963
- Indian Partnership Act 1932
- Narcotic Drugs Act 1985
- Domestic Violence Act 2005
- SC/ST Prevention of Atrocities Act
- Arbitration and Conciliation Act 1996

---

## Troubleshooting

### "No PDF files found"
- Check that PDFs are in `Documents/input/`
- Use `--input-dir` to specify different location

### "Supabase connection failed"
- Verify `.env` has correct credentials
- Check internet connection
- Ensure Supabase table `documents` exists

### "Out of memory"
- Reduce `--chunk-size` to 512
- Process fewer PDFs at a time
- Use `--from-stage` to resume after freeing memory

---

## Pipeline Architecture

```
Documents/input/*.pdf → Parsing → Metadata → Chunk+Dedup → Indexing → Supabase
                          ↓         ↓           ↓            ↓
                       01_.json  02_.json   03_.json      vectors
```

Each stage is resumable - if something fails, fix it and use `--from-stage` to continue.
