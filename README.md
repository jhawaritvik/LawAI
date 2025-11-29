# ⚖️ LawAI - Indian Law Question Answering System

> AI-powered legal assistant for Indian law, built with RAG (Retrieval-Augmented Generation) and powered by Gemini AI

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## ✨ Features

- 🔍 **Hybrid Retrieval** - Combines dense (BGE) and sparse (SPLADE) embeddings for accurate document retrieval
- ⚡ **Fast Search** - Vector similarity search powered by Supabase with pgvector
- 🧠 **Gemini AI** - Uses Google's Gemini 2.0 Flash for natural language responses
- 📚 **Comprehensive Coverage** - Includes Indian Penal Code, Constitution, and major Indian laws
- 🎨 **Modern UI** - Beautiful Streamlit interface with dark text, gradients, and smooth interactions
- 🔄 **Complete Pipeline** - Automated document processing from PDF to searchable vector database

## 📋 Table of Contents

- [Quick Start](#-quick-start)
- [Project Structure](#-project-structure)
- [Pipeline Stages](#-pipeline-stages)
- [Running the App](#-running-the-app)
- [API Keys Setup](#-api-keys-setup)
- [Supabase Setup](#%EF%B8%8F-supabase-setup)
- [Evaluation](#-evaluation)
- [Contributing](#-contributing)

## 🚀 Quick Start

### Prerequisites

- Python 3.10 or higher
- Supabase account (free tier works)
- Google Gemini API key ([Get it here](https://aistudio.google.com/app/apikey))

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/LawAI.git
cd LawAI
```

2. **Create and activate virtual environment**
```bash
python -m venv .venv

# On Windows
.\.venv\Scripts\activate

# On macOS/Linux
source .venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Set up environment variables**
```bash
# Copy the example file
cp .env.example .env

# Edit .env and add your API keys
nano .env  # or use any text editor
```

5. **Run the complete pipeline** (optional - if you want to process your own documents)
```bash
# Place PDFs in Documents/input/ first
python run_pipeline.py
```

6. **Start the Streamlit app**
```bash
streamlit run retrieval-chat/app.py
```

The app will open at `http://localhost:8501` 🎉

## 📁 Project Structure

```
LawAI/
├── pipeline/                      # Document processing pipeline
│   ├── parsing.py                # PDF parsing (PyMuPDF)
│   ├── generic_metadata_extraction.py  # Metadata extraction
│   ├── deduplicator.py          # Intelligent deduplication
│   ├── indexing.py              # Vector embedding & upload
│   └── build_splade_index.py    # Local SPLADE index builder
│
├── retrieval-chat/               # RAG & Chat system
│   ├── app.py                   # Streamlit UI
│   ├── chat.py                  # Chat logic
│   ├── retrieval.py             # Hybrid retrieval
│   └── README.md                # App-specific docs
│
├── utils/                        # Shared utilities
│   └── splade_utils.py          # SPLADE embedding utilities
│
├── tests/                        # Evaluation & testing
│   ├── ragas_eval.py            # RAGAS evaluation
│   └── test_retrieval.py        # Retrieval tests
│
├── Documents/                    # Input PDFs (not tracked)
│   └── input/                   # Place your PDFs here
│
├── datasets/                     # Evaluation datasets
│   └── queries_with_references.csv
│
├── run_pipeline.py              # Main pipeline orchestrator
├── requirements.txt             # Python dependencies
├── .env.example                 # Environment variable template
└── README.md                    # This file
```

## 🔄 Pipeline Stages

The LawAI pipeline processes documents in 5 stages:

### Stage 1: Parsing
Extracts text from PDF documents using PyMuPDF.
```bash
python run_pipeline.py --from-stage 1
```

### Stage 2: Metadata Extraction
Adds document structure metadata (source, sections, etc.).

### Stage 3: Chunking & Deduplication
- Chunks documents intelligently (900 chars with 80 overlap)
- Removes duplicates using semantic similarity
- Preserves different versions and metadata

### Stage 4: Indexing
- Generates dense embeddings (BGE-large-en-v1.5)
- Generates sparse embeddings (SPLADE)
- Uploads to Supabase vector database

### Stage 5: Build SPLADE Index (Optional)
Creates local SPLADE cache for faster retrieval.
```bash
python run_pipeline.py --build-splade-index
```

## 🎯 Running the App

### Basic Usage
```bash
streamlit run retrieval-chat/app.py
```

### Custom Port
```bash
streamlit run retrieval-chat/app.py --server.port 8502
```

### Headless Mode
```bash
streamlit run retrieval-chat/app.py --server.headless true
```

## 🔑 API Keys Setup

1. **Copy the example file**
```bash
cp .env.example .env
```

2. **Get your API keys:**

- **Supabase**: Create a free project at [supabase.com](https://supabase.com)
  - Get your Project URL and anon key from Settings → API
  
- **Google Gemini**: Get free API key at [Google AI Studio](https://aistudio.google.com/app/apikey)

- **OpenAI** (optional): Only needed for RAGAS evaluation

3. **Add to `.env`:**
```bash
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_KEY=your-anon-key
LAWAI_GEMINI_KEY=your-gemini-key
```

## 🗄️ Supabase Setup

### 1. Create the `documents` table

Run this SQL in your Supabase SQL Editor:

```sql
-- Enable the pgvector extension
create extension if not exists vector;

-- Create the documents table
create table if not exists documents (
  id bigserial primary key,
  content text not null,
  embedding vector(1024),
  splade jsonb,
  metadata jsonb,
  created_at timestamptz default now()
);

-- Create indexes for fast search
create index if not exists documents_embedding_idx 
  on documents using ivfflat (embedding vector_cosine_ops)
  with (lists = 100);

create index if not exists documents_metadata_idx 
  on documents using gin (metadata);
```

### 2. Create the SPLADE search function

```sql
create or replace function splade_match(
  query_sparse jsonb,
  match_count int default 10
)
returns table (
  id bigint,
  content text,
  metadata jsonb,
  score float
)
language plpgsql
as $$
begin
  return query
  select 
    d.id,
    d.content,
    d.metadata,
    (
      select sum((query_sparse->>key)::float * (value->>'weight')::float)
      from jsonb_each(d.splade)
      where query_sparse ? key
    ) as score
  from documents d
  where d.splade is not null
  order by score desc nulls last
  limit match_count;
end;
$$;
```

## 📊 Evaluation

Evaluate your RAG system using RAGAS metrics:

```bash
python tests/ragas_eval.py --limit 10
```

This generates:
- `ragas_results.csv` - Detailed per-query results
- `ragas_scores.json` - Average metric scores

**Metrics evaluated:**
- Faithfulness
- Answer Relevancy
- Context Precision
- Context Recall

## 🛠️ Development

### Run Pipeline Stages Individually

```bash
# Stage 1: Parse PDFs
python run_pipeline.py --from-stage 1

# Stage 3: Skip deduplication
python run_pipeline.py --skip-dedup

# Stage 5 only: Build SPLADE index
python run_pipeline.py --from-stage 5 --build-splade-index
```

### Testing Retrieval

```bash
python tests/test_retrieval.py
```

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Supabase** - Vector database and backend
- **Google Gemini** - LLM for generating responses
- **BGE** - Dense embedding model
- **SPLADE** - Sparse embedding for improved retrieval
- **Streamlit** - Beautiful web interface

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

---

Made with ❤️ for the Indian legal community
