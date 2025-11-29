import os
import json
from dotenv import load_dotenv
from supabase import create_client, Client
import sys
from pathlib import Path

# Add parent directory to path for utils import
sys.path.insert(0, str(Path(__file__).parent.parent))

from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from utils.splade_utils import SpladeEmbedder

# Load env variables
load_dotenv()

try:
    # ---- SUPABASE CLIENT ----
    url: str = os.environ.get("SUPABASE_URL")
    key: str = os.environ.get("SUPABASE_KEY")
    supabase: Client = create_client(url, key)

    # ---- LOCAL EMBEDDING MODEL ----
    Settings.embed_model = HuggingFaceEmbedding(
        model_name="BAAI/bge-large-en-v1.5"
    )
    embed_model = Settings.embed_model

    # ---- SPLADE MODEL ----
    splade_model = SpladeEmbedder()

    # ---- LOAD DEDUPLICATED CHUNKS ----
    # Chunks are already created and deduplicated in previous stage
    with open("output/03_chunked.json", "r", encoding="utf-8") as f:
        chunks_data = json.load(f)

    # Convert to Document format for embedding
    print(f"📄 Loaded {len(chunks_data)} pre-chunked documents.")

    # ---- EMBED → UPLOAD ----

    # 1. Batch embed all chunks
    chunk_contents = [chunk["text"] for chunk in chunks_data]
    print(f"🧠 Embedding {len(chunk_contents)} chunks in batches...")
    embeddings = embed_model.get_text_embedding_batch(chunk_contents, show_progress=True)
    print("✅ Embeddings generated.")

    print(f"🧠 Generating sparse embeddings for {len(chunk_contents)} chunks...")
    sparse_embeddings = [splade_model.get_sparse_embedding(content) for content in chunk_contents]
    print("✅ Sparse embeddings generated.")

    # 2. Prepare batch for Supabase
    batch_to_upsert = []
    for i, chunk in enumerate(chunks_data):
        batch_to_upsert.append(
            {
                "content": chunk["text"],
                "embedding": embeddings[i],
                "splade": sparse_embeddings[i],
                "metadata": chunk.get("metadata", {})
            }
        )

    # 3. Upsert to Supabase in smaller batches
    supabase_batch_size = 200
    table_name = "documents"
    print(f"📦 Uploading {len(batch_to_upsert)} entries to '{table_name}' in batches of {supabase_batch_size}...")

    for i in range(0, len(batch_to_upsert), supabase_batch_size):
        batch = batch_to_upsert[i:i+supabase_batch_size]
        response = supabase.table(table_name).upsert(batch).execute()
        print(f"  -> Uploaded batch {i//supabase_batch_size + 1}")

    print(f"🎉 Done! Vector index stored in Supabase table '{table_name}'.")

except Exception as e:
    import traceback
    traceback.print_exc()
