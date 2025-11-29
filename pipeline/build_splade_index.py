# build_splade_index.py
import os
import json
from pathlib import Path
from supabase import create_client
from dotenv import load_dotenv

load_dotenv()

supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))

print("📥 Fetching SPLADE vectors from Supabase (with pagination)...")

# Pagination settings
PAGE_SIZE = 1000
offset = 0
all_rows = []

# Fetch all documents in batches
while True:
    print(f"  → Fetching batch (offset: {offset})...")
    
    batch = supabase.table("documents").select(
        "id, splade"
    ).range(offset, offset + PAGE_SIZE - 1).execute().data
    
    if not batch:
        break
    
    all_rows.extend(batch)
    print(f"     Got {len(batch)} documents (total: {len(all_rows)})")
    
    # If we got fewer than PAGE_SIZE, we've reached the end
    if len(batch) < PAGE_SIZE:
        break
    
    offset += PAGE_SIZE

print(f"\n✅ Fetched {len(all_rows)} documents total")

# Build index (skip documents without SPLADE embeddings)
index = {}
skipped = 0

for row in all_rows:
    if row.get("splade"):
        index[str(row["id"])] = row["splade"]
    else:
        skipped += 1

if skipped > 0:
    print(f"⚠️  Skipped {skipped} documents without SPLADE embeddings")

print(f"  → Built index with {len(index)} SPLADE vectors")

# Ensure directory exists
Path("local_cache").mkdir(exist_ok=True)

# Save to file
with open("local_cache/splade_index.json", "w", encoding="utf-8") as f:
    json.dump(index, f)

file_size_mb = Path("local_cache/splade_index.json").stat().st_size / (1024 * 1024)

print(f"\n✅ SPLADE index saved → local_cache/splade_index.json")
print(f"   File size: {file_size_mb:.2f} MB")
print(f"   Documents: {len(index)}")
