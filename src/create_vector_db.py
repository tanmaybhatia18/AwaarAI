
import os
import pickle
import numpy as np
import faiss
import ollama
from pathlib import Path

# Locate project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

# Load saved chunks
with open(DATA_DIR / "chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

print("Chunks loaded:", len(chunks))

# Extract text
texts = [chunk["text"] for chunk in chunks]


# Generate embeddings using Ollama in batches

client = ollama.Client()

batch_size = 32
all_embeddings = []

total_batches = (len(texts) + batch_size - 1) // batch_size

for start in range(0, len(texts), batch_size):

    batch = texts[start:start + batch_size]

    response = client.embed(
        model="nomic-embed-text",
        input=batch
    )

    all_embeddings.extend(response["embeddings"])

    batch_number = (start // batch_size) + 1

    print(f"Batch {batch_number}/{total_batches} completed")

embeddings = np.array(
    all_embeddings,
    dtype="float32"
)

print("Embeddings generated:", embeddings.shape)


# Create FAISS index
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

print("FAISS index created!")
print("Total vectors:", index.ntotal)

# Save FAISS database
faiss.write_index(
    index,
    str(DATA_DIR / "faiss_index.bin")
)

print("FAISS database saved successfully!")
