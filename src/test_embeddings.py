import ollama

response = ollama.embed(
    model="nomic-embed-text",
    input="This is a test sentence for our PDF RAG chatbot."
)

embedding = response["embeddings"][0]

print("Embedding generated successfully!")
print("Vector dimensions:", len(embedding))
print("First 5 values:", embedding[:5])