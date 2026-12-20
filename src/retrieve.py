def retrieve(question, top_k=TOP_K):
    if rag_index is None:
        return []

    response = client.embed(
        model=EMBED_MODEL,
        input=question,
        keep_alive="10m"
    )

    query_embedding = np.array(
        response["embeddings"],
        dtype="float32"
    )

    distances, indices = rag_index.search(
        query_embedding,
        min(top_k, len(rag_chunks))
    )

    results = []

    for distance, idx in zip(distances[0], indices[0]):
        if idx == -1:
            continue

        results.append({
            "text": rag_chunks[idx]["text"],
            "page": rag_chunks[idx]["page"],
            "distance": float(distance)
        })

    return results