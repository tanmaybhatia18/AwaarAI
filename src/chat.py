
import ollama
import time
from retrieve import retrieve

client = ollama.Client()


def ask_question(question):

    total_start = time.perf_counter()

    # STEP 1: Retrieval
    print("\n[1/3] Searching PDF...", flush=True)

    retrieval_start = time.perf_counter()

    results = retrieve(question, top_k=3)

    retrieval_time = time.perf_counter() - retrieval_start

    if not results:
        return "No relevant information found."

    print(
        f"Retrieved {len(results)} chunks "
        f"in {retrieval_time:.2f}s"
    )

    # STEP 2: Prepare compact context
    context_parts = []

    for result in results:
        context_parts.append(
            f"Page {result['page']}:\n"
            f"{result['text'][:1000]}"
        )

    context = "\n\n".join(context_parts)

    print("\n[2/3] Generating answer...\n", flush=True)
    print("ANSWER:\n", flush=True)

    # STEP 3: Generate answer
    generation_start = time.perf_counter()

    first_token = None
    answer = ""
    stats = {}

    try:
        response = client.chat(
            model="llama3.2",

            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a PDF assistant. "
                        "Answer using only the supplied PDF context. "
                        "Do not invent facts. "
                        "Mention page numbers. "
                        "Be accurate and concise."
                    )
                },
                {
                    "role": "user",
                    "content": (
                        f"PDF CONTEXT:\n{context}\n\n"
                        f"QUESTION: {question}"
                    )
                }
            ],

            stream=True,
            keep_alive="10m",

            options={
                "num_predict": 120,
                "num_ctx": 2048,
                "temperature": 0.2
            }
        )

        for chunk in response:

            content = chunk["message"]["content"]

            if content:

                if first_token is None:
                    first_token = time.perf_counter()

                print(content, end="", flush=True)
                answer += content

            # Capture final Ollama statistics
            if chunk.get("done"):
                stats = chunk

        print("\n")

        generation_time = (
            time.perf_counter() - generation_start
        )

        total_time = (
            time.perf_counter() - total_start
        )

        print("=" * 45)
        print("[3/3] Answer completed!")
        print("=" * 45)

        if first_token:
            print(
                "Time to first token:",
                f"{first_token - generation_start:.2f}s"
            )

        print(f"Retrieval time: {retrieval_time:.2f}s")
        print(f"Generation time: {generation_time:.2f}s")
        print(f"Total time: {total_time:.2f}s")

        # Ollama internal timings (nanoseconds)
        print("\n--- Ollama Performance Statistics ---")

        for key, label in [
            ("load_duration", "Model load time"),
            ("prompt_eval_duration", "Prompt processing time"),
            ("eval_duration", "Token generation time"),
        ]:

            if key in stats:
                print(
                    f"{label}: "
                    f"{stats[key] / 1e9:.2f}s"
                )

        if stats.get("eval_count") and stats.get("eval_duration"):
            speed = (
                stats["eval_count"] /
                (stats["eval_duration"] / 1e9)
            )

            print(f"Generation speed: {speed:.2f} tokens/sec")

        return answer

    except Exception as e:
        print("\nError:", str(e))
        return "Error generating answer."


if __name__ == "__main__":

    print("=" * 45)
    print("          PDF RAG CHATBOT")
    print("=" * 45)

    print("\nType 'exit' to close.")what

    while True:

        question = input("\nAsk your PDF: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("Chatbot closed.")
            break

        if not question:
            continue

        ask_question(question)
