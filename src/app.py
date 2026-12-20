
import re
import time
import numpy as np
import faiss
import ollama
import gradio as gr
import os
from google import genai

from pypdf import PdfReader


# ==========================================
# CONFIGURATION
# ==========================================

EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2"

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
BATCH_SIZE = 32
TOP_K = 3

client = ollama.Client()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

gemini_client = (
    genai.Client(api_key=GEMINI_API_KEY)
    if GEMINI_API_KEY
    else None
)

USE_GEMINI = gemini_client is not None

# Global RAG database
documents={}
selected_document=None
rag_index = None
rag_chunks = []
document_name = None


# ==========================================
# STEP 1: EXTRACT PDF TEXT
# ==========================================

def extract_pdf(file_path):

    reader = PdfReader(file_path)
    chunks = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""
        text = re.sub(r"\s+", " ", text).strip()

        words = text.split()

        if not words:
            continue

        step = 250  # 300 words - 50 overlap

        for start in range(0, len(words), step):

            chunk_words = words[start:start + 300]

            chunks.append({
                "text": " ".join(chunk_words),
                "page": page_number
            })

    return chunks
# ==========================================
# STEP 2: GENERATE EMBEDDINGS
# ==========================================


def generate_embeddings(texts, progress=None):
    all_embeddings = []

    batch_size = 16
    total_batches = (len(texts) + batch_size - 1) // batch_size

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]

        if USE_GEMINI:
            response = gemini_client.models.embed_content(
                model="gemini-embedding-001",
                contents=batch,
                config={
                    "task_type": "RETRIEVAL_DOCUMENT",
                    "output_dimensionality": 768
                }
            )

            batch_embeddings = [
                item.values for item in response.embeddings
            ]

        else:
            response = client.embed(
                model=EMBED_MODEL,
                input=batch,
                keep_alive="10m"
            )

            batch_embeddings = response["embeddings"]

        all_embeddings.extend(batch_embeddings)

        batch_number = i // batch_size + 1

        print(
            f"Embedding batch: {batch_number}/{total_batches}",
            flush=True
        )

        if progress is not None:
            progress(
                batch_number / total_batches,
                desc=f"Generating embeddings: {batch_number}/{total_batches}"
            )

    return np.array(all_embeddings, dtype="float32")


# ==========================================
# STEP 3: UPLOAD AND PROCESS PDF
# ==========================================

def process_pdf(file_path, progress=gr.Progress()):
    # Handle Gradio uploaded file formats
    if isinstance(file_path, list):
        file_path = file_path[0] if file_path else None

    if isinstance(file_path, dict):
        file_path = file_path.get("path") or file_path.get("name")

    elif hasattr(file_path, "path"):
        file_path = file_path.path

    elif hasattr(file_path, "name"):
        file_path = file_path.name

    if not file_path:
        return "Please upload a PDF first."

    global rag_index, rag_chunks, document_name
    if isinstance(file_path, list):
        file_path = file_path[0] if file_path else None

    if not file_path:
        return "Please upload a PDF first."

    if not file_path:
        return "Please upload a PDF first."

    try:

        total_start = time.time()

        # STEP 1: Extract PDF
        print("\n[1/3] Extracting PDF...", flush=True)

        start = time.time()

        reader = PdfReader(file_path)

        pages = len(reader.pages)

        chunks = extract_pdf(file_path)

        extraction_time = time.time() - start

        if not chunks:
            return "No readable text found in PDF."

        print(f"Pages: {pages}")
        print(f"Chunks: {len(chunks)}")
        print(f"Extraction time: {extraction_time:.2f}s")

        # STEP 2: Generate embeddings
        print("\n[2/3] Generating embeddings...", flush=True)

        start = time.time()

        texts = [chunk["text"] for chunk in chunks]

        embeddings = generate_embeddings(
            texts,
            progress
        )
        print("EMBEDDING TYPE:", type(embeddings), flush=True)
        print("EMBEDDING IS NONE:", embeddings is None, flush=True)

        if embeddings is not None:
            print("EMBEDDING SHAPE:", embeddings.shape, flush=True)

        embedding_time = time.time() - start

        # STEP 3: Build FAISS
        print("\n[3/3] Building FAISS index...", flush=True)

        start = time.time()

        new_index = faiss.IndexFlatL2(
            embeddings.shape[1]
        )

        new_index.add(embeddings)

        index_time = time.time() - start

        # Update active database only after success
        rag_index = new_index
        rag_chunks = chunks

        document_name = file_path.split("/")[-1].split("\\")[-1]

        total_time = time.time() - total_start

        print("\n========== PERFORMANCE ==========")
        print(f"Extraction: {extraction_time:.2f}s")
        print(f"Embedding: {embedding_time:.2f}s")
        print(f"FAISS: {index_time:.4f}s")
        print(f"Total: {total_time:.2f}s")
        print("=================================")

        return (
            f"PDF processed successfully!\n\n"
            f"Document: {document_name}\n"
            f"Pages: {len(PdfReader(file_path).pages)}\n"
            f"Ready to chat!"
        )

    except Exception as e:

        print("PDF processing error:", str(e))

        return f"Error processing PDF: {str(e)}"
# ==========================================
# STEP 4: RETRIEVE RELEVANT CHUNKS
# ==========================================


def retrieve(question, top_k=TOP_K):

    if rag_index is None:
        return []

    # Use the same embedding provider used to process the PDF
    if USE_GEMINI:
        response = gemini_client.models.embed_content(
            model="gemini-embedding-001",
            contents=question,
            config={
                "task_type": "RETRIEVAL_QUERY",
                "output_dimensionality": 768
            }
        )

        query_embedding = np.array(
            [response.embeddings[0].values],
            dtype="float32"
        )

    else:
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


# ==========================================
# STEP 5: GENERATE ANSWER
# ==========================================

def generate_answer(question):
    results = retrieve(question)

    if not results:
        yield "No relevant information found in the PDF."
        return

    context = ""

    for result in results:
        context += (
            f"\nPage {result['page']}:\n"
            f"{result['text']}\n"
        )

    prompt = f"""
    Answer the question using ONLY the PDF context below.

    Instructions:
    1. Do not invent information.
    2. Give clear and accurate explanations.
    3. Mention relevant PDF page numbers.
    4. If the answer is not available in the PDF,
       clearly say so.
    5. Keep the answer concise but informative.

    PDF CONTEXT:
    {context}

    QUESTION:
    {question}
    """

    answer = ""

    if USE_GEMINI:
        response_stream = (
            gemini_client.models.generate_content_stream(
                model="gemini-3.8-flash",
                contents=prompt,
                config={
                    "temperature": 0.2,
                    "max_output_tokens": 180
                }
            )
        )

        if response_stream is None:
            yield "Gemini returned an empty response."
            return

        for chunk in response_stream:
            if chunk.text:
                answer += chunk.text
                yield answer

    else:
        response_stream = client.chat(
            model=LLM_MODEL,
            messages=[
                {"role": "user", "content": prompt}
            ],
            stream=True,
            keep_alive="10m",
            options={
                "num_predict": 180,
                "num_ctx": 2048,
                "temperature": 0.2
            }
        )

        for chunk in response_stream:
            content = chunk["message"]["content"]

            if content:
                answer += content
                yield answer
# ==========================================
# STEP 6: CHAT FUNCTION
# ==========================================

def respond(message, history):

    global rag_index

    history = list(history or [])

    message = (message or "").strip()

    if not message:
        yield history, ""
        return

    history.append({
        "role": "user",
        "content": message
    })

    if rag_index is None:

        history.append({
            "role": "assistant",
            "content": "Please upload and process a PDF first."
        })

        yield history, ""
        return

    # Add empty assistant message
    history.append({
        "role": "assistant",
        "content": ""
    })

    try:

        # Stream generated answer
        for partial_answer in generate_answer(message):

            history[-1]["content"] = partial_answer

            yield history, ""

    except Exception as e:

        print("Chat error:", str(e))

        history[-1]["content"] = (
            f"Error generating answer: {str(e)}"
        )

        yield history, ""


# ==========================================
# STEP 7: CLEAR CHAT
# ==========================================

def clear_chat():

    return [], ""


# ==========================================
# STEP 8: GRADIO 6 INTERFACE
# ==========================================


custom_css = """
/* Main background */
.gradio-container {
    background: #FFF7F9 !important;
    color: #493943 !important;
}

/* General text */
.gradio-container label,
.gradio-container p,
.gradio-container h1,
.gradio-container h2,
.gradio-container h3,
.gradio-container span,
.gradio-container .prose {
    color: #493943 !important;
}

/* Header */
#main-title {
    background: linear-gradient(135deg, #F7D5DE, #EBC9E8) !important;
    border-radius: 22px;
    padding: 30px;
    text-align: center;
    margin-bottom: 25px;
}

#main-title h1 {
    color: #493943 !important;
    font-size: 36px;
}

#main-title p {
    color: #725866 !important;
}

/* Cards and panels */
.gradio-container .block {
    background: #FFFFFF !important;
    border: 1px solid #F1DCE3 !important;
    border-radius: 14px !important;
}

/* Upload area */
.gradio-container input,
.gradio-container textarea {
    background: #FFFFFF !important;
    color: #493943 !important;
    border: 1px solid #EBD5DE !important;
}

/* Chat area */
.gradio-container .chatbot {
    background: #FFFFFF !important;
    color: #493943 !important;
}

.gradio-container .message {
    color: #493943 !important;
}

/* Buttons */
.gradio-container button {
    border-radius: 12px !important;
}

.gradio-container button.primary {
    background: #E8A5B5 !important;
    color: #FFFFFF !important;
    border: none !important;
}

.gradio-container button.primary:hover {
    background: #D98FA4 !important;
}

/* Footer */
footer {
    display: none !important;
}
/* Chat window light theme */
#chatbot,
#chatbot .message-wrap,
#chatbot .message {
    background: #ffffff !important;
    color: #1e293b !important;
}

#chatbot * {
    color: #1e293b !important;
}

/* Input fields */
textarea,
input {
    background: #ffffff !important;
    color: #1e293b !important;
}

/* Chatbot panel */
.gradio-container {
    background: #F8FAFC !important;
    color: #1e293b !important;
}
"""
with gr.Blocks(css=custom_css) as demo:

    gr.HTML("""
        <div id="main-title">
            <h1>AwaarAI</h1>
            <p>Your PDF, our solution.</p>
        </div>
    """)

    with gr.Row():

        with gr.Column(scale=1):
            gr.Markdown("### 📄 Upload Document")

            pdf_file = gr.File(
                label="Choose your PDF",
                file_types=[".pdf"],
                file_count="multiple",
                type="filepath"
            )

            upload_button = gr.Button(
                "Process PDF",
                variant="primary"
            )

            status = gr.Textbox(
                label="Document Status",
                value="No PDF uploaded.",
                interactive=False,
                lines=5
            )

        with gr.Column(scale=3):
            gr.Markdown("### 💬 Chat with your document")

            chatbot = gr.Chatbot(
                label="Conversation",
                elem_id="chatbot"
            )

            message = gr.Textbox(
                label="Your question",
                placeholder="Ask something about your PDF...",
                lines=2
            )

            with gr.Row():
                send_button = gr.Button(
                    "Send",
                    variant="primary"
                )

                clear_button = gr.Button(
                    "Clear Chat"
                )

    upload_button.click(
        fn=process_pdf,
        inputs=[pdf_file],
        outputs=[status]
    )

    send_button.click(
        fn=respond,
        inputs=[message, chatbot],
        outputs=[chatbot, message]
    )

    message.submit(
        fn=respond,
        inputs=[message, chatbot],
        outputs=[chatbot, message]
    )

    clear_button.click(
        fn=clear_chat,
        inputs=[],
        outputs=[chatbot, message]
    )


if __name__ == "__main__":

    demo.queue()

    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT",7862)),
        share=False
    )
