# rag_pipeline.py

from ingestion.load_pdf import load_pdf
from ingestion.chunk_text import chunk_text
from simple_vector_store import SimpleVectorStore


class RAGPipeline:
    def __init__(self, pdf_path):
        self.pdf_path = pdf_path
        self.vector_store = SimpleVectorStore()

    def ingest(self):
        text = load_pdf(self.pdf_path)
        chunks = chunk_text(text)
        self.vector_store.add_texts(chunks)

    def query(self, question):
        results = self.vector_store.search(question, top_k=3)

        if not results:
            return {
                "answer": "The document does not provide a clear answer.",
                "confidence": 0.0
            }

        answer = " ".join(r["text"] for r in results)
        confidence = sum(r["score"] for r in results) / len(results)

        return {
            "answer": answer,
            "confidence": round(confidence, 3)
        }
