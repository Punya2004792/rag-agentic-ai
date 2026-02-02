from rag_pipeline import RAGPipeline

PDF_PATH = "data/Ebook-Agentic-AI.pdf"

rag = RAGPipeline(PDF_PATH)
rag.ingest()

# Question to test
question = "What is Agentic AI?"

# Get response (make sure your RAGPipeline can return source docs)
response = rag.query(question, return_source_documents=True)

print("\n=== QUESTION ===")
print(question)

# Check if source documents are returned
if "source_documents" in response:
    print("\n=== RETRIEVED CONTEXT ===")
    for i, doc in enumerate(response["source_documents"]):
        print(f"\n--- Document {i+1} ---")
        print(doc.page_content[:500])  # first 500 chars for readability
else:
    print("\nNo source documents returned.")

print("\n=== FINAL ANSWER ===")
print(response["answer"])

print("\n=== CONFIDENCE ===")
print(response.get("confidence", "N/A"))
