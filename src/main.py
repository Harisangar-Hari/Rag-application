from pdf_loader import load_pdf
from chunker import chunk_documents
from embedder import create_embeddings
from rag_pipeline import get_rag_chain

PDF_PATH = "data/hr_policy.pdf"

def build_vector_db():
    docs = load_pdf(PDF_PATH)
    chunks = chunk_documents(docs)
    create_embeddings(chunks)
    print("✅ Vector DB created successfully!")

def chat():
    qa = get_rag_chain()
    print("🤖 HR Policy Chatbot (type 'exit' to quit)")
    
    while True:
        query = input("\nYou: ")
        if query.lower() == "exit":
            break
        answer = qa.run(query)
        print("Bot:", answer)

if __name__ == "__main__":
    build_vector_db()   # run once
    chat()
