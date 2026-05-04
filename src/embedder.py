from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS
import os

DB_PATH = "db/faiss_index"
 
def create_embeddings(chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    db = FAISS.from_documents(chunks, embeddings)
    os.makedirs(DB_PATH, exist_ok=True)
    db.save_local(DB_PATH)
    return db

def load_embeddings():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)
