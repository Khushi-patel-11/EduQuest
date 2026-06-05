import os
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from typing import List
from backend.rag.embeddings import get_embedding_model

def create_vector_store(documents: List[Document], folder_path: str) -> FAISS:
    """
    Creates a FAISS index from the provided list of LangChain Document objects 
    and saves it locally to the specified folder path.
    """
    embeddings = get_embedding_model()
    db = FAISS.from_documents(documents, embeddings)
    
    # Ensure the parent directory exists
    os.makedirs(folder_path, exist_ok=True)
    db.save_local(folder_path)
    return db

def load_vector_store(folder_path: str) -> FAISS:
    """
    Loads a FAISS index from the specified local folder path.
    """
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"Vector store not found at {folder_path}")
        
    embeddings = get_embedding_model()
    # allow_dangerous_deserialization=True is safe here as index is generated locally
    db = FAISS.load_local(folder_path, embeddings, allow_dangerous_deserialization=True)
    return db
