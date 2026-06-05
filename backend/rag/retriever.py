from backend.rag.vector_store import load_vector_store
from langchain_core.documents import Document
from typing import List

def retrieve_context(vector_store_path: str, query: str = None, k: int = 10) -> List[Document]:
    """
    Retrieves up to k document chunks.
    - If a non-empty query is provided, performs similarity search.
    - If no query is provided, samples k chunks uniformly across the entire 
      document to ensure full coverage of the PDF content.
    """
    db = load_vector_store(vector_store_path)
    
    if query and query.strip():
        return db.similarity_search(query, k=k)
    
    # Retrieve all docs from the FAISS docstore dictionary to sample uniformly
    try:
        # LangChain FAISS uses docstore._dict internally to store Document objects
        all_docs = list(db.docstore._dict.values())
    except Exception:
        # Fallback if internal structure is different or empty
        return db.similarity_search("educational content", k=k)
        
    if not all_docs:
        return []
        
    if len(all_docs) <= k:
        return all_docs
        
    # Sample k documents uniformly
    step = len(all_docs) / k
    sampled_docs = []
    for i in range(k):
        idx = int(i * step)
        if idx < len(all_docs):
            sampled_docs.append(all_docs[idx])
            
    # Ensure we return at most k documents
    return sampled_docs[:k]
