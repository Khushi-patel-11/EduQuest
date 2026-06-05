from langchain_community.embeddings import HuggingFaceEmbeddings

_embeddings = None

def get_embedding_model():
    """
    Initializes and returns the HuggingFaceEmbeddings model.
    Uses all-MiniLM-L6-v2.
    """
    global _embeddings
    if _embeddings is None:
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
        # Using CPU by default for stability on local machines
        _embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={'device': 'cpu'}
        )
    return _embeddings
