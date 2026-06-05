from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from typing import List, Dict, Any

def split_text_into_chunks(text: str, metadata: Dict[str, Any] = None) -> List[Document]:
    """
    Splits text into a list of LangChain Document objects.
    Each document will have the chunk text and the provided metadata.
    """
    if metadata is None:
        metadata = {}
        
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=150
    )
    # create_documents expects a list of texts and a list of metadata dicts
    docs = text_splitter.create_documents([text], metadatas=[metadata])
    return docs
