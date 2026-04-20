"""
vector_store.py
───────────────
Handles two tasks:
  1. build_vector_store — embed chunks and store them in FAISS
  2. get_retriever      — return a retriever that fetches the top-k relevant chunks
"""

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


# ── Embedding model ───────────────────────────────────────────────────────────
# all-MiniLM-L6-v2 is a solid default:
#   • Small (~90 MB download, once cached)
#   • Fast on CPU
#   • Good semantic similarity for Q&A tasks
#   • Completely free — no API key needed
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_embeddings():
    """Load the HuggingFace embedding model (cached locally after first download)."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},       # change to "cuda" if GPU is available
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vector_store(chunks: list):
    """
    Convert a list of LangChain Document chunks into a FAISS vector store.

    FAISS (Facebook AI Similarity Search) stores vectors in memory and
    performs fast nearest-neighbour search — no external server needed.
    """
    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore


def get_retriever(vectorstore, k: int = 4):
    """
    Wrap the FAISS store in a LangChain retriever.

    k — number of chunks to retrieve per query (increase for longer docs,
        decrease to keep prompts short)
    """
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )
