"""
document_processor.py
─────────────────────
Handles two tasks:
  1. extract_text  — reads PDF or TXT files uploaded via Streamlit
  2. chunk_text    — splits the raw text into overlapping chunks for embedding
"""

import io
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter


def extract_text(uploaded_file) -> str:
    """
    Extract plain text from a Streamlit UploadedFile object.
    Supports PDF and TXT files.
    """
    filename = uploaded_file.name.lower()

    if filename.endswith(".pdf"):
        # Read bytes from the uploaded file and parse with pypdf
        pdf_bytes = io.BytesIO(uploaded_file.read())
        reader = PdfReader(pdf_bytes)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:                    # some pages may have no text (images)
                text += page_text + "\n"
        return text

    elif filename.endswith(".txt"):
        return uploaded_file.read().decode("utf-8", errors="ignore")

    else:
        raise ValueError(f"Unsupported file type: {uploaded_file.name}")


def chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list:
    """
    Split a long string into smaller, overlapping chunks.

    chunk_size    — max characters per chunk (~250 tokens)
    chunk_overlap — how many characters are shared between adjacent chunks
                    (overlap helps preserve context at chunk boundaries)

    Returns a list of LangChain Document objects.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # Try to split on paragraph breaks first, then sentences, then words
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.create_documents([text])
    return chunks
