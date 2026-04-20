"""
RAG Chatbot — Full Retrieval-Augmented Generation system
Built with: Streamlit · LangChain · Groq · FAISS · HuggingFace Embeddings
"""

import streamlit as st
from document_processor import extract_text, chunk_text
from vector_store import build_vector_store, get_retriever
from rag_chain import build_rag_chain
from langchain_core.messages import HumanMessage, AIMessage

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="📚",
    layout="wide",
)

st.title("📚 RAG Chatbot")
st.markdown("Upload documents · Ask questions · Get answers grounded in your content")

# ── Sidebar — Settings & Upload ───────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input("Groq API Key", type="password",
                            help="Get a free key at console.groq.com")

    model_name = st.selectbox(
        "LLM Model",
        ["llama-3.1-8b-instant", "llama-3.1-70b-versatile", "gemma2-9b-it"],
    )

    st.divider()
    st.header("📄 Upload Documents")

    uploaded_files = st.file_uploader(
        "Upload PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )

    if st.button("🔨 Process Documents", disabled=not uploaded_files):
        if not uploaded_files:
            st.warning("Please upload at least one file.")
        else:
            with st.spinner("Extracting text..."):
                all_text = ""
                for f in uploaded_files:
                    all_text += extract_text(f) + "\n\n"

            with st.spinner("Chunking text..."):
                chunks = chunk_text(all_text)
                st.session_state.chunks = chunks

            with st.spinner("Building vector store (first run downloads embeddings ~90MB)..."):
                vectorstore = build_vector_store(chunks)
                st.session_state.vectorstore = vectorstore

            st.success(f"✅ Processed {len(uploaded_files)} file(s) → {len(chunks)} chunks")

    # Show status
    if "vectorstore" in st.session_state:
        st.info(f"🟢 Vector store ready · {len(st.session_state.chunks)} chunks indexed")
    else:
        st.warning("⚠️ No documents processed yet")

    st.divider()

    show_context = st.toggle("Show retrieved context", value=False)

    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

# ── Session state defaults ────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []   # list of HumanMessage / AIMessage

# ── Main chat area ────────────────────────────────────────────────────────────
if not api_key:
    st.info("👈 Enter your Groq API key in the sidebar to begin.")
    st.stop()

if "vectorstore" not in st.session_state:
    st.info("👈 Upload and process documents in the sidebar to enable RAG.")
    st.stop()

# Build chain (cached per api_key + model combination)
@st.cache_resource
def get_chain(api_key, model_name):
    return build_rag_chain(api_key, model_name)

chain = get_chain(api_key, model_name)
retriever = get_retriever(st.session_state.vectorstore)

# Render chat history
for msg in st.session_state.chat_history:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.write(msg.content)

# New question input
if question := st.chat_input("Ask a question about your documents..."):

    # Show user message
    with st.chat_message("user"):
        st.write(question)

    # Retrieve relevant chunks
    relevant_docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in relevant_docs)

    # Optionally show retrieved context
    if show_context:
        with st.expander("📎 Retrieved context", expanded=False):
            for i, doc in enumerate(relevant_docs, 1):
                st.markdown(f"**Chunk {i}:**")
                st.text(doc.page_content[:500] + ("..." if len(doc.page_content) > 500 else ""))
                st.divider()

    # Build the full input for the chain
    chain_input = {
        "context": context,
        "question": question,
        "history": st.session_state.chat_history,
    }

    # Stream response
    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_response = ""

        try:
            for chunk in chain.stream(chain_input):
                full_response += chunk
                placeholder.markdown(full_response + "▌")
            placeholder.markdown(full_response)

            # Save to history
            st.session_state.chat_history.append(HumanMessage(content=question))
            st.session_state.chat_history.append(AIMessage(content=full_response))

        except Exception as e:
            st.error(f"Error: {e}")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("Built with LangChain · Groq · FAISS · HuggingFace Embeddings · Streamlit")
