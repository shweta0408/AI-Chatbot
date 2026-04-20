"""
rag_chain.py
────────────
Builds the LangChain pipeline that:
  1. Takes {context} (retrieved chunks) + {history} + {question}
  2. Formats them into a structured prompt
  3. Sends to Groq LLM
  4. Parses the string output
"""

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser


# ── System prompt ─────────────────────────────────────────────────────────────
# Clear instructions keep the model grounded in the documents.
SYSTEM_PROMPT = """You are a helpful assistant that answers questions based on the provided document context.

Rules:
- Answer ONLY using the information in the context below.
- If the context doesn't contain enough information to answer, say so clearly.
- Be concise and accurate.
- If the user asks a follow-up question, use the chat history to understand what they're referring to.

Context from documents:
{context}
"""


def build_rag_chain(api_key: str, model_name: str):
    """
    Build and return the RAG chain.

    Input keys expected when calling chain.stream() / chain.invoke():
      - context  : str  — concatenated retrieved chunks
      - history  : list — HumanMessage / AIMessage objects (can be empty)
      - question : str  — the user's current question

    Returns a streaming-capable LangChain chain.
    """
    llm = ChatGroq(
        groq_api_key=api_key,
        model_name=model_name,
        temperature=0.2,       # lower = more factual, less creative (good for RAG)
        streaming=True,
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="history"),   # conversational memory
        ("human", "{question}"),
    ])

    # Simple linear chain: prompt → LLM → parse to string
    chain = prompt | llm | StrOutputParser()
    return chain
