"""
LangChain Streamlit Chatbot with Conversational Memory
Uses Streamlit session state to store and pass full chat history to the LLM.
"""

import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="LangChain Chatbot with Memory", page_icon="🚀")
st.title("🚀 LangChain Chat with Groq")
st.markdown("Conversational memory powered by Streamlit session state!")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")

    api_key = st.text_input("GROQ API KEY", type="password",
                            help="Get free API at console.groq.com")

    model_name = st.selectbox(
        "Model",
        ["llama-3.1-8b-instant", "llama-3.1-70b-versatile", "gemma2-9b-it"],
        index=0
    )

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# ── Session state: single source of truth for history ────────────────────────
# Each entry is a LangChain message object (HumanMessage / AIMessage).
if "messages" not in st.session_state:
    st.session_state.messages = []

# ── LLM + prompt (cached so it isn't rebuilt on every rerun) ─────────────────
@st.cache_resource
def get_chain(api_key: str, model_name: str):
    if not api_key:
        return None

    llm = ChatGroq(
        groq_api_key=api_key,
        model_name=model_name,
        temperature=0.7,
        streaming=True,
    )

    # MessagesPlaceholder injects the full history into the prompt.
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant powered by Groq. "
                   "Answer questions clearly and concisely."),
        MessagesPlaceholder(variable_name="history"),  # ← memory lives here
        ("human", "{question}"),
    ])

    return prompt | llm | StrOutputParser()


chain = get_chain(api_key, model_name)

# ── Main chat area ────────────────────────────────────────────────────────────
if not chain:
    st.warning("Please enter your Groq API key in the sidebar to start chatting!")
    st.markdown("[Get your free API key here](https://console.groq.com)")

else:
    # Render existing history
    for msg in st.session_state.messages:
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        with st.chat_message(role):
            st.write(msg.content)

    # Accept new input
    if question := st.chat_input("Ask me anything"):
        # Show the user bubble immediately
        with st.chat_message("user"):
            st.write(question)

        # Stream the assistant reply
        with st.chat_message("assistant"):
            placeholder = st.empty()
            full_response = ""

            try:
                for chunk in chain.stream({
                    "history": st.session_state.messages,  # ← pass full history
                    "question": question,
                }):
                    full_response += chunk
                    placeholder.markdown(full_response + "▌")

                placeholder.markdown(full_response)

                # Persist both turns as LangChain message objects
                st.session_state.messages.append(HumanMessage(content=question))
                st.session_state.messages.append(AIMessage(content=full_response))

            except Exception as e:
                st.error(f"Error: {str(e)}")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### Try these examples:")
col1, col2 = st.columns(2)
with col1:
    st.markdown("- What is LangChain?")
    st.markdown("- Write a haiku about AI")
with col2:
    st.markdown("- How do I learn programming?")
    st.markdown("- Explain that in simpler terms")   # tests memory!

st.markdown("---")
st.markdown("Built with LangChain & Groq | Experience the speed!")
