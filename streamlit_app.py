"""
Chat UI with streaming responses and per-document filtering.

Usage:
    streamlit run streamlit_app.py
"""

import streamlit as st

from src.rag import RagEngine

st.set_page_config(page_title="RAG PDF Assistant", page_icon="📄")
st.title("📄 RAG PDF Assistant")
st.caption("Ask questions about the PDFs you've indexed. Hybrid search + reranking under the hood.")


@st.cache_resource
def load_engine():
    return RagEngine()


try:
    engine = load_engine()
except (FileNotFoundError, RuntimeError) as e:
    st.error(str(e))
    st.stop()

with st.sidebar:
    st.subheader("Filter by document")
    selected_sources = st.multiselect(
        "Limit retrieval to specific PDFs (optional)",
        options=engine.available_sources,
        default=[],
    )
    st.caption(f"{len(engine.available_sources)} document(s) indexed.")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {"role", "content", "sources"}

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    page = f", p.{s.page}" if s.page else ""
                    st.markdown(f"**{s.file}{page}**  \n{s.snippet}")

if question := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    history = [
        (st.session_state.messages[i]["content"], st.session_state.messages[i + 1]["content"])
        for i in range(0, len(st.session_state.messages) - 1, 2)
        if i + 1 < len(st.session_state.messages)
    ][-5:]

    with st.chat_message("assistant"):
        placeholder = st.empty()
        collected = []
        final_sources = []
        for chunk in engine.ask_stream(question, chat_history=history, sources=selected_sources or None):
            if isinstance(chunk, str):
                collected.append(chunk)
                placeholder.write("".join(collected))
            else:
                final_sources = chunk
        answer_text = "".join(collected)
        if final_sources:
            with st.expander("Sources"):
                for s in final_sources:
                    page = f", p.{s.page}" if s.page else ""
                    st.markdown(f"**{s.file}{page}**  \n{s.snippet}")

    st.session_state.messages.append(
        {"role": "assistant", "content": answer_text, "sources": final_sources}
    )
