# uv run streamlit run main.py


import os
from typing import Dict, List, Any
import streamlit as st

from backend.core import run_llm

def _format_sources(context_docs: List[Any])-> List[str]:
    return [
        str(meta.get("source") or "Unknown source")
        for doc in (context_docs or [])
        if (meta := (getattr(doc, "metadata", {}))) is not None
    ]


st.set_page_config(
    page_title="Langchain Documentation Helper",
    page_icon="📚",
    layout="centered",
    initial_sidebar_state="expanded",
)


st.title("📚 Langchain Documentation Helper 🛠️")

with st.sidebar:
    st.header("Session")
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.pop("messages", None)
        st.rerun()


if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {
            "role": "assistant",
            "content": "Hello! I'm your Langchain Documentation Helper. Ask me anything about the Langchain library!",
            "sources": [""]
        }
    ]

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["sources"]:
            with st.expander("Sources"):
                st.markdown("\n".join(f"- {source}" for source in msg["sources"]))
        
    
    
prompt = st.chat_input("Ask question aboutLangchain:")
if prompt:
    st.session_state["messages"].append({"role": "user", "content": prompt, "sources": []})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking... 💭"):
                result: Dict[str, Any] = run_llm(prompt)
                answer = str(result.get("answer","")).strip() or "(No answer returened)"
                sources = _format_sources(result.get("context", []))
            st.markdown(answer)
            if sources:
                with st.expander("Sources"):
                    st.markdown("\n".join(f"- {source}" for source in sources))
            
            st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
                
        except Exception as e:
            st.error(f"Error: {e}")
            st.session_state["messages"].append({"role": "assistant", "content": f"Error: {e}", "sources": []})

    

