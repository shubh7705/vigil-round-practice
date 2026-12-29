import os
import requests
import streamlit as st

DEFAULT_BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="Document RAG Chatbot", page_icon="📄", layout="wide")
st.title("📄 Document RAG Chatbot (HyDE)")
st.caption("Upload a PDF and ask questions powered by HyDE + FAISS, Gemini Embeddings, and OpenRouter.")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploaded_doc" not in st.session_state:
    st.session_state.uploaded_doc = None

with st.sidebar:
    st.header("Configuration")
    backend_url = st.text_input("FastAPI Backend URL", value=DEFAULT_BACKEND_URL).rstrip("/")

    st.divider()
    st.header("Upload PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

    if uploaded_file is not None and st.button("Process PDF", use_container_width=True):
        with st.spinner("Uploading and indexing PDF..."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                response = requests.post(f"{backend_url}/upload", files=files, timeout=120)
                if response.status_code == 200:
                    data = response.json()
                    st.session_state.uploaded_doc = {
                        "filename": data["filename"],
                        "chunks": data["chunks"],
                    }
                    st.session_state.messages = []
                    st.success(f"Indexed `{data['filename']}` ({data['chunks']} chunks).")
                else:
                    detail = response.json().get("detail", response.text)
                    st.error(f"Upload failed: {detail}")
            except requests.RequestException as exc:
                st.error(f"Could not connect to backend: {exc}")

    if st.session_state.uploaded_doc:
        st.info(
            f"**Active Document:** {st.session_state.uploaded_doc['filename']}\n\n"
            f"**Chunks:** {st.session_state.uploaded_doc['chunks']}"
        )

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

def render_assistant_details(answer: str, hypothetical_answer: str = "", sources: list = None) -> None:
    """Render actual answer, HyDE hypothetical (fake) answer, and retrieved sources."""
    st.markdown("### Actual Answer")
    st.markdown(answer)

    if hypothetical_answer:
        with st.expander("Hypothetical Answer (HyDE / Fake Answer)", expanded=True):
            st.markdown(hypothetical_answer)

    if sources:
        with st.expander("Sources (Retrieved Context)", expanded=True):
            for idx, src in enumerate(sources, start=1):
                st.markdown(f"**Source {idx}**")
                st.text(src)


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and "hypothetical_answer" in msg:
            render_assistant_details(
                answer=msg["content"],
                hypothetical_answer=msg.get("hypothetical_answer", ""),
                sources=msg.get("sources", []),
            )
        else:
            st.markdown(msg["content"])

if prompt := st.chat_input("Ask a question about your PDF..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Generating HyDE query and retrieving answer..."):
            try:
                response = requests.post(
                    f"{backend_url}/query",
                    json={"question": prompt},
                    timeout=120,
                )
                if response.status_code == 200:
                    data = response.json()
                    hypothetical_answer = data.get("hypothetical_answer", "")
                    answer = data["answer"]
                    sources = data.get("sources", [])
                    render_assistant_details(
                        answer=answer,
                        hypothetical_answer=hypothetical_answer,
                        sources=sources,
                    )
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "hypothetical_answer": hypothetical_answer,
                            "sources": sources,
                        }
                    )
                else:
                    detail = response.json().get("detail", response.text)
                    error_msg = f"Error: {detail}"
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})
            except requests.RequestException as exc:
                error_msg = f"Could not connect to backend at `{backend_url}`: {exc}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
