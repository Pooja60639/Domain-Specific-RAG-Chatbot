import streamlit as st
from rag_pipeline import build_vector_store, answer_question

st.set_page_config(page_title="Domain RAG Chatbot", page_icon="📚", layout="wide")
st.title("📚 Domain-Specific RAG Chatbot")
st.caption("Ask questions about your uploaded PDFs. Answers are grounded in retrieved document passages.")

with st.sidebar:
    st.header("Upload documents")
    uploads = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Each PDF must be 20 MB or smaller."
    )
    process = st.button("Process Documents", type="primary", use_container_width=True)
    if st.button("Clear Documents", use_container_width=True):
        st.session_state.pop("vector_store", None)
        st.session_state.pop("document_names", None)
        st.session_state.pop("messages", None)
        st.rerun()
    st.divider()
    st.caption("Local model: Ollama / llama3.2:1b")
    st.caption("Embedding model: all-MiniLM-L6-v2")

if "messages" not in st.session_state:
    st.session_state.messages = []

if process:
    if not uploads:
        st.warning("Please upload at least one PDF first.")
    else:
        oversized = [f.name for f in uploads if f.size > 20 * 1024 * 1024]
        if oversized:
            st.error("These files exceed the 20 MB limit: " + ", ".join(oversized))
        else:
            with st.spinner("Extracting text, creating embeddings and building the search index..."):
                try:
                    store, names, chunk_count = build_vector_store(uploads)
                    st.session_state.vector_store = store
                    st.session_state.document_names = names
                    st.session_state.messages = []
                    st.success(f"Processed {len(names)} PDF(s) and indexed {chunk_count} text chunks.")
                except Exception as exc:
                    st.error(f"Could not process the PDFs: {exc}")

if st.session_state.get("vector_store") is not None:
    st.success("Documents are ready for questions.")
    with st.expander("Processed documents"):
        for name in st.session_state.get("document_names", []):
            st.write(f"• {name}")
else:
    st.info("Upload one or more PDFs in the sidebar and select **Process Documents** to begin.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for source in message["sources"]:
                    st.markdown(
                        f"**{source['source']}** — page {source['page']}\n\n"
                        f"> {source['excerpt']}"
                    )

question = st.chat_input("Ask a question about your uploaded documents...")
if question:
    if st.session_state.get("vector_store") is None:
        st.warning("Please upload and process PDF documents first.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching your documents and preparing an answer..."):
                try:
                    result = answer_question(st.session_state.vector_store, question)
                    st.markdown(result["answer"])
                    if result["sources"]:
                        with st.expander("Sources", expanded=True):
                            for source in result["sources"]:
                                st.markdown(
                                    f"**{source['source']}** — page {source['page']}\n\n"
                                    f"> {source['excerpt']}"
                                )
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"]
                    })
                except Exception as exc:
                    error_text = f"An error occurred: {exc}"
                    st.error(error_text)
                    st.session_state.messages.append({"role": "assistant", "content": error_text})

if st.session_state.messages:
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()
