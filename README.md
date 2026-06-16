# 📘 RAG Q&A Conversation With PDF Uploads and Chat History

This project is a **Streamlit app** that allows you to upload PDF files and then **chat with their content** using a Retrieval‑Augmented Generation (RAG) pipeline. It also maintains **chat history** across sessions, making conversations context‑aware.

---

## 🚀 Features
- **PDF Uploads** → Upload one or multiple PDF files.
- **Document Processing** → Splits PDFs into chunks and embeds them using HuggingFace embeddings.
- **Vector Store** → Stores embeddings in a Chroma database for fast retrieval.
- **Conversational RAG** → Uses Groq’s LLM (`qwen/qwen3-32b`) to answer questions based on retrieved context.
- **History‑Aware Retriever** → Reformulates questions using past chat history for better context.
- **Persistent Chat History** → Maintains conversation state across sessions using `ChatMessageHistory`.
- **Streamlit UI** → Simple interface with text input for questions and PDF upload button.

---

## 🛠️ Tech Stack
- [Streamlit](https://streamlit.io/) → Web app framework
- [LangChain](https://www.langchain.com/) → Chains, retrievers, prompts, and RAG logic
- [Groq LLM](https://groq.com/) → Fast inference with `qwen/qwen3-32b`
- [HuggingFace Embeddings](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) → `sentence-transformers/all-MiniLM-L6-v2`
- [Chroma](https://www.trychroma.com/) → Vector database for storing document embeddings
- [PyPDFLoader](https://python.langchain.com/docs/modules/data_connection/document_loaders/pdf) → Loads PDF files into LangChain documents
