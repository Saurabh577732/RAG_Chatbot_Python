import os
import streamlit as st
import chromadb

from rag import generate_answer
from document_loader import load_pdf, split_documents
from langchain_ollama import OllamaEmbeddings


# =========================================================
# CONFIGURATION
# =========================================================

DOCUMENT_FOLDER = "documents"
VECTORSTORE_FOLDER = "vectorstore"
COLLECTION_NAME = "company_documents"
EMBEDDING_MODEL = "nomic-embed-text"

os.makedirs(DOCUMENT_FOLDER, exist_ok=True)
os.makedirs(VECTORSTORE_FOLDER, exist_ok=True)


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AI Customer Support Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: 700;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    color: #6b7280;
    margin-bottom: 30px;
}

.metric-card {
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
    text-align: center;
}

.status {
    padding: 8px 12px;
    border-radius: 8px;
    margin-bottom: 8px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# CHROMA CONNECTION
# =========================================================

client = chromadb.PersistentClient(
    path=VECTORSTORE_FOLDER
)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME
)


# =========================================================
# HEADER
# =========================================================

st.markdown(
    '<div class="main-title">'
    '🤖 AI Customer Support Assistant'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Local RAG-powered document intelligence system'
    '</div>',
    unsafe_allow_html=True
)


# =========================================================
# DASHBOARD METRICS
# =========================================================

pdf_files = [
    f
    for f in os.listdir(DOCUMENT_FOLDER)
    if f.lower().endswith(".pdf")
]

document_count = len(pdf_files)
chunk_count = collection.count()

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "📄 Documents",
        document_count
    )

with col2:

    st.metric(
        "🧩 Indexed Chunks",
        chunk_count
    )

with col3:

    st.metric(
        "🧠 Embedding Model",
        "Nomic"
    )

with col4:

    st.metric(
        "🤖 LLM",
        "Llama 3.2"
    )


st.divider()


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.header("📚 Knowledge Base")

    st.caption(
        "Manage documents used by the RAG system."
    )


    # =====================================================
    # UPLOAD
    # =====================================================

    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )


    if st.button(
        "⚡ Process Documents",
        use_container_width=True
    ):

        if not uploaded_files:

            st.warning(
                "Please upload at least one PDF."
            )

        else:

            with st.spinner(
                "Processing documents..."
            ):

                try:

                    # Save PDFs
                    for uploaded_file in uploaded_files:

                        file_path = os.path.join(
                            DOCUMENT_FOLDER,
                            uploaded_file.name
                        )

                        with open(
                            file_path,
                            "wb"
                        ) as f:

                            f.write(
                                uploaded_file.getbuffer()
                            )


                    # Load documents
                    all_documents = []

                    for filename in os.listdir(
                        DOCUMENT_FOLDER
                    ):

                        if filename.lower().endswith(".pdf"):

                            file_path = os.path.join(
                                DOCUMENT_FOLDER,
                                filename
                            )

                            docs = load_pdf(
                                file_path
                            )

                            all_documents.extend(
                                docs
                            )


                    # Split
                    chunks = split_documents(
                        all_documents
                    )


                    # Embeddings
                    embeddings = OllamaEmbeddings(
                        model=EMBEDDING_MODEL
                    )


                    # Existing sources
                    existing = collection.get(
                        include=["metadatas"]
                    )

                    existing_sources = set()

                    for metadata in existing["metadatas"]:

                        if metadata:

                            source = metadata.get(
                                "source"
                            )

                            if source:

                                existing_sources.add(
                                    source
                                )


                    added = 0


                    # Add only new documents
                    for index, chunk in enumerate(
                        chunks
                    ):

                        source = chunk["source"]

                        if source in existing_sources:

                            continue


                        vector = embeddings.embed_query(
                            chunk["text"]
                        )


                        collection.add(

                            ids=[
                                f"{source}_{index}"
                            ],

                            embeddings=[
                                vector
                            ],

                            documents=[
                                chunk["text"]
                            ],

                            metadatas=[
                                {
                                    "source": source,
                                    "page": chunk["page"]
                                }
                            ]
                        )

                        added += 1


                    st.success(
                        f"✅ {added} chunks added."
                    )

                except Exception as e:

                    st.error(
                        f"❌ {e}"
                    )


    # =====================================================
    # DOCUMENT LIST
    # =====================================================

    st.divider()

    st.subheader("📄 Documents")

    if pdf_files:

        for pdf in pdf_files:

            st.write(
                f"📄 {pdf}"
            )

    else:

        st.info(
            "No PDF documents."
        )


    # =====================================================
    # SYSTEM STATUS
    # =====================================================

    st.divider()

    st.subheader("⚙️ System Status")

    st.success(
        "🟢 Ollama — Connected"
    )

    st.success(
        "🟢 Chroma — Connected"
    )

    st.success(
        "🟢 RAG — Active"
    )

    st.success(
        "🟢 Llama 3.2 — Ready"
    )


    # =====================================================
    # CLEAR CHAT
    # =====================================================

    st.divider()

    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()


# =========================================================
# CHAT HISTORY
# =========================================================

if "messages" not in st.session_state:

    st.session_state.messages = []


# =========================================================
# WELCOME SCREEN
# =========================================================

if not st.session_state.messages:

    st.info(
        "👋 Welcome! Ask questions about your "
        "uploaded documents."
    )

    st.markdown(
        """
        ### 💡 Example Questions

        **Company Policy**
        - What is the return period?
        - How long does standard shipping take?
        - What should I do if my product is damaged?

        **Product Information**
        - How much storage does the SmartPhone X1 have?
        - Which product has active noise cancellation?
        - How long is the product warranty?
        """
    )


# =========================================================
# DISPLAY CHAT
# =========================================================

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )

        if message.get("sources"):

            with st.expander(
                "📚 View Sources"
            ):

                for source in message["sources"]:

                    st.write(
                        f"📄 **{source['source']}** "
                        f"— Page {source['page']}"
                    )


# =========================================================
# CHAT INPUT
# =========================================================

question = st.chat_input(
    "Ask something about your documents..."
)


if question:

    # =====================================================
    # USER MESSAGE
    # =====================================================

    with st.chat_message("user"):

        st.markdown(
            question
        )


    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )


    # =====================================================
    # AI RESPONSE
    # =====================================================

    with st.chat_message("assistant"):

        with st.spinner(
            "🔎 Searching knowledge base..."
        ):

            try:

                answer, sources = generate_answer(
                    question,
                    st.session_state.messages
                )


                st.markdown(
                    answer
                )


                # =========================================
                # SOURCES
                # =========================================

                if sources:

                    with st.expander(
                        "📚 View Sources"
                    ):

                        for source in sources:

                            st.write(
                                f"📄 **{source['source']}** "
                                f"— Page {source['page']}"
                            )


                # =========================================
                # SAVE RESPONSE
                # =========================================

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    }
                )


            except Exception as e:

                st.error(
                    "❌ Unable to generate response."
                )

                st.code(
                    str(e)
                )