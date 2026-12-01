import os
import hashlib
import chromadb

from langchain_ollama import OllamaEmbeddings
from document_loader import load_pdf, split_documents


# =========================================================
# CONFIGURATION
# =========================================================

DOCUMENT_FOLDER = "documents"
VECTORSTORE_FOLDER = "vectorstore"
COLLECTION_NAME = "company_documents"

EMBEDDING_MODEL = "nomic-embed-text"


# =========================================================
# FUNCTIONS
# =========================================================

def get_file_hash(file_path):

    hasher = hashlib.sha256()

    with open(file_path, "rb") as file:

        while True:

            data = file.read(8192)

            if not data:
                break

            hasher.update(data)

    return hasher.hexdigest()


# =========================================================
# CREATE DIRECTORIES
# =========================================================

os.makedirs(DOCUMENT_FOLDER, exist_ok=True)
os.makedirs(VECTORSTORE_FOLDER, exist_ok=True)


# =========================================================
# CONNECT TO CHROMA
# =========================================================

client = chromadb.PersistentClient(
    path=VECTORSTORE_FOLDER
)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME
)


# =========================================================
# EMBEDDING MODEL
# =========================================================

embeddings = OllamaEmbeddings(
    model=EMBEDDING_MODEL
)


# =========================================================
# GET EXISTING DOCUMENT HASHES
# =========================================================

existing_data = collection.get(
    include=["metadatas"]
)

indexed_hashes = {}

for metadata in existing_data["metadatas"]:

    if metadata:

        source = metadata.get("source")
        file_hash = metadata.get("file_hash")

        if source and file_hash:

            indexed_hashes[source] = file_hash


# =========================================================
# FIND PDF FILES
# =========================================================

pdf_files = [
    file
    for file in os.listdir(DOCUMENT_FOLDER)
    if file.lower().endswith(".pdf")
]


if not pdf_files:

    print("❌ No PDF documents found.")

    exit()


# =========================================================
# PROCESS DOCUMENTS
# =========================================================

for filename in pdf_files:

    file_path = os.path.join(
        DOCUMENT_FOLDER,
        filename
    )

    current_hash = get_file_hash(
        file_path
    )


    # -----------------------------------------------------
    # DOCUMENT IS UNCHANGED
    # -----------------------------------------------------

    if (
        filename in indexed_hashes
        and indexed_hashes[filename] == current_hash
    ):

        print(
            f"⏭️ Skipping unchanged: {filename}"
        )

        continue


    # -----------------------------------------------------
    # DOCUMENT IS NEW OR UPDATED
    # -----------------------------------------------------

    if filename in indexed_hashes:

        print(
            f"🔄 Updated document: {filename}"
        )

        # Delete old chunks
        old_data = collection.get(
            where={
                "source": filename
            }
        )

        if old_data["ids"]:

            collection.delete(
                ids=old_data["ids"]
            )

    else:

        print(
            f"🆕 New document: {filename}"
        )


    # -----------------------------------------------------
    # LOAD PDF
    # -----------------------------------------------------

    documents = load_pdf(
        file_path
    )


    # -----------------------------------------------------
    # SPLIT DOCUMENT
    # -----------------------------------------------------

    chunks = split_documents(
        documents
    )


    print(
        f"📄 {filename}: "
        f"{len(chunks)} chunks"
    )


    # -----------------------------------------------------
    # CREATE EMBEDDINGS
    # -----------------------------------------------------

    for index, chunk in enumerate(chunks):

        vector = embeddings.embed_query(
            chunk["text"]
        )


        chunk_id = (
            f"{filename}_"
            f"{current_hash[:12]}_"
            f"{index}"
        )


        collection.add(

            ids=[
                chunk_id
            ],

            embeddings=[
                vector
            ],

            documents=[
                chunk["text"]
            ],

            metadatas=[
                {
                    "source": filename,
                    "page": chunk["page"],
                    "file_hash": current_hash
                }
            ]
        )


        print(
            f"   Embedded "
            f"{index + 1}/{len(chunks)}"
        )


# =========================================================
# FINAL STATUS
# =========================================================

print("\n" + "=" * 60)

print("✅ DOCUMENT INDEXING COMPLETE")

print("=" * 60)

print(
    f"Total chunks in database: "
    f"{collection.count()}"
)