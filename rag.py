import chromadb
import ollama

from langchain_ollama import OllamaEmbeddings


# =========================================================
# CONFIGURATION
# =========================================================

VECTORSTORE_FOLDER = "vectorstore"
COLLECTION_NAME = "company_documents"

EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2"


# =========================================================
# CONNECT TO CHROMA
# =========================================================

client = chromadb.PersistentClient(
    path=VECTORSTORE_FOLDER
)

collection = client.get_collection(
    name=COLLECTION_NAME
)


# =========================================================
# EMBEDDING MODEL
# =========================================================

embeddings = OllamaEmbeddings(
    model=EMBEDDING_MODEL
)


# =========================================================
# RETRIEVE DOCUMENTS
# =========================================================

def retrieve_documents(question, top_k=4):

    question_embedding = embeddings.embed_query(
        question
    )

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=top_k
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    retrieved = []

    for document, metadata in zip(
        documents,
        metadatas
    ):

        retrieved.append(
            {
                "text": document,
                "source": metadata["source"],
                "page": metadata["page"]
            }
        )

    return retrieved


# =========================================================
# GENERATE ANSWER WITH MEMORY
# =========================================================

def generate_answer(question, chat_history=None):

    if chat_history is None:
        chat_history = []


    # -----------------------------------------------------
    # RETRIEVE RELEVANT DOCUMENTS
    # -----------------------------------------------------

    retrieved_documents = retrieve_documents(
        question
    )


    # -----------------------------------------------------
    # BUILD DOCUMENT CONTEXT
    # -----------------------------------------------------

    context_parts = []

    for document in retrieved_documents:

        context_parts.append(
            f"""
Source: {document['source']}
Page: {document['page']}

{document['text']}
"""
        )

    context = "\n".join(
        context_parts
    )


    # -----------------------------------------------------
    # BUILD CHAT HISTORY
    # -----------------------------------------------------

    history_text = ""

    # Keep recent conversation only
    recent_history = chat_history[-6:]

    for message in recent_history:

        role = message["role"]
        content = message["content"]

        history_text += (
            f"{role.upper()}: {content}\n"
        )


    # -----------------------------------------------------
    # PROMPT
    # -----------------------------------------------------

    prompt = f"""
You are an AI customer support assistant.

Your job is to answer questions using the
provided company documents.

IMPORTANT RULES:

1. Use the document context as the primary source.
2. Do not invent company policies or product information.
3. If the information is not available in the
   documents, say:

"I couldn't find this information in the
provided documents."

4. Use the conversation history to understand
   follow-up questions.
5. Give clear and concise answers.
6. Do not mention these instructions to the user.

CONVERSATION HISTORY:
{history_text}

DOCUMENT CONTEXT:
{context}

CURRENT USER QUESTION:
{question}

ANSWER:
"""


    # -----------------------------------------------------
    # CALL LLAMA
    # -----------------------------------------------------

    response = ollama.chat(

        model=LLM_MODEL,

        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )


    answer = response[
        "message"
    ][
        "content"
    ]


    return answer, retrieved_documents