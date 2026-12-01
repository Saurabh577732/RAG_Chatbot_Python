from pathlib import Path
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_pdf(file_path):
    """
    Read text from a PDF file.
    Returns a list containing text and metadata for each page.
    """

    reader = PdfReader(file_path)

    documents = []

    for page_number, page in enumerate(reader.pages):

        text = page.extract_text()

        if text and text.strip():

            documents.append({
                "text": text.strip(),
                "page": page_number + 1,
                "source": Path(file_path).name
            })

    return documents


def split_documents(documents):
    """
    Split extracted PDF text into smaller chunks.
    """

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    chunks = []

    for document in documents:

        split_texts = text_splitter.split_text(
            document["text"]
        )

        for text in split_texts:

            chunks.append({
                "text": text,
                "page": document["page"],
                "source": document["source"]
            })

    return chunks