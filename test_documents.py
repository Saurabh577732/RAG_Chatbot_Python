from document_loader import load_pdf, split_documents


PDF_PATH = "documents/company_policy.pdf"


print("=" * 60)
print("PDF DOCUMENT TEST")
print("=" * 60)


# -----------------------------------------
# Load PDF
# -----------------------------------------

documents = load_pdf(PDF_PATH)

print(f"\nPages loaded: {len(documents)}")


# -----------------------------------------
# Split into chunks
# -----------------------------------------

chunks = split_documents(documents)

print(f"Chunks created: {len(chunks)}")


# -----------------------------------------
# Display first 3 chunks
# -----------------------------------------

for index, chunk in enumerate(chunks[:3]):

    print("\n" + "-" * 60)

    print(f"Chunk: {index + 1}")
    print(f"Source: {chunk['source']}")
    print(f"Page: {chunk['page']}")

    print("\nText:")
    print(chunk["text"])


print("\n" + "=" * 60)
print("PDF PROCESSING COMPLETED")
print("=" * 60)