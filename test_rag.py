from rag import generate_answer


print("=" * 60)
print("RAG CHATBOT TEST")
print("=" * 60)


question = input(
    "\nAsk a question about the company policy: "
)


print("\n🔎 Searching documents...")


answer, sources = generate_answer(
    question
)


print("\n🤖 ANSWER")
print("-" * 60)

print(answer)


print("\n📚 SOURCES")
print("-" * 60)


for source in sources:

    print(
        f"📄 {source['source']} "
        f"(Page {source['page']})"
    )


print("\n" + "=" * 60)