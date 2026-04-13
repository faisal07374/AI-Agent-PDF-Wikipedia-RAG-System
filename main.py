from rag import generate_answer
from memory import ChatMemory


def main():
    memory = ChatMemory()

    print("🚀 Advanced RAG Ready!")
    print("Commands: ingest <path>  — ingest a PDF into the DB")
    print("Type 'exit' to quit. Just type any question to ask the agent.\n")

    while True:
        query = input("You: ").strip()

        if not query:
            continue

        if query.lower() == "exit":
            break

        # support interactive ingestion without importing heavy libs on startup
        if query.lower().startswith("ingest "):
            path = query[7:].strip()
            if not path:
                print("Usage: ingest <path_to_pdf>")
                continue

            try:
                from ingest import ingest as ingest_pdf

                print(f"Ingesting: {path}")
                ingest_pdf(path)
                print("Ingestion finished. You can now ask questions.")
            except Exception as e:
                print("Ingest error:", e)

            continue

        memory_context = memory.get_context()

        try:
            answer, sources = generate_answer(query, memory_context)
        except Exception as e:
            print("Error generating answer:", e)
            continue

        print("\nAgent:", answer)
        print("📄 Sources:", ", ".join(sources) if sources else "None", "\n")

        memory.add(query, answer)


if __name__ == "__main__":
    main()