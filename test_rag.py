from rag import retrieve, generate_answer

query = "What is machine learning?"

print("Query:", query)

try:
    docs, metas = retrieve(query, k=3)
    print(f"Retrieved {len(docs)} chunks")
    for i, (d, m) in enumerate(zip(docs, metas)):
        page = m.get('page') if isinstance(m, dict) else m
        print(f"--- Chunk {i+1} (Page {page}):\n{d[:300]}\n")
except Exception as e:
    print("Retrieval error:", e)

print("\nAttempting to generate answer (may fail if API key missing):")
try:
    answer, sources = generate_answer(query)
    print("Answer:\n", answer)
    print("Sources:", sources)
except Exception as e:
    print("Generation error:", e)
