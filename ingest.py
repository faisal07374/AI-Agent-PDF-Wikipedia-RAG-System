# import os
# from pypdf import PdfReader
# import chromadb
# from sentence_transformers import SentenceTransformer

# # Init embedding model
# embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# # Init DB
# client = chromadb.Client(
#     settings=chromadb.Settings(persist_directory="db")
# )

# collection = client.get_or_create_collection("pdf_data")

# def load_pdf(file_path):
#     reader = PdfReader(file_path)
#     docs = []

#     for i, page in enumerate(reader.pages):
#         text = page.extract_text()
#         if text:
#             docs.append((i+1, text))  # store page number

#     return docs

# def split_text(text, size=500):
#     return [text[i:i+size] for i in range(0, len(text), size)]

# def ingest(pdf_path):
#     docs = load_pdf(pdf_path)

#     for page_num, text in docs:
#         chunks = split_text(text)

#         for i, chunk in enumerate(chunks):
#             embedding = embed_model.encode(chunk).tolist()

#             collection.add(
#                 documents=[chunk],
#                 embeddings=[embedding],
#                 metadatas=[{"page": page_num}],
#                 ids=[f"{page_num}_{i}"]
#             )

#     print("✅ Ingestion complete")

# if __name__ == "__main__":
#     ingest("data/ML.pdf")



import os
from pypdf import PdfReader
import chromadb
from sentence_transformers import SentenceTransformer
from vector_store import LocalStore

# Embedding model
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# DB
try:
    client = chromadb.Client(
        settings=chromadb.Settings(
            chroma_db_impl="duckdb+parquet",
            persist_directory="db"
        )
    )
    collection = client.get_or_create_collection("pdf_data")
except Exception as e:
    print("Chroma client init warning, falling back to local store only:", e)
    client = None
    collection = None
local_store = LocalStore()


# 📄 Load PDF
def load_pdf(file_path):
    reader = PdfReader(file_path)
    docs = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            docs.append((i + 1, text))

    return docs


# 🔥 BETTER CHUNKING (IMPORTANT FIX)
def split_text(text, size=300, overlap=50):
    chunks = []
    for i in range(0, len(text), size - overlap):
        chunks.append(text[i:i + size])
    return chunks


# 🚀 INGEST
def ingest(pdf_path):
    docs = load_pdf(pdf_path)

    for page_num, text in docs:
        chunks = split_text(text)

        for i, chunk in enumerate(chunks):
            embedding = embed_model.encode(chunk).tolist()

            # use stable id including filename to avoid cross-file collisions
            pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]
            doc_id = f"{pdf_name}_{page_num}_{i}"

            print(f"Adding chunk {doc_id} (len={len(chunk)})")
            # attempt to add to chroma if available
            if collection is not None:
                try:
                    collection.add(
                        documents=[chunk],
                        embeddings=[embedding],
                        metadatas=[{"page": page_num}],
                        ids=[doc_id]
                    )
                    print(f"Added {doc_id} (chroma)")
                except Exception as e:
                    print(f"Chroma add failed for {doc_id}: {e}")

            # always persist to local fallback store for cross-process queries
            try:
                local_store.add(chunk, embedding, {"page": page_num}, doc_id)
            except Exception as e:
                print(f"Local store add failed for {doc_id}: {e}")

    # ensure Chroma persistence so data remains available across runs
    try:
        client.persist()
    except Exception as e:
        print("persist() warning:", e)

    print("✅ Ingestion complete")


if __name__ == "__main__":
    ingest("data/ML.pdf")