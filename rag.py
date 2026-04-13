import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from mistralai.client import MistralClient
from mistralai.models.chat_completion import ChatMessage
import chromadb

from vector_store import LocalStore
from tools.wiki_tool import wiki_lookup

load_dotenv()

# Enable automatic Wikipedia fallback when no PDF context is found
AUTO_WIKI_FALLBACK = True

# AI client (may fail if API key missing)
client_ai = MistralClient(api_key=os.getenv("MISTRAL_API_KEY"))

# embedding model
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# Try to initialise chroma (optional). If it fails we fall back to LocalStore only.
collection = None
try:
    client_db = chromadb.Client(
        settings=chromadb.Settings(
            chroma_db_impl="duckdb+parquet",
            persist_directory="db"
        )
    )
    collection = client_db.get_or_create_collection("pdf_data")
except Exception as e:
    # non-fatal: we'll use LocalStore as fallback
    print("Chroma init warning — falling back to LocalStore:", e)
    collection = None

# local fallback (persisted to disk)
local_store = LocalStore()


def retrieve(query, k=5):
    """Return (docs, metas) from Chroma if available, otherwise from local store."""
    query_embedding = embed_model.encode(query).tolist()

    # Try Chroma first
    if collection is not None:
        try:
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=k
            )
            docs = results.get("documents", [[]])[0]
            metas = results.get("metadatas", [[]])[0]
            if docs and len(docs) > 0:
                return docs, metas
        except Exception:
            pass

    # Fallback to local store
    docs, metas = local_store.query(query_embedding, k=k)
    return docs, metas


def generate_answer(query, memory_context=""):
    """Main RAG entrypoint.

    Behavior:
    - If the user includes a reference keyword (reference/wiki/wikipedia/ref),
      we try PDF retrieval first; if nothing is found we query Wikipedia.
    - Otherwise we only use PDF retrieval and the LLM to answer from context.
    """
    q_lower = query.lower()
    is_reference = any(tok in q_lower for tok in ("reference", "wiki", "wikipedia", "ref:" , "ref "))

    # Clean query for retrieval / wiki lookup by removing the tool token words
    cleaned = (
        query.replace("from wikipedia", "")
             .replace("wikipedia", "")
             .replace("wiki", "")
             .replace("reference", "")
             .replace("ref:", "")
             .replace("ref ", "")
             .strip()
    )

    if not cleaned:
        cleaned = query

    # Retrieve from vector store(s)
    docs, metas = retrieve(cleaned)

    # If we found PDF context, ask the LLM to answer using only that context
    if docs and len(docs) > 0:
        context = "\n\n".join(docs)

        prompt = f"""
You are a strict AI assistant.

RULES:
- Answer ONLY using the provided context.
- If context is insufficient, respond with: Not found in PDF
- Be concise and add source markers like (Page X) when possible.

Chat History:
{memory_context}

Context:
{context}

Question:
{query}
"""

        try:
            messages = [
                ChatMessage(role="system", content="You must answer ONLY from the provided Context section."),
                ChatMessage(role="user", content=prompt),
            ]

            response = client_ai.chat(model="mistral-small", messages=messages)
            answer = response.choices[0].message.content
        except Exception as e:
            return f"Error: {str(e)}", []

        # Build page sources from metas
        sources = []
        for m in metas:
            if isinstance(m, dict) and m.get("page") is not None:
                sources.append(f"Page {m.get('page')}")

        sources = sorted(set(sources))

        # If the LLM explicitly reports no answer in PDF, optionally fallback to Wikipedia
        normalized = answer.strip().lower()
        if AUTO_WIKI_FALLBACK and ("not found in pdf" in normalized or normalized.startswith("not found")):
            # try wiki with the cleaned query first
            res = wiki_lookup(cleaned)
            if not res:
                # simple heuristic: strip common leading verbs to form a better wiki term
                alt = cleaned.lower()
                for prefix in ("explain ", "explain the ", "what is ", "what are ", "define ", "describe ", "tell me about "):
                    if alt.startswith(prefix):
                        alt = alt[len(prefix):].strip()
                        break

                # try candidates: cleaned, alt, and known synonyms
                candidates = [cleaned]
                if alt and alt != cleaned.lower():
                    candidates.append(alt)

                # simple synonym map for common short forms
                synonyms = {
                    "convolution layer": "convolutional layer",
                    "cnn": "convolutional neural network",
                    "conv layer": "convolutional layer",
                }

                low_alt = alt.lower() if isinstance(alt, str) else ""
                if low_alt in synonyms:
                    candidates.append(synonyms[low_alt])

                # also try last 2-3 words of the cleaned query
                toks = cleaned.split()
                for L in (2, 3):
                    if len(toks) >= L:
                        candidates.append(" ".join(toks[-L:]))

                # dedupe while preserving order
                seen = set()
                final_cands = []
                for c in candidates:
                    cl = c.strip()
                    if cl and cl not in seen:
                        final_cands.append(cl)
                        seen.add(cl)

                for cand in final_cands:
                    res = wiki_lookup(cand)
                    if res:
                        used_term = cand
                        break

            if res:
                summary = res.get("summary")
                url = res.get("url")
                w_sources = [f"Wikipedia: {used_term if 'used_term' in locals() else cleaned}"]
                if url:
                    w_sources.append(url)
                return summary, w_sources

        return answer, sources

    # No PDF context found
    if is_reference:
        # ask Wikipedia for the cleaned topic
        res = wiki_lookup(cleaned)
        if res:
            summary = res.get("summary")
            url = res.get("url")
            sources = [f"Wikipedia: {cleaned}"]
            if url:
                sources.append(url)
            return summary, sources
        return "Not found", []

    # if configured, automatically try Wikipedia when no PDF result
    if AUTO_WIKI_FALLBACK:
        res = wiki_lookup(cleaned)
        if res:
            summary = res.get("summary")
            url = res.get("url")
            sources = [f"Wikipedia: {cleaned}"]
            if url:
                sources.append(url)
            return summary, sources

    return "❌ No relevant information found in PDF.", []
