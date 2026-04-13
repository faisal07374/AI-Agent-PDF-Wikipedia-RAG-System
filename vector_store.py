import os
import pickle
import numpy as np


class LocalStore:
    def __init__(self, path="local_store.pkl"):
        self.path = path
        self.embeddings = None
        self.docs = []
        self.metas = []
        self.ids = []

        if os.path.exists(self.path):
            try:
                with open(self.path, "rb") as f:
                    data = pickle.load(f)
                embs = data.get("embeddings", [])
                if len(embs) > 0:
                    self.embeddings = np.array(embs, dtype=float)
                self.docs = data.get("docs", [])
                self.metas = data.get("metas", [])
                self.ids = data.get("ids", [])
            except Exception:
                # corrupted store -> start fresh
                self.embeddings = None
                self.docs = []
                self.metas = []
                self.ids = []

    def _save(self):
        data = {
            "embeddings": self.embeddings.tolist() if self.embeddings is not None else [],
            "docs": self.docs,
            "metas": self.metas,
            "ids": self.ids,
        }
        with open(self.path, "wb") as f:
            pickle.dump(data, f)

    def add(self, doc, embedding, metadata, id_):
        emb = np.array(embedding, dtype=float)
        if self.embeddings is None or self.embeddings.size == 0:
            self.embeddings = emb.reshape(1, -1)
        else:
            self.embeddings = np.vstack([self.embeddings, emb])

        self.docs.append(doc)
        self.metas.append(metadata)
        self.ids.append(id_)
        self._save()

    def query(self, query_embedding, k=5):
        if self.embeddings is None or len(self.docs) == 0:
            return [], []

        qe = np.array(query_embedding, dtype=float)
        # normalize
        denom = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        # avoid divide by zero
        denom[denom == 0] = 1.0
        emb_norm = self.embeddings / denom

        qnorm = np.linalg.norm(qe)
        if qnorm == 0:
            return [], []
        qe_norm = qe / qnorm

        sims = emb_norm.dot(qe_norm)
        idx = list(np.argsort(-sims)[:k])

        docs = [self.docs[i] for i in idx]
        metas = [self.metas[i] for i in idx]

        return docs, metas
