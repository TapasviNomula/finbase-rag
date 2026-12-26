"""Hybrid retrieval: BM25 keywords + FAISS vector search, merged with RRF."""
import re

from rank_bm25 import BM25Okapi

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
STOPWORDS = set("a an the is are was be of to in on for and or i my me do does can what "
                "how when which who it if at by with from this that".split())


def tokenize(text: str) -> list:
    words = re.findall(r"[a-z0-9]+", text.lower().replace(",", ""))
    return [w for w in words if w not in STOPWORDS]


class Retriever:
    def __init__(self, chunks: list, mode: str = "hybrid"):
        self.chunks, self.mode = chunks, mode
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])
        if mode != "bm25":
            import faiss
            from fastembed import TextEmbedding

            self.model = TextEmbedding(EMBED_MODEL)
            vectors = self._normalise(list(self.model.embed([c.text for c in chunks])))
            self.index = faiss.IndexFlatIP(vectors.shape[1])  # cosine similarity
            self.index.add(vectors)

    @staticmethod
    def _normalise(vectors):
        import numpy as np

        v = np.asarray(vectors, dtype="float32")
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def search(self, query: str, k: int = 5):
        """Return (chunks, best cosine similarity or None in bm25 mode)."""
        rankings, similarity = [], None
        if self.mode != "vector":
            scores = self.bm25.get_scores(tokenize(query))
            order = sorted(range(len(scores)), key=lambda i: -scores[i])[:20]
            rankings.append([i for i in order if scores[i] > 0])
        if self.mode != "bm25":
            vector = self._normalise(list(self.model.query_embed([query])))
            sims, ids = self.index.search(vector, 20)
            similarity = float(sims[0][0])
            rankings.append([int(i) for i in ids[0] if i >= 0])

        fused = {}
        for ranking in rankings:  # Reciprocal Rank Fusion
            for rank, idx in enumerate(ranking):
                fused[idx] = fused.get(idx, 0) + 1 / (60 + rank + 1)
        top = sorted(fused, key=lambda i: -fused[i])[:k]
        return [self.chunks[i] for i in top], similarity
