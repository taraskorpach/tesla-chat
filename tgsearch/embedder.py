import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def _post(url: str, payload: dict, timeout: float = 600) -> dict:
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


class EmbedClient:
    def __init__(self, base_url: str, batch: int = 16, workers: int = 4):
        self.url, self.batch, self.workers = f"{base_url}/v1/embeddings", batch, workers

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [d["embedding"] for d in _post(self.url, {"input": texts, "model": "embed"})["data"]]

    def embed(self, texts: list[str]) -> np.ndarray:
        batches = [texts[i:i + self.batch] for i in range(0, len(texts), self.batch)]
        with ThreadPoolExecutor(self.workers) as pool:
            vectors = [v for chunk in pool.map(self._embed_batch, batches) for v in chunk]
        matrix = np.asarray(vectors, dtype=np.float32)
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


class RerankClient:
    def __init__(self, base_url: str):
        self.url = f"{base_url}/v1/rerank"

    def scores(self, query: str, documents: list[str]) -> list[float]:
        results = _post(self.url, {"model": "rerank", "query": query, "documents": documents})["results"]
        by_index = {r["index"]: r["relevance_score"] for r in results}
        return [by_index[i] for i in range(len(documents))]
