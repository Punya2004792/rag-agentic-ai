import math
from collections import Counter

class SimpleVectorStore:
    def __init__(self):
        self.documents = []
        self.vectors = []

    def _vectorize(self, text):
        words = text.lower().split()
        return Counter(words)

    def _cosine_similarity(self, v1, v2):
        intersection = set(v1.keys()) & set(v2.keys())
        numerator = sum(v1[x] * v2[x] for x in intersection)

        sum1 = sum(v ** 2 for v in v1.values())
        sum2 = sum(v ** 2 for v in v2.values())
        denominator = math.sqrt(sum1) * math.sqrt(sum2)

        if denominator == 0:
            return 0.0
        return numerator / denominator

    def add_texts(self, texts):
        self.documents = texts
        self.vectors = [self._vectorize(text) for text in texts]
        print("Vector store created (pure Python)")

    def search(self, query, top_k=3):
        query_vec = self._vectorize(query)

        scores = []
        for idx, doc_vec in enumerate(self.vectors):
            score = self._cosine_similarity(query_vec, doc_vec)
            scores.append((idx, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        top_results = scores[:top_k]

        results = []
        for idx, score in top_results:
            results.append({
                "text": self.documents[idx],
                "score": round(score, 3)
            })

        return results
