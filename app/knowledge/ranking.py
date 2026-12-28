"""Deterministic BM25, exact cosine and reciprocal-rank fusion on authorized inputs."""

import math
import re
import unicodedata
from collections import Counter

STOP = {
    "\u7684",
    "\u4e86",
    "\u662f",
    "\u548c",
    "\u4e0e",
    "\u5728",
    "\u8bf7",
    "\u95ee",
    "\u600e\u4e48",
    "\u4ec0\u4e48",
    "\u5982\u4f55",
    "\u591a\u5c11",
    "\u8bf7\u95ee",
}


def tokenize(value):
    text = unicodedata.normalize("NFKC", value).casefold()
    result = []
    for token in re.findall(r"[a-z0-9_]+|[\u3400-\u9fff]+", text):
        if re.fullmatch(r"[a-z0-9_]+", token):
            result.append(token)
            if "_" in token:
                result.extend(part for part in token.split("_") if part)
        else:
            result.extend(char for char in token if char not in STOP)
            result.extend(
                token[index : index + 2]
                for index in range(len(token) - 1)
                if token[index : index + 2] not in STOP
            )
    return result


def build_index(documents):
    """Prepare BM25 statistics from one authorized, ordered corpus."""
    if not documents:
        return []
    counts = []
    frequencies = Counter()
    for doc in documents:
        tokens = tokenize(f"{doc['doc_key']} {doc['title']} {doc['title']} {doc['body']}")
        counts.append(Counter(tokens))
        frequencies.update(set(tokens))
    average = sum(sum(row.values()) for row in counts) / len(counts) or 1
    return [
        (doc["id"], terms, 1.5 * (0.25 + 0.75 * sum(terms.values()) / average))
        for doc, terms in zip(documents, counts, strict=True)
    ], frequencies


def rank_index(query, index):
    query_tokens = set(tokenize(query))
    if not query_tokens or not index:
        return []
    rows, frequencies = index
    result = []
    for identifier, terms, length_penalty in rows:
        score = 0.0
        for token in query_tokens:
            tf = terms[token]
            if tf:
                idf = math.log(
                    1 + (len(rows) - frequencies[token] + 0.5) / (frequencies[token] + 0.5)
                )
                score += idf * tf * 2.5 / (tf + length_penalty)
        if score > 0:
            result.append((identifier, score))
    return sorted(result, key=lambda row: (-row[1], row[0]))


def vector_rank(query_vector, documents):
    def norm(vector):
        try:
            if (
                vector is None
                or len(vector) != len(query_vector)
                or not all(math.isfinite(float(v)) for v in vector)
            ):
                raise ValueError("Missing, nonfinite or incompatible vector")
            value = math.sqrt(sum(float(v) * float(v) for v in vector))
            if value == 0 or not math.isfinite(value):
                raise ValueError("Invalid vector norm")
            return value
        except (TypeError, OverflowError) as exc:
            raise ValueError("Malformed vector values") from exc

    query_norm = norm(query_vector)
    result = []
    for doc in documents:
        vector = doc["embedding"]
        vector_norm = norm(vector)
        cosine = sum(float(a) * float(b) for a, b in zip(query_vector, vector, strict=True)) / (
            query_norm * vector_norm
        )
        result.append((doc["id"], cosine))
    return sorted(result, key=lambda row: (-row[1], row[0]))


def rrf(*rankings, k=60):
    if k <= 0:
        raise ValueError("RRF k must be positive")
    scores = Counter()
    for ranking in rankings:
        unique = dict(ranking)
        for rank, identifier in enumerate(unique, 1):
            scores[identifier] += 1 / (k + rank)
    return sorted(scores.items(), key=lambda row: (-row[1], row[0]))
