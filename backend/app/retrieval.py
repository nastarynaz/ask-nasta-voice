"""Hybrid BM25 + TF-IDF cosine retrieval over curated verified portfolio sources."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Sequence

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .schemas import PortfolioSourceItem

STOPWORDS = {
    "apa", "apakah", "bagaimana", "gimana", "siapa", "kapan", "dimana", "di", "ke", "dari",
    "yang", "dan", "atau", "untuk", "pada", "dalam", "dengan", "ini", "itu", "nya", "ada",
    "saja", "tentang", "mengenai", "proyek", "project", "nasta", "muhammad", "khoirunas",
    "berapa", "ceritakan", "jelaskan", "tolong", "tahun", "hari", "memakai", "menggunakan",
    "pakai", "metode", "mana",
    "what", "how", "is", "are", "the", "a", "an", "in", "of", "to", "for", "does", "did",
}


def tokenize(text: str) -> list[str]:
    """Tokenize bilingual Indonesian/English query and document text."""
    tokens = re.findall(r"[a-z0-9]+(?:[.,-][a-z0-9]+)*", text.lower())
    filtered = [t for t in tokens if len(t) > 1 and t not in STOPWORDS]
    return filtered or tokens


def _build_searchable_text(doc: dict) -> str:
    tech = " ".join(doc.get("tech_stack", []))
    return " ".join(
        [
            doc["id"].replace("-", " "),
            doc["title"],
            tech,
            doc["summary"],
            doc["personal_contribution"],
            doc["method"],
            doc["results"],
            doc["interpretation_limits"],
        ]
    )


class PortfolioRetriever:
    """Testable hybrid retriever combining BM25 lexical matching with char-ngram TF-IDF."""

    def __init__(self, sources_path: str | Path) -> None:
        path = Path(sources_path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        self._raw_docs: list[dict] = raw["documents"]
        self._corpus_texts = [_build_searchable_text(doc) for doc in self._raw_docs]
        self._tokenized_corpus = [tokenize(text) for text in self._corpus_texts]
        self._bm25 = BM25Okapi(self._tokenized_corpus)
        self._char_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
        self._char_matrix = self._char_vectorizer.fit_transform(self._corpus_texts)

    @property
    def count(self) -> int:
        return len(self._raw_docs)

    def list_sources(self) -> list[PortfolioSourceItem]:
        return [PortfolioSourceItem(**doc, score=0.0) for doc in self._raw_docs]

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.18,
    ) -> list[PortfolioSourceItem]:
        """Return top-k verified sources above min_score, ordered by descending relevance."""
        if not query.strip() or not self._raw_docs:
            return []

        q_tokens = tokenize(query)
        q_token_set = set(q_tokens)
        bm25_raw = np.array(self._bm25.get_scores(q_tokens), dtype=float)

        q_vec = self._char_vectorizer.transform([query])
        char_scores = cosine_similarity(q_vec, self._char_matrix).flatten()

        # Blend absolute BM25 strength * query-term coverage with subword char-ngram similarity.
        # Avoid dividing by bm25_max so single generic word overlaps cannot masquerade as strong matches.
        combined: Sequence[float] = []
        for idx, doc in enumerate(self._raw_docs):
            doc_token_set = set(self._tokenized_corpus[idx])
            matched = q_token_set & doc_token_set
            overlap_ratio = len(matched) / max(1, len(q_token_set))
            bm25_scaled = min(1.0, max(0.0, float(bm25_raw[idx])) / 5.0)
            # Gate lexical strength by query coverage so single accidental generic words don't pass threshold
            lexical_score = (bm25_scaled * (overlap_ratio ** 0.75)) if matched else 0.0

            score = 0.70 * lexical_score + 0.30 * float(char_scores[idx])

            # Small exact title/slug bonus only when there is already a lexical match
            slug_phrase = doc["id"].replace("-", " ")
            if matched and (slug_phrase in query.lower() or doc["id"] in query.lower()):
                score = min(1.0, score + 0.15)
            combined.append(round(float(score), 4))

        ranked_indices = np.argsort(combined)[::-1][:top_k]
        cutoff = max(min_score, float(combined[ranked_indices[0]]) * 0.65) if len(ranked_indices) else min_score
        results: list[PortfolioSourceItem] = []
        for idx in ranked_indices:
            score = combined[int(idx)]
            if score >= cutoff:
                results.append(PortfolioSourceItem(**self._raw_docs[int(idx)], score=score))
        return results
