# ranking.py

import re
from collections import Counter
import nltk
from nltk.corpus import stopwords
from sentence_transformers import SentenceTransformer, util
from rank_bm25 import BM25Okapi

# Ensure NLTK resources are available
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

stop_words = set(stopwords.words('english'))


# =========================================================
# COMPONENT 1: Query Processor
# =========================================================
class QueryProcessor:
    """
    Extracts keywords from persona + task description text
    to support BM25 lexical matching.
    """

    def get_keywords(self, text: str, max_keywords=10) -> list:
        words = re.findall(r'\b\w+\b', text.lower())
        filtered_words = [w for w in words if w not in stop_words and len(w) > 2]
        return [word for word, _ in Counter(filtered_words).most_common(max_keywords)]


# =========================================================
# COMPONENT 2: Hybrid Ranker
# =========================================================
class HybridRanker:
    """
    Ranks document sections using a hybrid of semantic similarity (SBERT)
    and lexical similarity (BM25). 
    """

    def __init__(self, model_path='all-MiniLM-L6-v2', alpha=0.7):
        try:
            self.model = SentenceTransformer(model_path)
            self.alpha = alpha  # weight for semantic score
        except Exception as e:
            raise IOError(f"Failed to load model {model_path}: {e}")

    def _normalize_scores(self, scores: list) -> list:
        """Normalize list of scores to [0, 1]."""
        min_s, max_s = min(scores), max(scores)
        if max_s == min_s:
            return [0.5] * len(scores)
        return [(s - min_s) / (max_s - min_s) for s in scores]

    def rank_sections(self, query: str, query_keywords: list, sections: list):
        """
        Returns sections sorted by hybrid relevance score.
        """
        if not sections:
            return [], None

        contents = [s["content"] for s in sections]

        # 1) Semantic score (SBERT)
        q_emb = self.model.encode(query, convert_to_tensor=True)
        sec_embs = self.model.encode(contents, convert_to_tensor=True)
        semantic_scores = util.cos_sim(q_emb, sec_embs).tolist()[0]

        # 2) Lexical score (BM25)
        tokenized = [doc.lower().split() for doc in contents]
        bm25 = BM25Okapi(tokenized)
        lexical_scores = bm25.get_scores(query_keywords)

        # 3) Combine
        norm_sem = self._normalize_scores(semantic_scores)
        norm_lex = self._normalize_scores(lexical_scores)

        for i, sec in enumerate(sections):
            sec["relevance_score"] = (
                self.alpha * norm_sem[i] + (1 - self.alpha) * norm_lex[i]
            )

        return sorted(sections, key=lambda x: x["relevance_score"], reverse=True), q_emb


# =========================================================
# COMPONENT 3: Sub-Section Analyzer
# =========================================================
class SubSectionAnalyzer:
    """
    Extracts the most relevant sentences from a section
    using semantic similarity to the query.
    """

    def __init__(self, model):
        self.model = model

    def get_refined_text(self, section_content: str, query_embedding, num_sentences=5) -> str:
        sentences = nltk.sent_tokenize(section_content)
        if not sentences:
            return ""

        # Encode and compute similarity
        sent_embs = self.model.encode(sentences, convert_to_tensor=True)
        sims = util.cos_sim(query_embedding, sent_embs).tolist()[0]

        scored = []
        for i, s in enumerate(sentences):
            score = sims[i] + (0.1 if i == 0 else 0)  # slight bonus for topic sentence
            scored.append((score, i, s))

        # Pick top sentences
        top = sorted(scored, key=lambda x: x[0], reverse=True)[:num_sentences]
        top.sort(key=lambda x: x[1])  # restore natural order

        return " ".join([s[2] for s in top])
