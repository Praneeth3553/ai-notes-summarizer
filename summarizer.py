from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import nltk


@dataclass(frozen=True)
class SummaryResult:
    summary: str
    sentence_count: int
    input_sentence_count: int
    input_word_count: int


_NLTK_READY: Optional[bool] = None


def ensure_nltk() -> None:
    """
    Ensure required NLTK resources are available.

    Notes:
    - We download quietly at runtime to keep setup simple for beginners.
    - Streamlit reruns scripts often; we memoize readiness with a module global.
    """
    global _NLTK_READY
    if _NLTK_READY:
        return

    # Punkt tokenizer (sentences/words) and stopwords list
    for resource in ("punkt", "stopwords"):
        try:
            nltk.data.find(f"tokenizers/{resource}" if resource == "punkt" else f"corpora/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)

    _NLTK_READY = True


def _clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    # Collapse whitespace but keep newlines for readability (optional).
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _tokenize_sentences(text: str) -> List[str]:
    ensure_nltk()
    from nltk.tokenize import sent_tokenize

    sentences = [s.strip() for s in sent_tokenize(text) if s and s.strip()]
    return sentences


def _tokenize_words(text: str) -> List[str]:
    ensure_nltk()
    from nltk.tokenize import word_tokenize

    return [w for w in word_tokenize(text) if w and w.strip()]


def _get_stopwords() -> set:
    ensure_nltk()
    from nltk.corpus import stopwords

    return set(stopwords.words("english"))


def _is_word(token: str) -> bool:
    return bool(re.search(r"[A-Za-z0-9]", token))


def _normalize_token(token: str) -> str:
    return token.lower()


def extractive_summary(text: str, max_sentences: int = 5) -> SummaryResult:
    """
    Extractive summarization using a simple frequency-based algorithm:
    - Tokenize sentences + words
    - Compute word frequencies (excluding stopwords and non-words)
    - Score each sentence by summing its word frequencies (with light normalization)
    - Select top N sentences and return them in original order
    """
    if max_sentences <= 0:
        raise ValueError("max_sentences must be >= 1")

    text = _clean_text(text)
    if not text:
        raise ValueError("Input text is empty.")

    sentences = _tokenize_sentences(text)
    if not sentences:
        raise ValueError("Could not find any sentences to summarize.")

    words = _tokenize_words(text)
    stop = _get_stopwords()

    freqs: Dict[str, float] = {}
    word_count = 0
    for w in words:
        nw = _normalize_token(w)
        if not _is_word(nw):
            continue
        if nw in stop:
            continue
        word_count += 1
        freqs[nw] = freqs.get(nw, 0.0) + 1.0

    if not freqs:
        raise ValueError("Not enough meaningful words to summarize (try longer text).")

    # Normalize frequencies to [0,1] by max frequency.
    max_f = max(freqs.values())
    for k in list(freqs.keys()):
        freqs[k] = freqs[k] / max_f

    scored: List[Tuple[int, float]] = []
    for idx, s in enumerate(sentences):
        sw = _tokenize_words(s)
        if not sw:
            continue
        score = 0.0
        denom = 0
        for w in sw:
            nw = _normalize_token(w)
            if not _is_word(nw) or nw in stop:
                continue
            denom += 1
            score += freqs.get(nw, 0.0)

        if denom == 0:
            continue

        # Light normalization: prefer information-dense sentences.
        score = score / math.sqrt(denom)
        scored.append((idx, score))

    if not scored:
        raise ValueError("Could not score sentences (try different input).")

    n = min(max_sentences, len(scored))
    top = sorted(scored, key=lambda x: x[1], reverse=True)[:n]
    top_idxs = sorted(i for i, _ in top)
    summary = " ".join(sentences[i] for i in top_idxs).strip()

    return SummaryResult(
        summary=summary,
        sentence_count=len(top_idxs),
        input_sentence_count=len(sentences),
        input_word_count=word_count,
    )


def _chunk_text_for_abstractive(text: str, max_words: int = 450) -> List[str]:
    """
    Split text into chunks (roughly by words) that fit typical summarization models.
    """
    words = text.split()
    if len(words) <= max_words:
        return [text]

    chunks: List[str] = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        chunks.append(" ".join(words[start:end]))
        start = end
    return chunks


def abstractive_summary(
    text: str,
    *,
    model_name: str = "sshleifer/distilbart-cnn-12-6",
    max_length: int = 160,
    min_length: int = 40,
) -> str:
    """
    Abstractive summarization using HuggingFace transformers.

    This requires the `transformers` and a backend like `torch`.
    """
    text = _clean_text(text)
    if not text:
        raise ValueError("Input text is empty.")

    try:
        from transformers import pipeline
    except Exception as e:  # pragma: no cover
        raise RuntimeError("transformers is not installed. Install it to use abstractive summarization.") from e

    summarizer = pipeline("summarization", model=model_name)
    chunks = _chunk_text_for_abstractive(text)

    outputs: List[str] = []
    for chunk in chunks:
        out = summarizer(chunk, max_length=max_length, min_length=min_length, do_sample=False)
        if out and isinstance(out, list) and "summary_text" in out[0]:
            outputs.append(out[0]["summary_text"].strip())

    return "\n\n".join([o for o in outputs if o]).strip()

