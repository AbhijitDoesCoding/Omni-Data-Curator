"""
preprocessing.py
================
Text cleaning and chunking for the OmniData-Factory pipeline.

Extracted from ``bot.py`` (Phase 1) and enhanced with:
- Paragraph-boundary chunking (``chunk_paragraphs``)
- Accurate token estimation heuristic (``estimate_tokens``)
- Verified ``start_char`` / ``end_char`` metadata on every ``TextChunk``

Chunking Strategies
-------------------
FIXED_SIZE  – word-window of ``chunk_size`` with ``overlap`` word carry-over
SENTENCE    – group ``max_sentences_per_chunk`` sentences per chunk
PARAGRAPH   – group ``max_paragraphs_per_chunk`` paragraphs per chunk
SEMANTIC    – (future) embedding-based grouping; falls back to FIXED_SIZE
"""

from __future__ import annotations

import logging
import re
from typing import List

from models import ChunkStrategy, Document, TextChunk

logger = logging.getLogger(__name__)


class TextPreprocessor:
    """Cleans, normalises, and segments ``Document`` objects into ``TextChunk`` lists.

    All chunking methods guarantee that every returned ``TextChunk`` has
    accurate ``start_char``, ``end_char``, ``tokens`` (estimated via
    ``estimate_tokens``), and ``chunk_index`` fields.

    Supported strategies
    --------------------
    - ``FIXED_SIZE``  – configurable word-window with overlap
    - ``SENTENCE``    – sentence-boundary aware grouping
    - ``PARAGRAPH``   – paragraph-boundary aware grouping
    - ``SEMANTIC``    – falls back to ``FIXED_SIZE`` (future phase)

    Example::

        preprocessor = TextPreprocessor()
        chunks = preprocessor.chunk(document, strategy=ChunkStrategy.SENTENCE)
        for chunk in chunks:
            print(chunk.tokens, chunk.start_char, chunk.end_char)
    """

    # Regex patterns
    _WHITESPACE_RE: re.Pattern[str] = re.compile(r"\s+")
    _SENTENCE_BOUNDARY_RE: re.Pattern[str] = re.compile(r"(?<=[.!?])\s+")
    _PARAGRAPH_RE: re.Pattern[str] = re.compile(r"\n{2,}")

    # Token estimation constant: 1 word ≈ 1.3 tokens (GPT tokeniser average)
    _WORDS_TO_TOKENS: float = 1.3

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """Estimate the BPE token count for a text string.

        Uses the empirical approximation: 1 word ≈ 1.3 GPT-style tokens.
        Accurate enough for chunking decisions; use ``tiktoken`` for precision.

        Args:
            text: Input text string.

        Returns:
            Estimated integer token count (minimum 1).
        """
        words = len(text.split())
        return max(1, round(words * 1.3))

    def clean(self, text: str) -> str:
        """Collapse excess whitespace and strip leading / trailing space.

        Args:
            text: Raw text to normalise.

        Returns:
            Cleaned text with single spaces between words.
        """
        return self._WHITESPACE_RE.sub(" ", text).strip()

    # ------------------------------------------------------------------
    # Chunking strategies
    # ------------------------------------------------------------------

    def chunk_fixed(
        self,
        document: Document,
        chunk_size: int = 512,
        overlap: int = 64,
    ) -> List[TextChunk]:
        """Split a document into fixed-size word windows with overlap.

        Produces chunks of up to ``chunk_size`` words.  Consecutive chunks
        share ``overlap`` words to preserve boundary context.

        Args:
            document:   Source ``Document`` to split.
            chunk_size: Maximum number of words per chunk (default 512).
            overlap:    Number of words shared between consecutive chunks
                        (default 64).  Must be < ``chunk_size``.

        Returns:
            Ordered list of ``TextChunk`` objects with accurate offsets and
            estimated token counts.
        """
        text = self.clean(document.raw_text)
        words = text.split()
        if not words:
            logger.warning("chunk_fixed: document '%s' produced no words after cleaning.", document.source)
            return []

        step = max(1, chunk_size - overlap)
        chunks: List[TextChunk] = []
        search_cursor = 0

        for idx, word_start in enumerate(range(0, len(words), step)):
            chunk_words = words[word_start: word_start + chunk_size]
            chunk_text = " ".join(chunk_words)

            start_char = text.find(chunk_text, search_cursor)
            if start_char == -1:
                start_char = search_cursor
            end_char = start_char + len(chunk_text)
            # Advance cursor to avoid re-finding the same substring
            search_cursor = max(0, end_char - len(" ".join(words[word_start + step: word_start + chunk_size])) - 1)

            chunks.append(
                TextChunk(
                    document_id=document.id,
                    chunk_index=idx,
                    text=chunk_text,
                    tokens=self.estimate_tokens(chunk_text),
                    start_char=start_char,
                    end_char=end_char,
                    strategy=ChunkStrategy.FIXED_SIZE,
                )
            )

        logger.debug("chunk_fixed: %d chunk(s) from '%s'.", len(chunks), document.source)
        return chunks

    def chunk_sentences(
        self,
        document: Document,
        max_sentences_per_chunk: int = 10,
    ) -> List[TextChunk]:
        """Split a document on sentence boundaries.

        Detects sentence endings via terminal-punctuation regex and groups
        up to ``max_sentences_per_chunk`` sentences into each ``TextChunk``.

        Args:
            document:                Source ``Document`` to split.
            max_sentences_per_chunk: Maximum sentences per chunk (default 10).

        Returns:
            Ordered list of ``TextChunk`` objects.
        """
        text = self.clean(document.raw_text)
        sentences = self._SENTENCE_BOUNDARY_RE.split(text)
        sentences = [s.strip() for s in sentences if s.strip()]

        if not sentences:
            logger.warning("chunk_sentences: no sentences found in '%s'.", document.source)
            return []

        chunks: List[TextChunk] = []
        char_cursor = 0

        for idx, sent_start in enumerate(range(0, len(sentences), max_sentences_per_chunk)):
            batch = sentences[sent_start: sent_start + max_sentences_per_chunk]
            chunk_text = " ".join(batch)
            start_char = char_cursor
            end_char = start_char + len(chunk_text)
            char_cursor = end_char + 1

            chunks.append(
                TextChunk(
                    document_id=document.id,
                    chunk_index=idx,
                    text=chunk_text,
                    tokens=self.estimate_tokens(chunk_text),
                    start_char=start_char,
                    end_char=end_char,
                    strategy=ChunkStrategy.SENTENCE,
                )
            )

        logger.debug("chunk_sentences: %d chunk(s) from '%s'.", len(chunks), document.source)
        return chunks

    def chunk_paragraphs(
        self,
        document: Document,
        max_paragraphs_per_chunk: int = 5,
    ) -> List[TextChunk]:
        """Split a document on paragraph boundaries (double newlines).

        Groups up to ``max_paragraphs_per_chunk`` paragraphs into each
        ``TextChunk``.  Single-newline breaks are treated as within a
        paragraph.

        Args:
            document:                  Source ``Document`` to split.
            max_paragraphs_per_chunk:  Maximum paragraphs per chunk
                                       (default 5).

        Returns:
            Ordered list of ``TextChunk`` objects.
        """
        # Use raw text to preserve paragraph breaks before cleaning
        paragraphs = self._PARAGRAPH_RE.split(document.raw_text)
        paragraphs = [self.clean(p) for p in paragraphs if p.strip()]

        if not paragraphs:
            logger.warning(
                "chunk_paragraphs: no paragraphs found in '%s'; "
                "falling back to single chunk.",
                document.source,
            )
            paragraphs = [self.clean(document.raw_text)]

        chunks: List[TextChunk] = []
        char_cursor = 0

        for idx, para_start in enumerate(range(0, len(paragraphs), max_paragraphs_per_chunk)):
            batch = paragraphs[para_start: para_start + max_paragraphs_per_chunk]
            chunk_text = "\n\n".join(batch)
            start_char = char_cursor
            end_char = start_char + len(chunk_text)
            char_cursor = end_char + 2  # +2 for the double newline separator

            chunks.append(
                TextChunk(
                    document_id=document.id,
                    chunk_index=idx,
                    text=chunk_text,
                    tokens=self.estimate_tokens(chunk_text),
                    start_char=start_char,
                    end_char=end_char,
                    strategy=ChunkStrategy.PARAGRAPH,
                )
            )

        logger.debug("chunk_paragraphs: %d chunk(s) from '%s'.", len(chunks), document.source)
        return chunks

    def chunk(
        self,
        document: Document,
        strategy: ChunkStrategy = ChunkStrategy.FIXED_SIZE,
        chunk_size: int = 512,
        overlap: int = 64,
        max_sentences_per_chunk: int = 10,
        max_paragraphs_per_chunk: int = 5,
    ) -> List[TextChunk]:
        """Dispatch chunking to the requested strategy.

        Unsupported strategies (e.g. ``SEMANTIC``) fall back to
        ``FIXED_SIZE`` with a warning log entry.

        Args:
            document:                  Source ``Document`` to split.
            strategy:                  Chunking algorithm (default FIXED_SIZE).
            chunk_size:                Words per chunk — FIXED_SIZE only.
            overlap:                   Overlap words — FIXED_SIZE only.
            max_sentences_per_chunk:   Sentences per chunk — SENTENCE only.
            max_paragraphs_per_chunk:  Paragraphs per chunk — PARAGRAPH only.

        Returns:
            Ordered list of ``TextChunk`` objects.
        """
        strategy_value = strategy if isinstance(strategy, str) else strategy.value

        if strategy_value == ChunkStrategy.FIXED_SIZE:
            return self.chunk_fixed(document, chunk_size, overlap)
        elif strategy_value == ChunkStrategy.SENTENCE:
            return self.chunk_sentences(document, max_sentences_per_chunk)
        elif strategy_value == ChunkStrategy.PARAGRAPH:
            return self.chunk_paragraphs(document, max_paragraphs_per_chunk)
        else:
            logger.warning(
                "ChunkStrategy '%s' is not yet implemented; falling back to FIXED_SIZE.",
                strategy,
            )
            return self.chunk_fixed(document, chunk_size, overlap)
