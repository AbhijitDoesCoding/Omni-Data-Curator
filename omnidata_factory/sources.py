"""
sources.py
==========
Document loaders and the unified routing layer for OmniData-Factory.

Architecture
------------
``BaseLoader`` (ABC)
    ├── ``DocumentLoader``  – TXT, HTML, JSON via aiofiles
    ├── ``PDFLoader``       – PDF via PyMuPDF (fitz) in an executor
    └── ``WebLoader``       – HTTP/HTTPS via httpx + BeautifulSoup4

``UnifiedLoader`` (façade)
    Detects source type from URL scheme or file suffix and delegates
    to the appropriate specialist loader.  Concurrency is throttled
    globally via ``asyncio.Semaphore``.

Detection Priority
------------------
1. URL starts with ``http://`` or ``https://``  → WebLoader
2. Suffix is ``.pdf``                            → PDFLoader
3. Suffix in ``.txt | .html | .htm | .json``    → DocumentLoader
4. Anything else                                 → UnsupportedSourceError
"""

from __future__ import annotations

import asyncio
import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlparse

import aiofiles
import httpx
from bs4 import BeautifulSoup

from .exceptions import DocumentLoadError, UnsupportedSourceError
from .models import Document, DocumentType

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------


class BaseLoader(ABC):
    """Abstract base class that all specialist loaders must implement.

    Subclasses must override ``load_single``.  The ``load_multiple`` method
    is provided here and uses ``asyncio.Semaphore`` to cap concurrency,
    preventing resource exhaustion when loading many sources at once.

    Example::

        class MyLoader(BaseLoader):
            async def load_single(self, source: str) -> Document:
                ...
    """

    @abstractmethod
    async def load_single(self, source: str) -> Document:
        """Load and parse a single source into a ``Document``.

        Args:
            source: File path or URL to load.

        Returns:
            A ``Document`` containing the extracted text and metadata.

        Raises:
            DocumentLoadError: If the source cannot be read or parsed.
        """
        ...

    async def load_multiple(
        self,
        sources: List[str],
        max_concurrent: int = 5,
    ) -> List[Document]:
        """Load multiple sources concurrently, throttled by a semaphore.

        Failed sources are logged as warnings and excluded from the
        returned list rather than raising an exception, so a single
        bad source never aborts the entire batch.

        Args:
            sources:        List of file paths or URLs to load.
            max_concurrent: Maximum number of simultaneous load operations.
                            Defaults to 5.

        Returns:
            List of successfully loaded ``Document`` objects.
            May be shorter than ``sources`` if some sources failed.
        """
        semaphore = asyncio.Semaphore(max_concurrent)

        async def _bounded_load(source: str) -> Optional[Document]:
            async with semaphore:
                try:
                    return await self.load_single(source)
                except DocumentLoadError as exc:
                    logger.warning("Skipping source '%s': %s", source, exc)
                    return None

        results = await asyncio.gather(*[_bounded_load(s) for s in sources])
        return [doc for doc in results if doc is not None]


# ---------------------------------------------------------------------------
# Specialist loaders
# ---------------------------------------------------------------------------


class DocumentLoader(BaseLoader):
    """Loader for plain-text, HTML, and JSON files.

    Uses ``aiofiles`` for non-blocking file I/O.  HTML files are parsed
    with ``BeautifulSoup4`` (lxml backend) to strip markup before the
    text is stored in the ``Document``.  JSON payloads are pretty-printed
    to preserve structure as readable text.

    Supported extensions:
        ``.txt``, ``.html``, ``.htm``, ``.json``

    Example::

        loader = DocumentLoader()
        doc = await loader.load_single("/data/readme.txt")
    """

    SUPPORTED_TYPES: Dict[str, DocumentType] = {
        ".txt": DocumentType.TXT,
        ".html": DocumentType.HTML,
        ".htm": DocumentType.HTML,
        ".json": DocumentType.JSON,
    }

    async def load_single(self, source: str) -> Document:
        """Load a TXT, HTML, or JSON file asynchronously.

        Args:
            source: Absolute or relative path to the file.

        Returns:
            A ``Document`` with the extracted text content.

        Raises:
            DocumentLoadError: If the file is not found, unreadable, or
                the extension is not in ``SUPPORTED_TYPES``.
        """
        path = Path(source)
        suffix = path.suffix.lower()

        if suffix not in self.SUPPORTED_TYPES:
            raise DocumentLoadError(
                f"DocumentLoader does not support '{suffix}' files. "
                f"Supported: {list(self.SUPPORTED_TYPES)}",
                source=source,
            )

        try:
            async with aiofiles.open(path, "r", encoding="utf-8", errors="replace") as fh:
                raw: str = await fh.read()
        except FileNotFoundError:
            raise DocumentLoadError(f"File not found: {source}", source=source)
        except OSError as exc:
            raise DocumentLoadError(
                f"OS error reading '{source}': {exc}", source=source
            ) from exc

        doc_type = self.SUPPORTED_TYPES[suffix]

        # --- Post-process by type ---
        if doc_type == DocumentType.HTML:
            soup = BeautifulSoup(raw, "lxml")
            raw = soup.get_text(separator="\n", strip=True)

        elif doc_type == DocumentType.JSON:
            try:
                data = json.loads(raw)
                raw = json.dumps(data, indent=2, ensure_ascii=False)
            except json.JSONDecodeError:
                pass  # Treat as raw text; don't fail the entire load

        file_size: Optional[int] = None
        try:
            file_size = path.stat().st_size
        except OSError:
            pass  # Non-critical; swallow silently

        logger.debug("DocumentLoader: loaded '%s' (%s bytes)", source, file_size)

        return Document(
            raw_text=raw,
            source=source,
            doc_type=doc_type,
            file_size_bytes=file_size,
        )


class PDFLoader(BaseLoader):
    """Loader for PDF files using PyMuPDF (``fitz``).

    Because ``fitz.open()`` is a blocking C-extension call, all PDF
    processing is offloaded to the default ``ThreadPoolExecutor`` via
    ``asyncio.get_event_loop().run_in_executor``, keeping the event loop
    fully unblocked.

    Dependency:
        ``pip install pymupdf``  (imports as ``fitz``)

    Example::

        loader = PDFLoader()
        doc = await loader.load_single("/reports/annual_report.pdf")
    """

    async def load_single(self, source: str) -> Document:
        """Load and extract text from a PDF file asynchronously.

        Delegates the blocking ``fitz`` calls to a thread-pool executor
        so the asyncio event loop is never blocked.

        Args:
            source: Absolute or relative path to the ``.pdf`` file.

        Returns:
            A ``Document`` with concatenated page text separated by
            double newlines.

        Raises:
            DocumentLoadError: If PyMuPDF is not installed, the file is
                missing, or ``fitz`` fails to open/parse the document.
        """
        loop = asyncio.get_event_loop()
        try:
            raw_text, file_size = await loop.run_in_executor(
                None, self._extract_pdf_text, source
            )
        except DocumentLoadError:
            raise
        except Exception as exc:
            raise DocumentLoadError(
                f"Unexpected error loading PDF '{source}': {exc}", source=source
            ) from exc

        logger.debug("PDFLoader: loaded '%s' (%s bytes, %s chars)", source, file_size, len(raw_text))

        return Document(
            raw_text=raw_text,
            source=source,
            doc_type=DocumentType.PDF,
            file_size_bytes=file_size,
        )

    @staticmethod
    def _extract_pdf_text(source: str) -> tuple[str, Optional[int]]:
        """Blocking PDF text extraction using PyMuPDF.

        Intended to be run inside an executor.  Extracts all text from
        every page and joins pages with double newlines.

        Args:
            source: Path to the ``.pdf`` file.

        Returns:
            Tuple of ``(full_text, file_size_bytes)``.

        Raises:
            DocumentLoadError: On import failure, missing file, or parse error.
        """
        try:
            import fitz  # noqa: PLC0415  (lazy import; optional dep)
        except ImportError as exc:
            raise DocumentLoadError(
                "PyMuPDF is not installed. Run: pip install pymupdf",
                source=source,
            ) from exc

        path = Path(source)
        if not path.exists():
            raise DocumentLoadError(f"PDF file not found: {source}", source=source)

        try:
            pdf_doc = fitz.open(str(path))
            page_texts: List[str] = [page.get_text("text") for page in pdf_doc]
            pdf_doc.close()
        except Exception as exc:
            raise DocumentLoadError(
                f"PyMuPDF failed to parse '{source}': {exc}", source=source
            ) from exc

        file_size: Optional[int] = None
        try:
            file_size = path.stat().st_size
        except OSError:
            pass

        return "\n\n".join(page_texts), file_size


class WebLoader(BaseLoader):
    """Loader for remote web pages via HTTP/HTTPS.

    Uses ``httpx.AsyncClient`` for true async HTTP requests.  ``BeautifulSoup4``
    strips noisy tags (``<script>``, ``<style>``, ``<nav>``, ``<footer>``,
    ``<header>``) before extracting visible text.

    The underlying ``httpx.AsyncClient`` is lazily created on first use and
    reused across requests.  Call ``await close()`` (or use ``UnifiedLoader``
    as a context manager) for clean shutdown.

    Args:
        timeout:       HTTP request timeout in seconds (default 30).
        headers:       Custom HTTP headers.  Defaults to a descriptive
                       ``User-Agent`` identifying the bot.

    Example::

        loader = WebLoader(timeout=15.0)
        doc = await loader.load_single("https://example.com/article")
        await loader.close()
    """

    _DEFAULT_USER_AGENT: str = (
        "Mozilla/5.0 (compatible; OmniDataFactory/1.0; "
        "+https://github.com/AbhijitDoesCoding/Omni-Data-Curator)"
    )

    def __init__(
        self,
        timeout: float = 30.0,
        headers: Optional[Dict[str, str]] = None,
    ) -> None:
        self._timeout = timeout
        self._headers: Dict[str, str] = headers or {"User-Agent": self._DEFAULT_USER_AGENT}
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Lazily create and return the shared ``httpx.AsyncClient``."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=self._timeout,
                headers=self._headers,
                follow_redirects=True,
            )
        return self._client

    async def close(self) -> None:
        """Close the underlying HTTP client and release its connections.

        Should be called when the loader is no longer needed.  This is
        handled automatically by ``UnifiedLoader.close()``.
        """
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            logger.debug("WebLoader: HTTP client closed.")

    async def load_single(self, source: str) -> Document:
        """Fetch and extract visible text from a web URL.

        Args:
            source: A fully-qualified ``http://`` or ``https://`` URL.

        Returns:
            A ``Document`` with clean visible text extracted from the page.

        Raises:
            DocumentLoadError: On HTTP errors (4xx/5xx), network errors,
                or timeouts.
        """
        client = await self._get_client()

        try:
            response = await client.get(source)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise DocumentLoadError(
                f"HTTP {exc.response.status_code} fetching '{source}'",
                source=source,
            ) from exc
        except httpx.TimeoutException as exc:
            raise DocumentLoadError(
                f"Request timed out after {self._timeout}s for '{source}'",
                source=source,
            ) from exc
        except httpx.RequestError as exc:
            raise DocumentLoadError(
                f"Network error fetching '{source}': {exc}", source=source
            ) from exc

        content_type: str = response.headers.get("content-type", "")
        soup = BeautifulSoup(response.text, "lxml")

        # Strip non-content tags before extracting text
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()

        raw_text: str = soup.get_text(separator="\n", strip=True)
        file_size: int = len(response.content)

        logger.debug(
            "WebLoader: fetched '%s' (HTTP %s, %s bytes)",
            source,
            response.status_code,
            file_size,
        )

        return Document(
            raw_text=raw_text,
            source=source,
            doc_type=DocumentType.URL,
            file_size_bytes=file_size,
            metadata={
                "content_type": content_type,
                "status_code": response.status_code,
                "final_url": str(response.url),
            },
        )


# ---------------------------------------------------------------------------
# Unified router
# ---------------------------------------------------------------------------


class UnifiedLoader:
    """Traffic controller that routes sources to the correct specialist loader.

    Automatically detects the source type from the URL scheme or file suffix
    and delegates to the appropriate ``BaseLoader`` implementation.

    The ``UnifiedLoader`` is the primary entry point for document ingestion.
    It owns all specialist loaders and is responsible for their lifecycle,
    including async cleanup via ``close()``.

    Args:
        max_concurrent: Maximum simultaneous load operations across all
                        source types (default 5).
        web_timeout:    HTTP timeout in seconds for ``WebLoader`` (default 30).

    Example::

        loader = UnifiedLoader()
        docs = await loader.load_multiple([
            "/data/report.pdf",
            "https://example.com",
            "/notes/readme.txt",
        ])
        await loader.close()
    """

    _WEB_SCHEMES = {"http", "https"}
    _PDF_SUFFIX = ".pdf"

    def __init__(
        self,
        max_concurrent: int = 5,
        web_timeout: float = 30.0,
    ) -> None:
        self._max_concurrent = max_concurrent
        self._web_loader = WebLoader(timeout=web_timeout)
        self._pdf_loader = PDFLoader()
        self._doc_loader = DocumentLoader()

        # Internal routing table — extend here to add new loader types
        self._routing_table: Dict[str, BaseLoader] = {
            "web": self._web_loader,
            "pdf": self._pdf_loader,
            "document": self._doc_loader,
        }

    def _detect_source_type(self, source: str) -> str:
        """Classify a source string into a routing key.

        Args:
            source: A file path or URL string.

        Returns:
            One of ``"web"``, ``"pdf"``, or ``"document"``.

        Raises:
            UnsupportedSourceError: If the source cannot be classified.
        """
        parsed = urlparse(source)
        if parsed.scheme in self._WEB_SCHEMES:
            return "web"

        path = Path(source)
        suffix = path.suffix.lower()

        if suffix == self._PDF_SUFFIX:
            return "pdf"

        if suffix in DocumentLoader.SUPPORTED_TYPES:
            return "document"

        raise UnsupportedSourceError(
            f"Cannot determine loader for '{source}'. "
            f"Supported: .pdf, .txt, .html, .htm, .json, http://, https://",
            source=source,
        )

    def _get_loader(self, source: str) -> BaseLoader:
        """Return the appropriate specialist loader for the given source.

        Args:
            source: A file path or URL string.

        Returns:
            The matching ``BaseLoader`` subclass instance.

        Raises:
            UnsupportedSourceError: If no loader can handle the source.
        """
        source_type = self._detect_source_type(source)
        return self._routing_table[source_type]

    async def load_single(self, source: str) -> Document:
        """Detect source type and delegate to the appropriate loader.

        Args:
            source: File path or URL to load.

        Returns:
            A ``Document`` populated by the specialist loader.

        Raises:
            UnsupportedSourceError: If the source type is not supported.
            DocumentLoadError:      If the specialist loader fails.
        """
        loader = self._get_loader(source)
        return await loader.load_single(source)

    async def load_multiple(self, sources: List[str]) -> List[Document]:
        """Load multiple sources concurrently, routing each to the right loader.

        Concurrency is capped by ``max_concurrent`` (set at construction).
        Sources that fail are skipped with a warning log entry; they do not
        prevent the remaining sources from loading.

        Args:
            sources: List of file paths or URLs to load.

        Returns:
            List of successfully loaded ``Document`` objects.
        """
        semaphore = asyncio.Semaphore(self._max_concurrent)

        async def _bounded_load(source: str) -> Optional[Document]:
            async with semaphore:
                try:
                    return await self.load_single(source)
                except (DocumentLoadError, UnsupportedSourceError) as exc:
                    logger.warning("UnifiedLoader: skipping '%s' — %s", source, exc)
                    return None
                except Exception as exc:
                    logger.error(
                        "UnifiedLoader: unexpected error for '%s': %s",
                        source,
                        exc,
                        exc_info=True,
                    )
                    return None

        results = await asyncio.gather(*[_bounded_load(s) for s in sources])
        loaded = [doc for doc in results if doc is not None]
        logger.info(
            "UnifiedLoader: %d/%d source(s) loaded successfully.",
            len(loaded),
            len(sources),
        )
        return loaded

    async def close(self) -> None:
        """Close all loaders that hold persistent resources (e.g. HTTP clients)."""
        await self._web_loader.close()
        logger.debug("UnifiedLoader: all resources released.")
