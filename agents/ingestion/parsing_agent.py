"""
agents/ingestion/parsing_agent.py — PDF Parsing Agent

Extracts clean text from clinical/research PDFs using PyMuPDF (fitz).
Handles multi-column layouts, strips headers/footers/page numbers,
and captures document metadata (title, authors, page count).
"""

from __future__ import annotations

import re
import logging
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF

from core.models import Document, DocumentMetadata

logger = logging.getLogger(__name__)


# ── Regex patterns for cleaning ───────────────────────────────────────

# Page numbers: standalone digits, "Page X", "X of Y"
_PAGE_NUM_RE = re.compile(
    r"^\s*(?:page\s*)?\d+(?:\s*(?:of|/)\s*\d+)?\s*$",
    re.IGNORECASE,
)

# Common header/footer artifacts (running headers, copyright lines)
_HEADER_FOOTER_RE = re.compile(
    r"^\s*(?:"
    r"©.*|"
    r"all rights reserved.*|"
    r"doi\s*:\s*\S+|"
    r"http[s]?://\S+|"
    r"journal\s+of\s+.*|"
    r"proceedings\s+of\s+.*|"
    r"vol(?:ume)?\.?\s*\d+.*|"
    r"accepted\s+\d{1,2}\s+\w+\s+\d{4}|"
    r"published\s+\d{1,2}\s+\w+\s+\d{4}"
    r")\s*$",
    re.IGNORECASE,
)

# Excessive whitespace
_MULTI_SPACE_RE = re.compile(r"[ \t]{3,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

# ── Bibliographic extraction patterns ─────────────────────────────────

# DOI: "10.1234/something" or "doi: 10.1234/something"
_DOI_RE = re.compile(
    r"\b(10\.\d{4,9}/[^\s,;'\"\]\)]{3,})\b",
)

# Year: standalone 4-digit year (1900–2099)
_YEAR_RE = re.compile(
    r"\b((?:19|20)\d{2})\b",
)

# Journal / conference name patterns
_JOURNAL_RE = re.compile(
    r"(?:(?:published\s+(?:in|by)|(?:journal|conference|proceedings)\s+(?:of|on)?)"
    r"\s*:?\s*)?([A-Z][A-Za-z\s&:,\-]+(?:Journal|Review|Letters|Conference|"
    r"Proceedings|Transactions|Annals|Archives|Lancet|BMJ|JAMA|Nature|Science|"
    r"PLOS|Cell|Radiology|Neurology|Circulation|Pediatrics|Medicine))"
    r"[\s,;.]*",
    re.IGNORECASE,
)

# Volume / Issue: "Vol. 12", "Volume 34, Issue 5", "34(5)"
_VOL_ISSUE_RE = re.compile(
    r"(?:vol(?:ume)?\.?\s*(\d+))"
    r"(?:[,;\s]+(?:no\.?|issue|iss\.?)\s*(\d+))?"
    r"|\b(\d{1,4})\((\d{1,4})\)",
    re.IGNORECASE,
)

# Pages: "pp. 123-456", "pages 12–34"
_PAGES_RE = re.compile(
    r"(?:pp?\.?|pages?)\s*(\d+)\s*[-–—]\s*(\d+)",
    re.IGNORECASE,
)

# URL
_URL_RE = re.compile(
    r"(https?://[^\s<>\"'\]\)]+)",
)


class ParsingAgent:
    """
    Extracts structured text from PDF files.

    Usage:
        agent = ParsingAgent()
        doc = agent.parse("path/to/paper.pdf")
        print(doc.metadata.title)
        print(doc.full_text[:500])
    """

    def parse(self, pdf_path: str | Path) -> Document:
        """
        Parse a PDF file and return a Document with cleaned text.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            A Document with per-page text, full concatenated text,
            and extracted metadata.

        Raises:
            FileNotFoundError: If the PDF path does not exist.
            RuntimeError: If the PDF cannot be opened (corrupted / encrypted).
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        logger.info(f"Parsing PDF: {pdf_path.name}")

        try:
            pdf_doc = fitz.open(str(pdf_path))
        except Exception as e:
            raise RuntimeError(
                f"Cannot open PDF '{pdf_path.name}': {e}"
            ) from e

        pages: list[str] = []
        for page_num in range(len(pdf_doc)):
            page = pdf_doc[page_num]
            raw_text = page.get_text("text")
            cleaned = self._clean_page(raw_text)
            pages.append(cleaned)

        full_text = "\n\n".join(pages)

        # Extract metadata from first page
        metadata = self._extract_metadata(
            pages=pages,
            pdf_doc=pdf_doc,
            pdf_path=pdf_path,
        )

        pdf_doc.close()

        doc = Document(
            filename=pdf_path.name,
            full_text=full_text,
            pages=pages,
            metadata=metadata,
        )

        logger.info(
            f"Parsed '{pdf_path.name}': {metadata.page_count} pages, "
            f"{len(full_text)} chars"
        )
        return doc

    # ── Private helpers ───────────────────────────────────────────────

    def _clean_page(self, raw_text: str) -> str:
        """Remove noise from a single page's extracted text."""
        lines = raw_text.split("\n")
        cleaned_lines: list[str] = []

        for line in lines:
            stripped = line.strip()

            # Skip empty lines (will consolidate later)
            if not stripped:
                cleaned_lines.append("")
                continue

            # Skip page numbers
            if _PAGE_NUM_RE.match(stripped):
                continue

            # Skip common header/footer lines
            if _HEADER_FOOTER_RE.match(stripped):
                continue

            # Collapse excessive inline whitespace (column artifacts)
            cleaned = _MULTI_SPACE_RE.sub("  ", line)
            cleaned_lines.append(cleaned)

        text = "\n".join(cleaned_lines)

        # Consolidate excessive blank lines
        text = _MULTI_NEWLINE_RE.sub("\n\n", text)

        return text.strip()

    def _extract_metadata(
        self,
        pages: list[str],
        pdf_doc: fitz.Document,
        pdf_path: Path,
    ) -> DocumentMetadata:
        """Extract title, authors, structural, and bibliographic metadata."""
        page_count = len(pdf_doc)
        file_size = pdf_path.stat().st_size

        # Try PDF metadata first
        pdf_meta = pdf_doc.metadata or {}
        title = (pdf_meta.get("title") or "").strip()
        author_str = (pdf_meta.get("author") or "").strip()

        # Fallback: use first non-empty line of page 1 as title
        if not title and pages:
            first_lines = [
                l.strip() for l in pages[0].split("\n") if l.strip()
            ]
            if first_lines:
                # Title is usually the longest line in the top portion
                top_lines = first_lines[:5]
                title = max(top_lines, key=len)

        # Parse authors from PDF metadata or first page
        authors: list[str] = []
        if author_str:
            # Split on common delimiters: comma, semicolon, "and"
            authors = re.split(r"[;,]|\band\b", author_str)
            authors = [a.strip() for a in authors if a.strip()]

        # Fallback: extract authors from page 1 text (between title and Abstract)
        if not authors and pages and title:
            page1 = pages[0]

            # Locate the title in the page text to find where authors start
            title_pos = page1.find(title[:40])
            if title_pos < 0:
                # Try matching without extra whitespace
                title_words = title.split()[:5]
                title_pattern = r"\s+".join(re.escape(w) for w in title_words)
                m = re.search(title_pattern, page1, re.IGNORECASE)
                title_pos = m.start() if m else 0

            # Authors appear AFTER the title, BEFORE "Abstract"
            # Find end of title text
            title_end_pos = title_pos + len(title)
            # Also scan past any continuation of title on next line
            next_nl = page1.find("\n", title_end_pos)
            if next_nl > 0 and next_nl < title_end_pos + 80:
                title_end_pos = next_nl

            # Find Abstract/Introduction boundary
            abstract_match = re.search(
                r"\b(ABSTRACT|Abstract|INTRODUCTION|Keywords)\b",
                page1[title_end_pos:]
            )
            if abstract_match:
                end_idx = title_end_pos + abstract_match.start()
            else:
                end_idx = min(len(page1), title_end_pos + 500)

            author_zone = page1[title_end_pos:end_idx]

            # ── STEP 1: Filter out affiliation/institution lines FIRST ───
            # (Must happen before digit cleanup to avoid merging names with affiliations)
            _SKIP_RE = re.compile(
                r"(?:University|Department|Laboratory|Faculty|Institute|"
                r"School|College|Hospital|Center|Centre|Corresponding|"
                r"Received|accepted|publication|current version|"
                r"Digital Object|doi:|http|www\.|"
                r"supported by|grant\b|This work|Polydisciplinary|"
                r"InterDisciplinary|Applied Research|"
                r"\d{4,5}\s*,?\s*[A-Z])",   # postal codes like "80000, Morocco"
                re.IGNORECASE,
            )
            name_lines = []
            for line in author_zone.split("\n"):
                stripped = line.strip()
                if not stripped or len(stripped) < 2:
                    continue
                if _SKIP_RE.search(stripped):
                    continue
                name_lines.append(stripped)

            # ── STEP 2: Join surviving lines and clean IEEE / digit artifacts ─
            cleaned = " , ".join(name_lines)
            # Remove IEEE membership suffixes
            cleaned = re.sub(
                r",?\s*(?:Senior\s+|Graduate\s+Student\s+|Life\s+)?(?:Member|Fellow),?\s*IEEE",
                "", cleaned, flags=re.IGNORECASE
            )
            # Remove superscript digits (e.g., "SALIM1,2" or standalone "3")
            cleaned = re.sub(r"(?<=[A-Za-z])\s*\d+(?:\s*,\s*\d+)*", "", cleaned)
            cleaned = re.sub(r"^\d+(?:\s*,\s*\d+)*\s*,?\s*", "", cleaned)
            cleaned = re.sub(r"\s*,\s*\d+(?:\s*,\s*\d+)*\s*,", ",", cleaned)
            # Remove email addresses
            cleaned = re.sub(r"\(?\S+@\S+\.\S+\)?", "", cleaned)

            # Join remaining and split into individual names
            flat = cleaned.strip().strip(",").strip()

            if flat and len(flat) > 3:
                # Split on comma, semicolon, "AND", "&"
                raw_names = re.split(
                    r"\s*[,;]\s*|\s+AND\s+|\s+and\s+|\s*&\s*", flat
                )
                valid_names = []
                for name in raw_names:
                    name = name.strip().strip(",").strip()
                    name = re.sub(r"^[\(\[\{]+|[\)\]\}]+$", "", name).strip()
                    if not name or len(name) < 3:
                        continue
                    if not re.search(r"[A-Z]", name):
                        continue
                    # Mostly letters (>60%)
                    letter_count = sum(1 for c in name if c.isalpha())
                    if letter_count / max(len(name), 1) < 0.6:
                        continue
                    if len(name) > 50:
                        continue
                    # Title-case ALL CAPS names
                    if name.isupper() and len(name) > 2:
                        name = name.title()
                    # Remove leading/trailing "and" / "And" artifacts
                    name = re.sub(r"^(?:and|And|AND)\s+", "", name).strip()
                    name = re.sub(r"\s+(?:and|And|AND)$", "", name).strip()
                    if name and len(name) >= 3:
                        valid_names.append(name)

                if 1 <= len(valid_names) <= 20:
                    authors = valid_names

        # ── Bibliographic extraction (DOI, year, journal, etc.) ───────
        # Scan the first 2 pages (where bib info usually appears)
        bib_text = "\n".join(pages[:2]) if pages else ""

        doi = ""
        doi_match = _DOI_RE.search(bib_text)
        if doi_match:
            doi = doi_match.group(1).rstrip(".")

        year = ""
        # Prefer year from PDF metadata (creation date)
        creation_date = (pdf_meta.get("creationDate") or "").strip()
        year_from_meta = _YEAR_RE.search(creation_date)
        if year_from_meta:
            year = year_from_meta.group(1)
        else:
            # Fallback 1: extract year from DOI string (e.g., "10.1016/j.2023.xxx")
            if doi:
                doi_year = _YEAR_RE.search(doi)
                if doi_year:
                    year = doi_year.group(1)

        if not year:
            # Fallback 2: first plausible year in the top ~500 chars
            header_area = bib_text[:500] if bib_text else ""
            year_match = _YEAR_RE.search(header_area)
            if year_match:
                year = year_match.group(1)

        if not year:
            # Fallback 3: broader scan in first 1500 chars
            year_match = _YEAR_RE.search(bib_text[:1500])
            if year_match:
                year = year_match.group(1)

        journal = ""
        journal_match = _JOURNAL_RE.search(bib_text)
        if journal_match:
            journal = journal_match.group(1).strip()

        volume, issue = "", ""
        vol_match = _VOL_ISSUE_RE.search(bib_text)
        if vol_match:
            volume = (vol_match.group(1) or vol_match.group(3) or "").strip()
            issue = (vol_match.group(2) or vol_match.group(4) or "").strip()

        page_range = ""
        pages_match = _PAGES_RE.search(bib_text)
        if pages_match:
            page_range = f"{pages_match.group(1)}-{pages_match.group(2)}"

        url = ""
        url_match = _URL_RE.search(bib_text)
        if url_match:
            url = url_match.group(1).rstrip(".")

        return DocumentMetadata(
            title=title,
            authors=authors,
            page_count=page_count,
            file_size_bytes=file_size,
            doi=doi,
            journal=journal,
            year=year,
            volume=volume,
            issue=issue,
            url=url,
            pages=page_range,
        )

    def parse_multiple(
        self, pdf_paths: list[str | Path]
    ) -> list[Document]:
        """Parse multiple PDFs and return a list of Documents."""
        documents: list[Document] = []
        for path in pdf_paths:
            try:
                doc = self.parse(path)
                documents.append(doc)
            except Exception as e:
                logger.error(f"Failed to parse '{path}': {e}")
        return documents
