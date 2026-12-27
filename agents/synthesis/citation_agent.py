"""
agents/synthesis/citation_agent.py — Citation, Attribution & Reference Management Agent

Provides three components:
  1. CitationRegistry  — Session-level stable reference numbers for documents.
  2. ClaimAttributor   — Decomposes answers into atomic claims and verifies
                         each against source chunks with document-level provenance.
  3. CitationFormatter — Injects inline [N] citations and renders reference lists.

Usage:
    registry = CitationRegistry()
    registry.register(doc_id="abc123", filename="paper.pdf", metadata=doc.metadata)

    attributor = ClaimAttributor()
    report = attributor.attribute(answer, search_results, registry)

    formatter = CitationFormatter()
    cited = formatter.inject_citations(answer, report)
    refs = formatter.render_reference_list(report.reference_list)
"""

from __future__ import annotations

import json
import logging
import re
from typing import Optional

from groq import Groq

from core.groq_pool import get_groq_pool

from core.config import get_settings
from core.models import (
    AttributionReport,
    BibliographicMetadata,
    CitationEntry,
    ClaimAttribution,
    DocumentMetadata,
    EvidenceStatus,
    SearchResult,
)

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════
#  1. CITATION REGISTRY
# ══════════════════════════════════════════════════════════════════════

class CitationRegistry:
    """
    Session-level registry that assigns stable, monotonically increasing
    reference numbers to documents.

    Thread-safe for single-process Streamlit use. Designed to be stored
    in ``st.session_state`` so numbers persist across reruns.
    """

    def __init__(self):
        self._entries: dict[str, CitationEntry] = {}   # doc_id -> entry
        self._by_number: dict[int, CitationEntry] = {} # ref_number -> entry
        self._next_ref: int = 1

    def clear(self):
        """Reset the registry, removing all registered documents."""
        self._entries.clear()
        self._by_number.clear()
        self._next_ref = 1

    # ── Registration ─────────────────────────────────────────────────

    def register(
        self,
        doc_id: str,
        filename: str,
        metadata: Optional[DocumentMetadata] = None,
    ) -> int:
        """
        Register a document and return its stable reference number.

        If the document (by doc_id) is already registered, returns the
        existing reference number without changing anything.

        Args:
            doc_id:   Unique document identifier (from Document.id).
            filename: Original PDF filename.
            metadata: Parsed document metadata (title, authors, DOI, etc.).

        Returns:
            The integer reference number assigned to this document.
        """
        if doc_id in self._entries:
            return self._entries[doc_id].ref_number

        ref = self._next_ref
        self._next_ref += 1

        bib = BibliographicMetadata()
        title = filename
        authors: list[str] = []

        if metadata:
            title = metadata.title or filename
            authors = metadata.authors
            bib = BibliographicMetadata(
                doi=metadata.doi,
                journal=metadata.journal,
                year=metadata.year,
                volume=metadata.volume,
                issue=metadata.issue,
                url=metadata.url,
                pages=metadata.pages,
            )

        entry = CitationEntry(
            ref_number=ref,
            doc_id=doc_id,
            filename=filename,
            title=title,
            authors=authors,
            bibliographic=bib,
        )
        self._entries[doc_id] = entry
        self._by_number[ref] = entry

        logger.info(
            f"Registered [{ref}] {filename}"
            f" (DOI={bib.doi or 'N/A'}, Year={bib.year or 'N/A'})"
        )
        return ref

    # ── Lookups ──────────────────────────────────────────────────────

    def get_entry(self, ref_number: int) -> Optional[CitationEntry]:
        return self._by_number.get(ref_number)

    def get_by_doc_id(self, doc_id: str) -> Optional[CitationEntry]:
        return self._entries.get(doc_id)

    def get_by_filename(self, filename: str) -> Optional[CitationEntry]:
        for e in self._entries.values():
            if e.filename == filename:
                return e
        return None

    def get_ref_for_doc(self, doc_id: str) -> int:
        """Return the ref number for a doc_id, or 0 if not registered."""
        entry = self._entries.get(doc_id)
        return entry.ref_number if entry else 0

    def get_all(self) -> list[CitationEntry]:
        """Return all entries sorted by reference number."""
        return sorted(self._entries.values(), key=lambda e: e.ref_number)

    @property
    def size(self) -> int:
        return len(self._entries)

    # ── Rich citation label formatting ───────────────────────────────

    @staticmethod
    def format_citation_label(entry: CitationEntry) -> str:
        """
        Format a rich citation label for display.

        Examples:
            '[1] Smith et al. (2023)'
            '[2] Johnson, Lee (2024)'
            '[3] Paper Title'
        """
        ref = f"[{entry.ref_number}]"

        # Build author short form
        author_part = ""
        if entry.authors:
            if len(entry.authors) == 1:
                author_part = entry.authors[0]
            elif len(entry.authors) == 2:
                author_part = f"{entry.authors[0]}, {entry.authors[1]}"
            else:
                author_part = f"{entry.authors[0]} et al."

        # Build year part
        year_part = ""
        if entry.bibliographic.year:
            year_part = f"({entry.bibliographic.year})"

        # Compose label
        if author_part and year_part:
            return f"{ref} {author_part} {year_part}"
        elif author_part:
            return f"{ref} {author_part}"
        elif year_part:
            return f"{ref} {entry.title[:50]} {year_part}"
        else:
            return f"{ref} {entry.title[:60]}"

    @staticmethod
    def format_citation_text(entry: CitationEntry) -> str:
        """
        Format the full citation text for the 📌 Citation metadata field.

        Examples:
            '[1] — Z. Hu et al., "Advancing Healthcare with LLMs,"
                   This review, Vol. 12, pp. 2371-2398, 2025. DOI: 10.1109/...'
        """
        ref = f"[{entry.ref_number}]"
        parts = [ref, " — "]

        # Authors (full list, up to 3 then et al.)
        if entry.authors:
            if len(entry.authors) <= 3:
                parts.append(", ".join(entry.authors))
            else:
                parts.append(
                    f"{entry.authors[0]}, {entry.authors[1]}, {entry.authors[2]} et al."
                )
            parts.append(', ')
        
        # Title in quotes
        parts.append(f'"{entry.title}"')

        bib = entry.bibliographic

        # Journal, volume, issue, pages
        if bib.journal:
            parts.append(f", {bib.journal}")
            if bib.volume:
                parts.append(f", Vol. {bib.volume}")
            if bib.issue:
                parts.append(f", No. {bib.issue}")
            if bib.pages:
                parts.append(f", pp. {bib.pages}")

        # Year
        if bib.year:
            parts.append(f", {bib.year}")

        parts.append(".")

        # DOI
        if bib.doi:
            parts.append(f" DOI: {bib.doi}")

        return "".join(parts)

    # ── Context building ─────────────────────────────────────────────

    def build_cited_context(
        self,
        search_results: list[SearchResult],
        max_chars: int = 6000,
        max_chunks: int = 5,
    ) -> str:
        """
        Build an LLM context string where each chunk is prefixed with
        its stable reference number [N], so the model can cite properly.

        Args:
            search_results: Ranked search results (best first).
            max_chars:      Hard character cap on assembled context.
            max_chunks:     Maximum chunks to include.

        Returns:
            A citation-annotated context string.
        """
        parts: list[str] = []
        total_len = 0

        for i, r in enumerate(search_results[:max_chunks], 1):
            c = r.chunk
            ref = self.get_ref_for_doc(c.doc_id)
            ref_tag = f"[{ref}]" if ref else "[?]"

            entry = (
                f"[Source {i} — Ref {ref_tag}] "
                f"(File: {c.doc_filename}, Page: {c.page_num+1}, "
                f"Relevance: {r.source})\n{c.text}"
            )
            if total_len + len(entry) > max_chars:
                remaining = max_chars - total_len
                if remaining > 100:
                    parts.append(entry[:remaining] + " ...[truncated]")
                break
            parts.append(entry)
            total_len += len(entry)

        return "\n\n---\n\n".join(parts)

    # ── Formatting ───────────────────────────────────────────────────

    def format_reference_list(self) -> str:
        """Render a clean markdown reference list."""
        if not self._entries:
            return ""

        lines: list[str] = ["### References", ""]
        for entry in self.get_all():
            line = f"**[{entry.ref_number}]** "

            # Authors
            if entry.authors:
                author_str = ", ".join(entry.authors[:3])
                if len(entry.authors) > 3:
                    author_str += " et al."
                line += f"{author_str}. "

            # Title
            line += f"*{entry.title}*. "

            # Journal + year
            bib = entry.bibliographic
            if bib.journal:
                line += f"{bib.journal}"
                if bib.volume:
                    line += f", {bib.volume}"
                if bib.issue:
                    line += f"({bib.issue})"
                if bib.pages:
                    line += f", pp. {bib.pages}"
                line += ". "
            if bib.year:
                line += f"({bib.year}). "

            # DOI
            if bib.doi:
                line += f"DOI: {bib.doi}"
            elif bib.url:
                line += f"URL: {bib.url}"

            lines.append(line.strip())

        return "\n\n".join(lines)


# ══════════════════════════════════════════════════════════════════════
#  2. CLAIM ATTRIBUTOR
# ══════════════════════════════════════════════════════════════════════

_DECOMPOSE_WITH_REFS_PROMPT = """\
Decompose the following answer into individual atomic claims.
Each claim should be a single, verifiable factual statement.
Include any reference numbers [1], [2] that appear near each claim.

Answer:
\"\"\"{answer}\"\"\"

Respond ONLY with a JSON array. Example:
[
  {{"claim": "Model X achieved 95% accuracy on dataset Y", "refs": [1]}},
  {{"claim": "This outperforms method Z by 3%", "refs": [1, 2]}}
]
"""

_VERIFY_WITH_SOURCE_PROMPT = """\
Given the following source chunks, determine if the claim is supported.

Sources:
\"\"\"{sources}\"\"\"

Claim: "{claim}"

Classify support as EXACTLY one of:
- "supported": The claim is directly and fully supported by the sources.
- "partially_supported": The claim is partially supported but some details are not in the sources.
- "not_supported": The claim contradicts or is not found in the sources.
- "insufficient_evidence": The sources don't contain enough information to verify.

Respond ONLY with JSON:
{{"status": "supported|partially_supported|not_supported|insufficient_evidence",
  "evidence_snippet": "the most relevant quote from the source",
  "reasoning": "brief explanation"}}
"""


class ClaimAttributor:
    """
    Decomposes LLM-generated answers into atomic claims and verifies
    each against the source chunks with document-level provenance.

    Tracks which reference number(s) support each claim, categorizes
    evidence strength, and handles conflicting / derived claims.
    """

    def __init__(self):
        s = get_settings()
        self._client: Optional[Groq] = None
        self._model = s.llm_model
        self._pool = get_groq_pool()
        if self._pool.has_keys:
            self._client = self._pool.get_client()

    def attribute(
        self,
        answer: str,
        search_results: list[SearchResult],
        registry: CitationRegistry,
    ) -> AttributionReport:
        """
        Full claim-to-source attribution pipeline.

        Args:
            answer:          The generated answer (may already contain [N] refs).
            search_results:  Source chunks used for generation.
            registry:        The citation registry for ref number lookups.

        Returns:
            An AttributionReport with per-claim evidence + reference list.
        """
        if not self._client:
            return AttributionReport(
                cited_answer=answer,
                reference_list=registry.get_all(),
            )

        # ── 1. Decompose answer into claims ──────────────────────────
        raw_claims = self._decompose(answer)

        if not raw_claims:
            return AttributionReport(
                cited_answer=answer,
                reference_list=registry.get_all(),
            )

        # ── 2. Build per-document source map ─────────────────────────
        # Map doc_id -> list of (chunk, ref_number)
        doc_sources: dict[str, list[tuple]] = {}
        for r in search_results:
            did = r.chunk.doc_id
            ref = registry.get_ref_for_doc(did)
            doc_sources.setdefault(did, []).append((r.chunk, ref))

        # ── 3. Verify each claim ─────────────────────────────────────
        attributions: list[ClaimAttribution] = []
        supported = 0
        partial = 0
        unsupported = 0

        for item in raw_claims:
            claim_text = item.get("claim", "")
            inline_refs = item.get("refs", [])

            if not claim_text:
                continue

            # Collect source text organized by document
            source_snippets: list[str] = []
            source_chunk_ids: list[str] = []
            source_ref_numbers: set[int] = set()

            for did, chunks_refs in doc_sources.items():
                for chunk, ref in chunks_refs:
                    source_snippets.append(
                        f"[Ref {ref}] {chunk.text[:500]}"
                    )
                    source_chunk_ids.append(chunk.id)
                    source_ref_numbers.add(ref)

            # Verify against all sources
            verification = self._verify(
                claim_text, "\n\n".join(source_snippets[:5])
            )

            status = verification.get("status", "insufficient_evidence")
            evidence_snippet = verification.get("evidence_snippet", "")
            reasoning = verification.get("reasoning", "")

            # Map status string to enum
            status_map = {
                "supported": EvidenceStatus.SUPPORTED,
                "partially_supported": EvidenceStatus.PARTIALLY_SUPPORTED,
                "not_supported": EvidenceStatus.NOT_SUPPORTED,
                "insufficient_evidence": EvidenceStatus.INSUFFICIENT_EVIDENCE,
            }
            ev_status = status_map.get(status, EvidenceStatus.INSUFFICIENT_EVIDENCE)

            # Use inline refs if present, otherwise use all source refs
            final_refs = inline_refs if inline_refs else sorted(source_ref_numbers)

            attr = ClaimAttribution(
                claim_text=claim_text,
                status=ev_status,
                source_refs=final_refs,
                source_chunks=source_chunk_ids[:3],
                evidence_snippets=[evidence_snippet] if evidence_snippet else [],
                reasoning=reasoning,
            )
            attributions.append(attr)

            if ev_status == EvidenceStatus.SUPPORTED:
                supported += 1
            elif ev_status == EvidenceStatus.PARTIALLY_SUPPORTED:
                partial += 1
            elif ev_status == EvidenceStatus.NOT_SUPPORTED:
                unsupported += 1

        # ── 4. Post-process: inject inline [N] citations ─────────
        cited_answer = self._inject_citations(answer, attributions, registry)

        return AttributionReport(
            claims=attributions,
            reference_list=registry.get_all(),
            cited_answer=cited_answer,
            total_claims=len(attributions),
            supported_claims=supported,
            partially_supported_claims=partial,
            unsupported_claims=unsupported,
        )

    # ── Private helpers ──────────────────────────────────────────────

    def _inject_citations(
        self,
        answer: str,
        attributions: list[ClaimAttribution],
        registry: "CitationRegistry",
    ) -> str:
        """
        Post-process the upstream agent's raw answer by injecting
        inline [N] reference markers based on the attribution results.

        This is a PURE POST-PROCESSOR — it never modifies upstream
        prompts or agent logic.
        """
        if not attributions or not self._client:
            return answer

        # Build a claim-to-ref mapping summary for the LLM
        claim_ref_pairs = []
        for i, attr in enumerate(attributions, 1):
            refs_str = ", ".join(f"[{r}]" for r in attr.source_refs)
            if refs_str:
                claim_ref_pairs.append(
                    f"Claim {i}: \"{attr.claim_text[:120]}\" → {refs_str}"
                )

        if not claim_ref_pairs:
            return answer

        # Build the document key
        doc_key_lines = []
        for entry in registry.get_all():
            doc_key_lines.append(
                f"[{entry.ref_number}] = {entry.title} ({entry.filename})"
            )

        inject_prompt = (
            "You are a citation injection post-processor. Your ONLY job is to "
            "add inline reference numbers [1], [2], etc. to the answer below.\n\n"
            "RULES:\n"
            "- Place the reference number(s) IMMEDIATELY after the factual claim they support.\n"
            "- Do NOT change, rephrase, reorder, or remove ANY text from the original answer.\n"
            "- Do NOT add new sentences, commentary, or explanations.\n"
            "- When findings come from multiple papers, cite all relevant references, e.g., [1] [2].\n"
            "- Only add [N] markers. Output the complete answer with citations added.\n\n"
            f"DOCUMENT KEY:\n" + "\n".join(doc_key_lines) + "\n\n"
            f"CLAIM-TO-REFERENCE MAPPING:\n" + "\n".join(claim_ref_pairs) + "\n\n"
            f"ORIGINAL ANSWER:\n\"\"\"\n{answer}\n\"\"\"\n\n"
            "OUTPUT the answer with [N] citations injected. Do NOT change any other text."
        )

        try:
            resp = self._pool.completion(
                model=self._model,
                messages=[{"role": "user", "content": inject_prompt}],
                temperature=0.1,
                max_tokens=4000,
            )
            cited = (resp.choices[0].message.content or "").strip()
            # Sanity check: reject truncated or mangled/reasoning-JSON output
            if (
                len(cited) < len(answer) * 0.5
                or cited.upper().startswith("REASONING:")
                or cited.lstrip().startswith("[{")
            ):
                logger.warning("Citation injection produced invalid/truncated output; using original.")
                return answer
            return cited
        except Exception as e:
            logger.warning(f"Citation injection failed: {e}")
            return answer

    def _decompose(self, answer: str) -> list[dict]:
        """Decompose answer into atomic claims with ref numbers."""
        try:
            resp = self._pool.completion(
                model=self._model,
                messages=[{
                    "role": "user",
                    "content": _DECOMPOSE_WITH_REFS_PROMPT.format(
                        answer=answer[:3000],
                    ),
                }],
                temperature=0.1,
                max_tokens=1500,
            )
            raw = (resp.choices[0].message.content or "").strip()
            m = re.search(r"\[.*\]", raw, re.DOTALL)
            if m:
                items = json.loads(m.group())
                return [
                    item for item in items
                    if isinstance(item, dict) and item.get("claim")
                ]
        except Exception as e:
            logger.warning(f"Claim decomposition failed: {e}")
        return []

    def _verify(self, claim: str, sources: str) -> dict:
        """Verify a single claim against source text."""
        try:
            resp = self._pool.completion(
                model=self._model,
                messages=[{
                    "role": "user",
                    "content": _VERIFY_WITH_SOURCE_PROMPT.format(
                        sources=sources[:3000],
                        claim=claim,
                    ),
                }],
                temperature=0.1,
                max_tokens=300,
            )
            raw = resp.choices[0].message.content.strip()
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if m:
                return json.loads(m.group())
        except Exception as e:
            logger.debug(f"Claim verification failed: {e}")
        return {"status": "insufficient_evidence", "reasoning": "Verification unavailable"}


# ══════════════════════════════════════════════════════════════════════
#  3. CITATION FORMATTER
# ══════════════════════════════════════════════════════════════════════

class CitationFormatter:
    """
    Post-processes answers and attribution reports into cleanly
    formatted output with inline citations and reference lists.
    """

    @staticmethod
    def render_attribution_html(report: AttributionReport) -> str:
        """Render the claim attribution as styled HTML for Streamlit."""
        if not report.claims:
            return ""

        status_config = {
            EvidenceStatus.SUPPORTED: (
                "✅", "Supported", "#10B981", "rgba(16,185,129,0.12)"
            ),
            EvidenceStatus.PARTIALLY_SUPPORTED: (
                "🟡", "Partial", "#F59E0B", "rgba(245,158,11,0.12)"
            ),
            EvidenceStatus.NOT_SUPPORTED: (
                "❌", "Unsupported", "#EF4444", "rgba(239,68,68,0.12)"
            ),
            EvidenceStatus.INSUFFICIENT_EVIDENCE: (
                "⚪", "Insufficient", "#6B7280", "rgba(107,114,128,0.12)"
            ),
        }

        html_parts = []
        for i, claim in enumerate(report.claims, 1):
            icon, label, color, bg = status_config.get(
                claim.status,
                ("⚪", "Unknown", "#6B7280", "rgba(107,114,128,0.12)"),
            )
            refs_str = ", ".join(f"[{r}]" for r in claim.source_refs) if claim.source_refs else "—"

            html_parts.append(
                f'<div style="background:{bg}; border-left:3px solid {color}; '
                f'border-radius:8px; padding:0.6rem 0.8rem; margin-bottom:0.5rem;">'
                f'<div style="display:flex; justify-content:space-between; '
                f'align-items:center; margin-bottom:0.3rem;">'
                f'<span style="color:#E2E8F0; font-size:0.85rem;">'
                f'{icon} <strong>Claim {i}</strong></span>'
                f'<span style="color:{color}; font-size:0.75rem; '
                f'padding:2px 8px; border:1px solid {color}; border-radius:12px;">'
                f'{label} — Refs: {refs_str}</span></div>'
                f'<p style="color:#CBD5E1; font-size:0.82rem; margin:0;">'
                f'{claim.claim_text}</p>'
            )
            if claim.reasoning:
                html_parts.append(
                    f'<p style="color:#64748B; font-size:0.75rem; margin:0.3rem 0 0 0; '
                    f'font-style:italic;">💬 {claim.reasoning}</p>'
                )
            html_parts.append('</div>')

        # Summary bar
        total = report.total_claims or 1
        sup_pct = (report.supported_claims / total) * 100
        par_pct = (report.partially_supported_claims / total) * 100
        uns_pct = (report.unsupported_claims / total) * 100

        summary = (
            f'<div style="display:flex; gap:1rem; padding:0.5rem 0; '
            f'border-top:1px solid rgba(124,58,237,0.15); margin-top:0.5rem;">'
            f'<span style="color:#10B981; font-size:0.8rem;">'
            f'✅ {report.supported_claims} supported ({sup_pct:.0f}%)</span>'
            f'<span style="color:#F59E0B; font-size:0.8rem;">'
            f'🟡 {report.partially_supported_claims} partial ({par_pct:.0f}%)</span>'
            f'<span style="color:#EF4444; font-size:0.8rem;">'
            f'❌ {report.unsupported_claims} unsupported ({uns_pct:.0f}%)</span>'
            f'</div>'
        )

        return "\n".join(html_parts) + summary

    @staticmethod
    def render_reference_list_html(entries: list[CitationEntry]) -> str:
        """Render the reference list as styled HTML with rich citation labels."""
        if not entries:
            return ""

        html_parts = [
            '<div style="border-top:1px solid rgba(124,58,237,0.15); '
            'padding-top:0.8rem; margin-top:0.5rem;">'
        ]

        for entry in sorted(entries, key=lambda e: e.ref_number):
            bib = entry.bibliographic

            # Rich label: "[1] Author et al. (Year)"
            label = CitationRegistry.format_citation_label(entry)
            parts = [f'<strong>{label}</strong> — ']

            parts.append(f'<em>{entry.title}</em>. ')

            if bib.journal:
                journal_str = bib.journal
                if bib.volume:
                    journal_str += f", {bib.volume}"
                if bib.issue:
                    journal_str += f"({bib.issue})"
                if bib.pages:
                    journal_str += f", pp. {bib.pages}"
                parts.append(f'{journal_str}. ')

            if bib.doi:
                parts.append(
                    f'<span style="color:#06B6D4;">DOI: {bib.doi}</span>'
                )
            elif bib.url:
                parts.append(
                    f'<span style="color:#06B6D4;">URL: {bib.url}</span>'
                )

            html_parts.append(
                f'<p style="color:#94A3B8; font-size:0.82rem; margin:0.3rem 0;">'
                f'{"".join(parts)}</p>'
            )

        html_parts.append('</div>')
        return "\n".join(html_parts)
