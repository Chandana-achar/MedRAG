"""
agents/analysis/llm_generator.py — LLM Response Generator

Uses GPT-OSS-120B via Groq to synthesize context-based responses with
structured reasoning traces. Supports streaming for real-time UI.

Handles all four agent intents:
  1. ANSWER        — Direct Q&A from research papers
  2. SUMMARIZE     — Structured paper summaries
  3. COMPARE       — Multi-paper comparison with tables
  4. GAP_ANALYSIS  — Research gap identification
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Generator, Optional

from groq import Groq

from core.groq_pool import get_groq_pool, get_metrics_collector

from core.config import get_settings
from core.models import (
    ClassifiedQuery, GeneratedResponse, QueryIntent,
    ReasoningStep, SearchResult,
)

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are an expert AI Research Summarization and Analysis Agent "
    "specializing in clinical and scientific literature. You provide "
    "precise, evidence-based answers grounded ONLY in the provided context. "
    "Cite sources by document filename and page number. "
    "Use precise technical terminology and avoid vague summaries. "
    "If the context is insufficient, say so explicitly."
)

_ANSWER_TPL = (
    "You are answering a SPECIFIC research question using ONLY the provided paper excerpts.\n\n"
    "CONTEXT:\n{context}\n\nQUESTION: {query}\n\n"
    "CRITICAL RULES:\n"
    "- Directly answer the exact question asked — do NOT generate a full per-paper "
    "'Executive Summary / Key Contributions / Methodology' report unless explicitly asked to summarize.\n"
    "- Cover ALL relevant papers present in the CONTEXT, organizing your answer around the "
    "question (e.g., grouped by topic, modality, method, or paper — whichever best answers the question).\n"
    "- Cite every factual statement with `[DocName, p.X]`.\n"
    "- Do NOT use raw HTML tags such as `<br>` or `<b>` anywhere (including inside tables).\n"
    "- Inside Markdown table cells, keep text single-line and separate items with `; `.\n"
    "- Do NOT start with stray `**` or labels like `ANSWER:` or `REASONING:`.\n"
    "- Rely strictly on the provided excerpts; briefly note if a paper's excerpt lacks details needed for the question.\n\n"
    "STRUCTURE:\n\n"
    "#### Direct Answer\n"
    "A focused, direct answer addressing the user's exact question in 2–4 sentences or a tight summary list.\n\n"
    "#### Supporting Details\n"
    "Clean bullet points or a concise Markdown table directly tied to the question, citing `[DocName, p.X]`.\n\n"
    "#### Caveats\n"
    "1–3 brief bullets noting any scope limits or missing details in the retrieved excerpts."
)

_COMPARE_TPL = (
    "You are an expert Cross-Disciplinary Healthcare Research Comparison Agent. "
    "Your PRIMARY output format is MARKDOWN TABLES. You MUST produce multiple detailed "
    "comparison tables as the main content of your response.\n\n"
    "CONTEXT:\n{context}\n\nCOMPARISON REQUEST: {query}\n\n"
    "CRITICAL FORMATTING RULES:\n"
    "- You MUST generate at least 2-3 Markdown tables comparing the papers.\n"
    "- Tables must have detailed per-paper columns with specific data from the text.\n"
    "- Include a column for EVERY paper listed in the CONTEXT (Paper 1, Paper 2, ...), matching each column header to its exact filename/title from the PAPER section header.\n"
    "- Never leave an entire paper column as 'Not reported' when excerpts for that paper are present in the CONTEXT.\n"
    "- Keep each paper's facts strictly in its own column; cite sources in table cells as [DocName, p.X].\n"
    "- If two files in the CONTEXT have identical content, explicitly note that they appear to be duplicate uploads.\n"
    "- If a dimension does not apply, write 'N/A'. If missing from that paper's excerpts, write 'Not reported'.\n"
    "- Never guess or fabricate data.\n\n"
    "YOUR RESPONSE MUST FOLLOW THIS EXACT STRUCTURE:\n\n"
    "#### 1. Overview & Study Designs\n"
    "Produce this table:\n\n"
    "| Aspect | Paper 1 | Paper 2 | ... |\n"
    "|--------|---------|---------|-----|\n"
    "| **Title** | ... | ... | |\n"
    "| **Authors** | ... | ... | |\n"
    "| **Study Type** | e.g., RCT / Cohort / AI-ML / Review | ... | |\n"
    "| **Year** | ... | ... | |\n"
    "| **Core Objective** | ... | ... | |\n\n"
    "#### 2. Detailed Comparison Matrix\n"
    "Produce this table with ALL applicable rows:\n\n"
    "| Dimension | Paper 1 | Paper 2 | ... |\n"
    "|-----------|---------|---------|-----|\n"
    "| **Population / Data Source** | ... | ... | |\n"
    "| **Sample Size** | ... | ... | |\n"
    "| **Methodology / Architecture** | ... | ... | |\n"
    "| **Intervention / Model Used** | ... | ... | |\n"
    "| **Key Metrics / Outcomes** | ... | ... | |\n"
    "| **Primary Results** | ... | ... | |\n"
    "| **Validation Method** | ... | ... | |\n"
    "| **Statistical Significance** | ... | ... | |\n"
    "| **Strengths** | ... | ... | |\n"
    "| **Limitations** | ... | ... | |\n\n"
    "Add more rows as needed based on study type (e.g., Adverse Events for clinical trials, "
    "AUC/Sensitivity for diagnostic studies, Training Details for AI/ML).\n\n"
    "#### 3. Comparative Analysis\n"
    "After the tables, provide narrative analysis:\n"
    "* **Methodology Differences**: How the papers differ in design and execution.\n"
    "* **Findings Comparison**: Direct comparison of reported results with specific numbers.\n"
    "* **Conflicting Results**: Where papers disagree or report opposing trends.\n\n"
    "#### 4. Research Gaps & Future Directions\n"
    "Produce a concrete, evidence-grounded table covering EVERY paper (do NOT leave rows filled "
    "with bare 'Not reported' — describe what each paper actually states, omits, or limits, and cite [DocName, p.X]):\n\n"
    "| Gap / Limitation / Direction | Paper 1 | Paper 2 | ... |\n"
    "|------------------------------|---------|---------|-----|\n"
    "| **Dataset & Sample Limitations** | ... | ... | |\n"
    "| **Methodology / Model Limitations** | ... | ... | |\n"
    "| **Validation & Generalizability Gaps** | ... | ... | |\n"
    "| **Missing Metrics / Interpretability** | ... | ... | |\n"
    "| **Authors' Stated Future Work** | ... | ... | |\n\n"
    "After the table, add two short bulleted sections:\n"
    "* **Shared Limitations**: Concrete shortcomings appearing across multiple papers.\n"
    "* **Open Future Research Directions**: Specific next steps stated by the authors or directly implied by the comparison.\n"
    "Only write 'Not stated in excerpt' for the single cell where the authors truly did not discuss future work; "
    "for gap/limitation rows, concretely state what the paper lacks based on what IS shown in its excerpt."
)

_GAP_TPL = (
    "Based on the following excerpts, identify research gaps.\n\n"
    "CONTEXT:\n{context}\n\nANALYSIS REQUEST: {query}\n\n"
    "Structure: 1) Covered areas  2) Gaps  3) Contradictions  "
    "4) Future directions  5) Methodological limitations."
)

_SUMMARIZE_TPL = (
    "You are an expert AI Research Summarization Agent. Generate a comprehensive, "
    "highly precise, and well-structured summary of the provided research paper excerpts.\n\n"
    "CONTEXT:\n{context}\n\nSUMMARIZATION REQUEST: {query}\n\n"
    "Your response MUST follow this exact schema using markdown formatting:\n\n"
    "#### 1. Executive Summary\n"
    "* A concise 2-3 sentence overview explaining what the paper proposes, "
    "how it is evaluated, and its primary breakthrough.\n\n"
    "#### 2. Key Contributions & Novelty\n"
    "* Bullet points detailing the specific theoretical, algorithmic, or "
    "architectural innovations introduced.\n\n"
    "#### 3. Methodology & Architecture\n"
    "* A clear breakdown of the approach, datasets used (e.g., MIMIC-III, ImageNet), "
    "models compared, and implementation details.\n\n"
    "#### 4. Key Results & Findings\n"
    "* Quantitative and qualitative highlights (e.g., performance improvements, "
    "benchmark scores, error rates) reported in the text.\n\n"
    "#### 5. Limitations & Future Work\n"
    "* Explicitly stated shortcomings, constraints, or open problems mentioned by the authors.\n\n"
    "IMPORTANT RULES:\n"
    "- Rely strictly on the provided text. Do not extrapolate or hallucinate findings.\n"
    "- Use precise technical terminology.\n"
    "- If specific metrics or datasets are missing from the text, explicitly state: "
    "'Not specified in the provided text.'\n"
    "- Keep descriptions dense with information yet easy to scan."
)

_TEMPLATES = {
    QueryIntent.ANSWER: _ANSWER_TPL,
    QueryIntent.COMPARE: _COMPARE_TPL,
    QueryIntent.GAP_ANALYSIS: _GAP_TPL,
    QueryIntent.SUMMARIZE: _SUMMARIZE_TPL,
}

_REASONING_SUFFIX = (
    "\n\nBefore answering, outline reasoning as JSON: "
    '[{"step":1,"action":"...","detail":"..."}]\n'
    "Format:\nREASONING:\n[json]\n\nANSWER:\n[answer]"
)

# ── Context limits per intent (GPT-OSS-120B has 131072 token context) ──
_CONTEXT_LIMITS = {
    QueryIntent.ANSWER:       {"max_chars": 10000, "max_chunks": 7},
    QueryIntent.COMPARE:      {"max_chars": 18000, "max_chunks": 16},
    QueryIntent.GAP_ANALYSIS: {"max_chars": 12000, "max_chunks": 8},
    QueryIntent.SUMMARIZE:    {"max_chars": 14000, "max_chunks": 10},
}

# ── Max tokens per intent (larger outputs for compare/summarize) ──────
_MAX_TOKENS_PER_INTENT = {
    QueryIntent.ANSWER:       4096,
    QueryIntent.COMPARE:      6144,
    QueryIntent.GAP_ANALYSIS: 4096,
    QueryIntent.SUMMARIZE:    5120,
}


def _strip_reasoning_artifacts(text: str) -> str:
    """Remove leftover REASONING blocks (fenced or bare), JSON arrays, dangling labels, and HTML <br> tags."""
    # Remove fenced or bare REASONING: [...] blocks (with optional ANSWER: marker)
    if "REASONING:" in text or "reasoning:" in text.lower():
        text = re.sub(
            r'\**\s*REASONING:\s*\**\s*(?:```(?:json)?\s*)?\[.*?\]\s*(?:```)?\s*(?:\**\s*ANSWER:\s*\**\s*)?',
            '', text, flags=re.DOTALL | re.IGNORECASE,
        ).strip()

    # Remove standalone fenced JSON blocks containing reasoning steps
    def _is_reasoning_json_block(match: re.Match) -> str:
        inner = match.group(1).strip()
        try:
            parsed = json.loads(inner)
            if (isinstance(parsed, list) and parsed and
                    isinstance(parsed[0], dict) and
                    any(k in parsed[0] for k in ("step", "action", "detail"))):
                return ""
        except (json.JSONDecodeError, IndexError, TypeError):
            pass
        return match.group(0)

    text = re.sub(r'```(?:json)?\s*(\[[\s\S]*?\])\s*```', _is_reasoning_json_block, text, flags=re.IGNORECASE)

    # Remove standalone unfenced JSON arrays that look like reasoning steps
    def _is_reasoning_json(match: re.Match) -> str:
        try:
            parsed = json.loads(match.group())
            if (isinstance(parsed, list) and parsed and
                    isinstance(parsed[0], dict) and
                    any(k in parsed[0] for k in ("step", "action", "detail"))):
                return ""
        except (json.JSONDecodeError, IndexError, TypeError):
            pass
        return match.group()

    text = re.sub(r'\[[\s\S]*?\]', _is_reasoning_json, text)

    # Clean up residual ANSWER labels and dangling leading asterisks/whitespace
    text = re.sub(r'^\s*\**\s*ANSWER:\s*\**\s*', '', text.strip(), flags=re.IGNORECASE)
    text = re.sub(r'^\s*\*{2,}\s*(?=\n|$|#)', '', text).strip()

    # Replace literal HTML <br> tags so Streamlit Markdown never prints raw "<br>"
    cleaned_lines = []
    for line in text.splitlines():
        if line.lstrip().startswith("|"):
            line = re.sub(r"\s*<br\s*/?>\s*[•\-\*]?\s*", "; ", line, flags=re.IGNORECASE)
        else:
            line = re.sub(r"\s*<br\s*/?>\s*", "\n", line, flags=re.IGNORECASE)
        cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


class LLMGenerator:
    """Generates context-grounded responses using GPT-OSS-120B via Groq."""

    def __init__(self):
        s = get_settings()
        self._model = s.llm_model
        self._fallback_model = s.llm_fallback_model
        self._temp = s.llm_temperature
        self._max_tok = s.llm_max_tokens
        self._pool = get_groq_pool()
        self._client: Optional[Groq] = self._pool.get_client() if self._pool.has_keys else None

    def generate(
        self, query: ClassifiedQuery, search_results: list[SearchResult],
    ) -> GeneratedResponse:
        """Generate a full response with reasoning trace and performance metrics."""
        if not self._client:
            return GeneratedResponse(
                answer="⚠️ Set GROQ_API_KEY in .env", confidence=0.0, intent=query.intent,
            )

        t0 = time.time()

        # Use intent-specific context limits
        ctx_limits = _CONTEXT_LIMITS.get(
            query.intent, {"max_chars": 10000, "max_chunks": 7}
        )
        doc_count = len({r.chunk.doc_filename for r in search_results})
        is_multi_paper = (
            query.intent == QueryIntent.COMPARE
            or (doc_count > 1 and query.intent in (QueryIntent.SUMMARIZE, QueryIntent.GAP_ANALYSIS))
            or (doc_count >= 3 and len(search_results) > 7)
        )
        context = self._build_context(
            search_results,
            max_chars=max(ctx_limits["max_chars"], 16000) if is_multi_paper else ctx_limits["max_chars"],
            max_chunks=max(ctx_limits["max_chunks"], 12) if is_multi_paper else ctx_limits["max_chunks"],
            balance_by_doc=is_multi_paper,
        )

        src_ids = [r.chunk.id for r in search_results]

        tpl = _TEMPLATES.get(query.intent, _ANSWER_TPL)
        # Do NOT append _REASONING_SUFFIX — dedicated 100% of output tokens to the answer
        # (pipeline reasoning steps are already tracked deterministically below).
        prompt = tpl.format(context=context, query=query.original_query)

        # Intent-specific max tokens
        max_tokens = _MAX_TOKENS_PER_INTENT.get(query.intent, self._max_tok)

        steps = [ReasoningStep(
            step_num=1, action="Retrieved context",
            detail=f"{len(search_results)} chunks from "
                   f"{len(set(r.chunk.doc_filename for r in search_results))} docs",
        )]

        try:
            resp = self._pool.completion(
                model=self._model,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=self._temp, max_tokens=max_tokens,
            )
            raw = (resp.choices[0].message.content or "").strip()
            elapsed = (time.time() - t0) * 1000

            # Extract token usage for logging
            usage = getattr(resp, "usage", None)
            input_tok = getattr(usage, "prompt_tokens", 0) if usage else 0
            output_tok = getattr(usage, "completion_tokens", 0) if usage else 0

            r_steps, answer = self._parse_response(raw)
            if not answer.strip():
                answer = (
                    "The model did not produce a final answer from the retrieved excerpts. "
                    "Please try rephrasing your question or asking about a specific paper."
                )
            steps.append(ReasoningStep(
                step_num=2, action="Generated response",
                detail=f"Model: {self._model} | "
                       f"{input_tok} in / {output_tok} out tokens | "
                       f"{elapsed:.0f}ms",
                duration_ms=elapsed,
            ))
            steps.extend(r_steps)

            logger.info(
                f"LLM generate: model={self._model} intent={query.intent.value} "
                f"latency={elapsed:.0f}ms in_tok={input_tok} out_tok={output_tok}"
            )

            return GeneratedResponse(
                answer=answer, reasoning_steps=steps, sources_used=src_ids,
                confidence=self._estimate_confidence(search_results, answer),
                intent=query.intent,
            )
        except Exception as e:
            elapsed = (time.time() - t0) * 1000
            logger.error(f"Groq API error ({self._model}): {e} [{elapsed:.0f}ms]")
            return GeneratedResponse(
                answer=f"⚠️ Generation failed: {e}", reasoning_steps=steps,
                sources_used=src_ids, confidence=0.0, intent=query.intent,
            )

    def generate_stream(
        self, query: ClassifiedQuery, search_results: list[SearchResult],
    ) -> Generator[str, None, None]:
        """Stream LLM response token-by-token."""
        if not self._pool.has_keys:
            yield "⚠️ Set GROQ_API_KEY in .env"
            return

        ctx_limits = _CONTEXT_LIMITS.get(
            query.intent, {"max_chars": 10000, "max_chunks": 7}
        )
        context = self._build_context(
            search_results,
            max_chars=ctx_limits["max_chars"],
            max_chunks=ctx_limits["max_chunks"],
            balance_by_doc=(query.intent == QueryIntent.COMPARE),
        )
        tpl = _TEMPLATES.get(query.intent, _ANSWER_TPL)
        prompt = tpl.format(context=context, query=query.original_query)

        max_tokens = _MAX_TOKENS_PER_INTENT.get(query.intent, self._max_tok)

        try:
            client = self._pool.get_client()
            t0 = time.time()
            stream = client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=self._temp, max_tokens=max_tokens, stream=True,
            )
            first_token = True
            for chunk in stream:
                d = chunk.choices[0].delta
                if d and d.content:
                    if first_token:
                        ttft = (time.time() - t0) * 1000
                        logger.info(f"TTFT: {ttft:.0f}ms (model={self._model})")
                        first_token = False
                    yield d.content
        except Exception as e:
            yield f"\n\n⚠️ Streaming error: {e}"

    # ── helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _build_context(
        results: list[SearchResult],
        max_chars: int = 10000,
        max_chunks: int = 7,
        balance_by_doc: bool = False,
    ) -> str:
        """Build a context string from search results, capped by size.

        When balance_by_doc is True (used for COMPARE), the character budget
        is divided fairly across every unique document so no paper is starved
        out and left as 'Not reported'.
        """
        from collections import defaultdict

        # ── Inject document metadata header (authors, title, year) ────
        doc_meta_header = ""
        try:
            import streamlit as st
            registry = st.session_state.get("citation_registry")
            if registry and registry.size > 0:
                meta_lines = []
                for idx, entry in enumerate(registry.get_all(), 1):
                    authors_str = ", ".join(entry.authors) if entry.authors else "Not available"
                    year_str = entry.bibliographic.year or "N/A"
                    meta_lines.append(
                        f"- **Paper {idx} — {entry.filename}**: Title: \"{entry.title}\", "
                        f"Authors: {authors_str}, Year: {year_str}"
                    )
                if meta_lines:
                    doc_meta_header = (
                        "DOCUMENT METADATA (use this for Authors, Title, Year fields):\n"
                        + "\n".join(meta_lines)
                        + "\n\n---\n\n"
                    )
        except Exception:
            pass

        available = max(max_chars - len(doc_meta_header), 1000)

        if balance_by_doc and results:
            doc_buckets: dict[str, list[SearchResult]] = defaultdict(list)
            for r in results:
                doc_buckets[r.chunk.doc_filename].append(r)

            # Fair per-document budget; process shorter docs first so leftovers carry over
            ordered_docs = sorted(
                doc_buckets.items(),
                key=lambda kv: sum(len(r.chunk.text) for r in kv[1]),
            )
            remaining_budget = available
            sections_by_doc: dict[str, str] = {}

            for idx, (doc_name, doc_results) in enumerate(ordered_docs):
                remaining_docs = len(ordered_docs) - idx
                doc_budget = max(remaining_budget // remaining_docs, 600)

                # Prioritize chunks so each paper includes BOTH core content AND
                # limitations / conclusion / future-work excerpts from distinct pages
                _gap_keywords = (
                    "limitation", "future", "conclusion", "challenge", "gap",
                    "weakness", "shortcoming", "further", "generaliz",
                    "external validation", "interpretability", "explainab",
                    "drawback", "future work", "future direction",
                )

                def _has_gap_signal(sr: SearchResult) -> int:
                    low = sr.chunk.text.lower()
                    return sum(1 for kw in _gap_keywords if kw in low)

                ordered_chunks: list[SearchResult] = [doc_results[0]]
                remaining_doc = doc_results[1:]
                used_chunk_ids = {doc_results[0].chunk.id}
                used_pages = {doc_results[0].chunk.page_num}

                # Pick highest gap/conclusion-signal chunk from a different page first
                if remaining_doc:
                    gap_candidates = sorted(
                        remaining_doc,
                        key=lambda r: (
                            r.chunk.page_num not in used_pages,
                            _has_gap_signal(r),
                            r.chunk.page_num,  # later pages often hold conclusions/future work
                        ),
                        reverse=True,
                    )
                    best_gap = gap_candidates[0]
                    ordered_chunks.append(best_gap)
                    used_chunk_ids.add(best_gap.chunk.id)
                    used_pages.add(best_gap.chunk.page_num)

                # Append any remaining chunks (distinct pages first)
                rest = [r for r in remaining_doc if r.chunk.id not in used_chunk_ids]
                rest.sort(key=lambda r: r.chunk.page_num not in used_pages, reverse=True)
                ordered_chunks.extend(rest)

                max_per_doc = max(2, max_chunks // len(ordered_docs))
                doc_parts: list[str] = []
                used = 0

                for r in ordered_chunks[:max_per_doc]:
                    c = r.chunk
                    prefix = (
                        f"[File: {c.doc_filename}, Page: {c.page_num+1}, "
                        f"Relevance: {r.source}]\n"
                    )
                    entry = prefix + c.text
                    if used + len(entry) > doc_budget:
                        left = doc_budget - used
                        if left > len(prefix) + 120:
                            doc_parts.append(entry[:left] + " …[truncated]")
                            used += left
                        break
                    doc_parts.append(entry)
                    used += len(entry)

                sections_by_doc[doc_name] = "\n\n".join(doc_parts)
                remaining_budget = max(remaining_budget - used, 0)

            # Preserve consistent display order (first appearance in results)
            ordered_names = list(doc_buckets.keys())
            formatted_sections = []
            for p_idx, doc_name in enumerate(ordered_names, 1):
                body = sections_by_doc.get(doc_name, "")
                if body:
                    formatted_sections.append(
                        f"### PAPER {p_idx}: {doc_name}\n{body}"
                    )

            return doc_meta_header + "\n\n---\n\n".join(formatted_sections)

        # Default (non-COMPARE) path: highest-ranked chunks up to max_chars
        parts: list[str] = []
        total_len = len(doc_meta_header)

        for i, r in enumerate(results[:max_chunks], 1):
            c = r.chunk
            entry = (
                f"[Source {i}] (File: {c.doc_filename}, Page: {c.page_num+1}, "
                f"Relevance: {r.source})\n{c.text}"
            )
            if total_len + len(entry) > max_chars:
                remaining = max_chars - total_len
                if remaining > 100:
                    parts.append(entry[:remaining] + " …[truncated]")
                break
            parts.append(entry)
            total_len += len(entry)

        return doc_meta_header + "\n\n---\n\n".join(parts)

    @staticmethod
    def _parse_response(raw: str) -> tuple[list[ReasoningStep], str]:
        """Parse LLM response into reasoning steps and clean answer text.

        Handles multiple formats:
          - Explicit REASONING: [...] ANSWER: ...
          - Only REASONING: [...] with answer following the JSON
          - Raw answer with embedded JSON blocks
        """
        steps: list[ReasoningStep] = []
        answer = raw

        # ── Strategy 1: Explicit REASONING: ... ANSWER: ... split ─────
        if "REASONING:" in raw and "ANSWER:" in raw:
            parts = re.split(r"\**\s*ANSWER:\s*\**", raw, maxsplit=1)
            rp = parts[0].replace("REASONING:", "").strip()
            answer = parts[1].strip() if len(parts) > 1 else raw
            m = re.search(r"\[.*?\]", rp, re.DOTALL)
            if m:
                try:
                    for i, s in enumerate(json.loads(m.group())):
                        steps.append(ReasoningStep(
                            step_num=i+3,
                            action=s.get("action", f"Step {i+1}"),
                            detail=s.get("detail", ""),
                        ))
                except json.JSONDecodeError:
                    pass

        # ── Strategy 2: REASONING: block without explicit ANSWER: ─────
        elif "REASONING:" in raw:
            rp = raw.split("REASONING:", 1)[1].strip()
            # Try to find JSON array for reasoning
            m = re.search(r"\[.*?\]", rp, re.DOTALL)
            if m:
                try:
                    parsed = json.loads(m.group())
                    if isinstance(parsed, list) and parsed:
                        for i, s in enumerate(parsed):
                            if isinstance(s, dict):
                                steps.append(ReasoningStep(
                                    step_num=i+3,
                                    action=s.get("action", f"Step {i+1}"),
                                    detail=s.get("detail", ""),
                                ))
                        # Answer is everything after the JSON block
                        json_end = rp.index(m.group()) + len(m.group())
                        remainder = rp[json_end:].strip()
                        if remainder:
                            answer = remainder
                        else:
                            # Fall back to text before REASONING:
                            before = raw.split("REASONING:", 1)[0].strip()
                            answer = before if before else raw
                except (json.JSONDecodeError, ValueError):
                    pass

        # ── Clean up: remove any residual REASONING/JSON from answer ──
        answer = _strip_reasoning_artifacts(answer)

        return steps, answer

    @staticmethod
    def _estimate_confidence(results: list[SearchResult], answer: str) -> float:
        if not results:
            return 0.0
        src = min(len(results) / 5.0, 1.0)
        avg = sum(r.score for r in results) / len(results)
        sc = min(avg * 50, 1.0)
        ln = min(len(answer.split()) / 100.0, 1.0)
        return round(min(0.4*src + 0.4*sc + 0.2*ln, 1.0), 3)
