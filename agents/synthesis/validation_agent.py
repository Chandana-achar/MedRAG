"""
agents/synthesis/validation_agent.py — Faithfulness & Self-Reflection Agent

Validates generated answers by:
  1. Decomposing the answer into atomic claims
  2. Checking each claim against source chunks (faithfulness)
  3. Running LLM self-reflection for logical errors
  4. Producing a ValidationReport with scores
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Optional

from groq import Groq

from core.groq_pool import get_groq_pool

from core.config import get_settings
from core.models import SearchResult, ValidationReport

logger = logging.getLogger(__name__)

_DECOMPOSE_PROMPT = (
    "Extract up to 8 key verifiable factual claims from the answer below.\n"
    "Include claims from paragraphs, bullet lists, and Markdown comparison tables "
    "(keeping each paper attribution clear when present).\n"
    "Skip bare placeholder labels like 'Not reported', 'N/A', or column headers.\n"
    "Keep each claim concise (one clear sentence).\n\n"
    "Answer:\n\"\"\"{answer}\"\"\"\n\n"
    "Respond ONLY with a valid JSON array of strings (no markdown fences):\n"
    '["claim 1", "claim 2", ...]'
)

_BATCH_VERIFY_PROMPT = (
    "You are a careful, fair factual verification judge for a multi-paper research RAG system.\n"
    "Check whether EACH claim below is grounded in the provided SOURCE CONTEXT "
    "(which includes DOCUMENT METADATA and excerpts labeled by paper/filename/page).\n\n"
    "Verification rules:\n"
    "- Mark supported=true if the claim is directly stated OR accurately paraphrased from any excerpt or DOCUMENT METADATA.\n"
    "- For cross-paper comparison claims (e.g. 'Paper A uses X while Paper B uses Y'), mark supported=true when each paper's fact matches its own labeled excerpt.\n"
    "- For statements noting something is absent/not reported in an excerpt (e.g. 'validation method not stated in excerpt'), mark supported=true if that detail is genuinely absent from that paper's excerpt.\n"
    "- Mark supported=false ONLY for fabricated numbers, wrong paper attributions, contradictions, or claims not supported by the provided context.\n\n"
    "SOURCE CONTEXT:\n\"\"\"{context}\"\"\"\n\n"
    "Claims:\n{claims_json}\n\n"
    "Respond ONLY with a valid JSON array (no markdown fences), one entry per claim, "
    "in the exact same order:\n"
    '[{{"index": 0, "supported": true, "reason": "brief reason"}}]'
)

_VERIFY_PROMPT = (
    "Given the following context, determine if this claim is supported.\n\n"
    "Context:\n\"\"\"{context}\"\"\"\n\n"
    "Claim: \"{claim}\"\n\n"
    'Respond with JSON: {{"supported": true/false, "reason": "brief explanation"}}'
)

_REFLECT_PROMPT = (
    "Review the following answer for logical errors, unsupported claims, "
    "or contradictions.\n\nAnswer:\n\"\"\"{answer}\"\"\"\n\n"
    "Context used:\n\"\"\"{context}\"\"\"\n\n"
    "Respond with JSON:\n"
    '{{"issues": ["issue1", ...], "confidence_adjustment": -0.1 to 0.0, '
    '"overall_quality": "good/fair/poor"}}'
)


class ValidationAgent:
    """
    Validates RAG-generated answers for faithfulness and quality.

    Usage:
        agent = ValidationAgent()
        report = agent.validate(answer_text, search_results)
        print(report.faithfulness_score)
    """

    def __init__(self):
        s = get_settings()
        self._client: Optional[Groq] = None
        self._model = s.llm_model
        self._pool = get_groq_pool()
        if self._pool.has_keys:
            self._client = self._pool.get_client()

    def validate(
        self,
        answer: str,
        search_results: list[SearchResult],
        base_confidence: float = 0.5,
    ) -> ValidationReport:
        """
        Run full validation pipeline.

        Args:
            answer:          The generated answer text.
            search_results:  The source chunks used to generate it.
            base_confidence: Starting confidence from the generator.

        Returns:
            A ValidationReport with faithfulness score and reflection.
        """
        if not self._client:
            return ValidationReport(
                faithfulness_score=0.0,
                final_confidence=base_confidence,
                reflection_notes=["Validation unavailable — no API key"],
            )

        # Build source-annotated, document-balanced context (including Title/Authors/Year metadata)
        # so multi-paper & comparison claims against later papers are NEVER truncated away.
        from agents.analysis.llm_generator import LLMGenerator
        unique_docs = len({r.chunk.doc_filename for r in search_results})
        context = LLMGenerator._build_context(
            search_results,
            max_chars=18000,
            max_chunks=max(12, len(search_results)),
            balance_by_doc=(unique_docs > 1),
        )

        # ── 1. Decompose into claims ──────────────────────────────────
        t0 = time.time()
        claims = self._decompose(answer)
        decompose_ms = (time.time() - t0) * 1000

        if not claims:
            return ValidationReport(
                faithfulness_score=0.0,
                total_claims=0,
                faithful_claims=0,
                final_confidence=base_confidence,
                reflection_notes=["No verifiable claims extracted — validation skipped"],
            )

        # ── 2. Check faithfulness (single batched LLM call) ───────────
        t1 = time.time()
        faithful_count, unsupported_notes = self._verify_claims_batch(claims, context)
        faithfulness = faithful_count / len(claims) if claims else 0.0
        verify_ms = (time.time() - t1) * 1000

        # ── 3. Self-reflection ────────────────────────────────────────
        t2 = time.time()
        reflection_notes, confidence_adj = self._reflect(answer, context)
        reflect_ms = (time.time() - t2) * 1000

        combined_notes = list(reflection_notes)
        for note in unsupported_notes[:3]:
            if note not in combined_notes:
                combined_notes.append(note)

        total_ms = decompose_ms + verify_ms + reflect_ms
        logger.info(
            f"Validation: {len(claims)} claims, {faithful_count} faithful "
            f"({faithfulness:.0%}) | decompose={decompose_ms:.0f}ms "
            f"verify={verify_ms:.0f}ms reflect={reflect_ms:.0f}ms total={total_ms:.0f}ms"
        )

        final_confidence = min(
            max(base_confidence + confidence_adj, 0.0), 1.0
        )
        # Blend with faithfulness
        final_confidence = round(
            0.6 * faithfulness + 0.4 * final_confidence, 3
        )

        return ValidationReport(
            faithfulness_score=round(faithfulness, 3),
            total_claims=len(claims),
            faithful_claims=faithful_count,
            reflection_notes=combined_notes,
            final_confidence=final_confidence,
        )

    # ── Private ───────────────────────────────────────────────────────

    def _decompose(self, answer: str) -> list[str]:
        """Decompose answer into up to 8 atomic verifiable claims.

        Uses generous max_tokens for reasoning models, and falls back to
        extractive sentence splitting if the LLM response is empty or invalid.
        """
        truncated = answer[:4000]
        try:
            resp = self._pool.completion(
                model=self._model,
                messages=[{"role": "user", "content": _DECOMPOSE_PROMPT.format(answer=truncated)}],
                temperature=0.1, max_tokens=2000,
            )
            content = resp.choices[0].message.content or ""
            raw = content.strip()
            m = re.search(r"\[.*\]", raw, re.DOTALL)
            if m:
                claims = json.loads(m.group())
                cleaned = [
                    c.strip() for c in claims
                    if isinstance(c, str) and len(c.strip()) > 12
                ]
                if cleaned:
                    return cleaned[:8]
            logger.warning(f"Validation decomposition returned no JSON claims (len={len(raw)}). Using fallback.")
        except Exception as e:
            logger.warning(f"Validation decomposition failed: {e}. Using fallback.")

        return self._fallback_extract_claims(answer)

    @staticmethod
    def _fallback_extract_claims(answer: str, max_claims: int = 8) -> list[str]:
        """Deterministically extract verifiable candidate sentences from Markdown."""
        claims: list[str] = []
        for raw_line in answer.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or line.startswith("|---") or line.startswith("|-"):
                continue
            # Strip markdown table pipes, bullets, bold/italic, inline tags
            if line.startswith("|") and line.endswith("|"):
                parts = [p.strip() for p in line.strip("|").split("|") if p.strip()]
                # Skip table header rows
                if len(parts) < 2 or all(len(p) < 25 for p in parts):
                    continue
                line = ": ".join(parts)
            line = re.sub(r"^[\-\*•\d\.\)\s]+", "", line)
            line = re.sub(r"\*\*|\*|__|`|</?br\s*/?>", " ", line, flags=re.IGNORECASE)
            line = re.sub(r"\s+", " ", line).strip()
            if 30 <= len(line) <= 280 and not line.lower().startswith(("not reported", "n/a", "aspect:")):
                claims.append(line)
                if len(claims) >= max_claims:
                    break
        return claims

    def _verify_claims_batch(
        self, claims: list[str], context: str,
    ) -> tuple[int, list[str]]:
        """Verify all claims in a single batched LLM call (with overlap fallback)."""
        if not claims:
            return 0, []

        numbered = [{"index": i, "claim": c} for i, c in enumerate(claims)]
        prompt = _BATCH_VERIFY_PROMPT.format(
            context=context[:18000],
            claims_json=json.dumps(numbered, ensure_ascii=False),
        )
        try:
            resp = self._pool.completion(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1, max_tokens=2000,
            )
            content = resp.choices[0].message.content or ""
            raw = content.strip()
            m = re.search(r"\[.*\]", raw, re.DOTALL)
            if m:
                verdicts = json.loads(m.group())
                if isinstance(verdicts, list) and verdicts:
                    faithful = 0
                    notes: list[str] = []
                    by_idx = {
                        v.get("index", i): v
                        for i, v in enumerate(verdicts)
                        if isinstance(v, dict)
                    }
                    for i, claim in enumerate(claims):
                        v = by_idx.get(i, {})
                        if v.get("supported") is True:
                            faithful += 1
                        elif v.get("supported") is False:
                            reason = str(v.get("reason", "")).strip()
                            short_claim = claim[:90] + ("..." if len(claim) > 90 else "")
                            notes.append(
                                f"Partially/unsupported: \"{short_claim}\""
                                + (f" — {reason}" if reason else "")
                            )
                    return faithful, notes
            logger.warning(f"Batch verification returned invalid JSON (len={len(raw)}). Using overlap fallback.")
        except Exception as e:
            logger.warning(f"Batch verification failed: {e}. Using overlap fallback.")

        return self._verify_claims_overlap(claims, context)

    @staticmethod
    def _verify_claims_overlap(
        claims: list[str], context: str,
    ) -> tuple[int, list[str]]:
        """Lexical-overlap fallback when LLM verification is unavailable."""
        stop = {
            "the", "and", "for", "that", "this", "with", "from", "are", "was",
            "were", "been", "have", "has", "had", "not", "but", "into", "their",
            "they", "which", "about", "more", "than", "also", "such", "both",
            "based", "paper", "study", "model", "models", "results", "using",
        }
        ctx_tokens = {
            w for w in re.findall(r"[a-z0-9]{3,}", context.lower())
            if w not in stop
        }
        faithful = 0
        notes: list[str] = []
        for claim in claims:
            c_tokens = {
                w for w in re.findall(r"[a-z0-9]{3,}", claim.lower())
                if w not in stop
            }
            if not c_tokens:
                continue
            overlap = len(c_tokens & ctx_tokens) / len(c_tokens)
            if overlap >= 0.45:
                faithful += 1
            else:
                notes.append(
                    f"Low lexical support ({overlap:.0%}): \"{claim[:80]}\""
                )
        return faithful, notes

    def _verify_claim(self, claim: str, context: str) -> bool:
        """Check if a single claim is supported by the context."""
        try:
            resp = self._pool.completion(
                model=self._model,
                messages=[{"role": "user", "content": _VERIFY_PROMPT.format(
                    context=context[:5000], claim=claim,
                )}],
                temperature=0.1, max_tokens=600,
            )
            raw = (resp.choices[0].message.content or "").strip()
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if m:
                data = json.loads(m.group())
                return bool(data.get("supported", False))
        except Exception as e:
            logger.warning(f"Verification failed: {e}")
        return False

    def _reflect(self, answer: str, context: str) -> tuple[list[str], float]:
        """Run self-reflection on the answer."""
        try:
            resp = self._pool.completion(
                model=self._model,
                messages=[{"role": "user", "content": _REFLECT_PROMPT.format(
                    answer=answer[:3000], context=context[:8000],
                )}],
                temperature=0.2, max_tokens=1200,
            )
            raw = (resp.choices[0].message.content or "").strip()
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if m:
                data = json.loads(m.group())
                issues = [str(x) for x in data.get("issues", []) if x]
                adj = float(data.get("confidence_adjustment", 0.0))
                return issues, max(min(adj, 0.0), -0.3)
        except Exception as e:
            logger.warning(f"Reflection failed: {e}")
        return [], 0.0
