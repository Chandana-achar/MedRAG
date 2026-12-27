"""
core/orchestrator.py — Pipeline Orchestrator

Chains all agents into three main workflows:
  1. ingest(files)  → parsing → chunking → indexing
  2. query(text)    → classify → retrieve → extract → generate → validate
  3. analyze()      → gap detection → knowledge graph → visualization

Provides status callbacks for real-time UI updates.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable, Optional

from core.config import get_settings
from core.models import (
    AgentState, AgentStatus, AttributionReport, Chunk, ClassifiedQuery,
    ExtractedEntity, GapReport, GeneratedResponse,
    SearchResult, Triple, ValidationReport,
)

logger = logging.getLogger(__name__)

StatusCallback = Optional[Callable[[AgentStatus], None]]


class Orchestrator:
    """
    Central pipeline controller that chains all agents.

    Usage:
        orch = Orchestrator(on_status=update_ui)
        orch.ingest(uploaded_files)
        response, validation = orch.query("What is the accuracy of BERT?")
        gap_report = orch.analyze()
    """

    def __init__(self, on_status: StatusCallback = None):
        self._on_status = on_status or (lambda s: None)
        self._settings = get_settings()

        # Lazy-loaded agents
        self._parsing_agent = None
        self._chunking_agent = None
        self._indexing_agent = None
        self._query_classifier = None
        self._retrieval_agent = None
        self._extraction_agent = None
        self._llm_generator = None
        self._gap_agent = None
        self._kg_agent = None
        self._validation_agent = None
        self._viz_agent = None
        self._claim_attributor = None

        # Citation registry (injected from session state)
        self._citation_registry = None

        # State
        self._all_chunks: list[Chunk] = []
        self._all_entities: list[ExtractedEntity] = []
        self._all_triples: list[Triple] = []
        self.last_ingest_errors: list[str] = []
        self.last_parsed_count: int = 0

    # ── Status helper ─────────────────────────────────────────────────

    def _emit(self, name: str, state: AgentState, msg: str = "", progress: float = 0.0):
        self._on_status(AgentStatus(
            name=name, state=state, message=msg, progress=progress,
        ))

    # ── Pipeline 1: Ingestion ─────────────────────────────────────────

    def ingest(self, file_paths: list[str | Path]) -> list[Chunk]:
        """
        Run the full ingestion pipeline: parse → chunk → index.

        Each call to ingest() rebuilds indexes from scratch so that only
        the documents uploaded in this session are included.

        Args:
            file_paths: List of paths to PDF files.

        Returns:
            All generated chunks.
        """
        from agents.ingestion.parsing_agent import ParsingAgent
        from agents.ingestion.chunking_agent import ChunkingAgent
        from agents.ingestion.indexing_agent import IndexingAgent

        if self._parsing_agent is None:
            self._parsing_agent = ParsingAgent()
        if self._chunking_agent is None:
            self._chunking_agent = ChunkingAgent()

        # Always create a fresh IndexingAgent so we don't carry over
        # stale data from previously persisted indexes on disk.
        self._indexing_agent = IndexingAgent()

        # Clear accumulated chunks so only this session's data is used.
        self._all_chunks = []
        self._all_entities = []
        self._all_triples = []
        self.last_ingest_errors = []
        self.last_parsed_count = 0

        # Reset the citation registry so only current-session papers appear.
        if self._citation_registry is not None:
            self._citation_registry.clear()

        if not file_paths:
            self._emit("Parsing Agent", AgentState.ERROR, "No valid PDF files to parse")
            self._emit("Chunking Agent", AgentState.IDLE, "")
            self._emit("Indexing Agent", AgentState.IDLE, "")
            self._emit("Citation Agent", AgentState.IDLE, "")
            return []

        # ── Parse ─────────────────────────────────────────────────────
        self._emit("Parsing Agent", AgentState.RUNNING, "Extracting text from PDFs...")
        documents = []
        for i, fp in enumerate(file_paths):
            try:
                doc = self._parsing_agent.parse(fp)
                documents.append(doc)
                self._emit(
                    "Parsing Agent", AgentState.RUNNING,
                    f"Parsed {doc.filename} ({doc.metadata.page_count} pages)",
                    progress=(i + 1) / len(file_paths),
                )
            except Exception as e:
                logger.error(f"Parse error: {e}")
                self.last_ingest_errors.append(str(e))
                self._emit("Parsing Agent", AgentState.ERROR, str(e))

        self.last_parsed_count = len(documents)

        if not documents:
            self._emit(
                "Parsing Agent", AgentState.ERROR,
                f"Failed to parse {len(file_paths)} document(s)", 1.0,
            )
            self._emit("Citation Agent", AgentState.IDLE, "")
            self._emit("Chunking Agent", AgentState.IDLE, "")
            self._emit("Indexing Agent", AgentState.IDLE, "")
            return []

        parse_summary = (
            f"Parsed {len(documents)}/{len(file_paths)} documents "
            f"({len(self.last_ingest_errors)} failed)"
            if self.last_ingest_errors
            else f"Parsed {len(documents)} documents"
        )
        self._emit("Parsing Agent", AgentState.DONE, parse_summary, 1.0)

        # ── Register in citation registry ─────────────────────────────
        if self._citation_registry is not None:
            self._emit("Citation Agent", AgentState.RUNNING, "Registering documents...")
            for doc in documents:
                ref = self._citation_registry.register(
                    doc_id=doc.id,
                    filename=doc.filename,
                    metadata=doc.metadata,
                )
                logger.info(f"Citation registry: [{ref}] {doc.filename}")
            self._emit(
                "Citation Agent", AgentState.DONE,
                f"Registered {len(documents)} document(s) — "
                f"{self._citation_registry.size} total refs",
                1.0,
            )

        # ── Chunk ─────────────────────────────────────────────────────
        self._emit("Chunking Agent", AgentState.RUNNING, "Splitting into chunks...")
        chunks: list[Chunk] = []
        for i, doc in enumerate(documents):
            doc_chunks = self._chunking_agent.chunk(doc)
            chunks.extend(doc_chunks)
            self._emit(
                "Chunking Agent", AgentState.RUNNING,
                f"{doc.filename}: {len(doc_chunks)} chunks",
                progress=(i + 1) / len(documents),
            )

        if not chunks:
            msg = "No extractable text found in the uploaded PDF(s)."
            self.last_ingest_errors.append(msg)
            self._emit("Chunking Agent", AgentState.ERROR, msg, 1.0)
            self._emit("Indexing Agent", AgentState.IDLE, "")
            return []

        self._all_chunks.extend(chunks)
        self._emit("Chunking Agent", AgentState.DONE, f"Created {len(chunks)} chunks", 1.0)

        # ── Index ─────────────────────────────────────────────────────
        self._emit("Indexing Agent", AgentState.RUNNING, "Building FAISS + BM25 indexes...")

        # Always build from scratch with current session chunks only.
        self._indexing_agent.build(self._all_chunks)

        if self._indexing_agent.is_loaded:
            self._emit("Indexing Agent", AgentState.DONE, "Indexes built and saved", 1.0)
        else:
            self._emit("Indexing Agent", AgentState.ERROR, "Index build produced no vectors", 1.0)

        # ── Baseline regex entity extraction (instant, zero API calls) ──
        try:
            from agents.analysis.extraction_agent import ExtractionAgent
            if self._extraction_agent is None:
                self._extraction_agent = ExtractionAgent()
            self._emit("Extraction Agent", AgentState.RUNNING, "Scanning corpus entities...")
            baseline_entities = []
            for chunk in self._all_chunks:
                baseline_entities.extend(self._extraction_agent._regex_extract(chunk))
            self._merge_entities(baseline_entities)
            self._emit(
                "Extraction Agent", AgentState.DONE,
                f"Detected {len(self._all_entities)} entities", 1.0,
            )
        except Exception as e:
            logger.warning(f"Baseline entity extraction skipped: {e}")

        return chunks

    def _merge_entities(self, new_entities: list[ExtractedEntity]) -> None:
        """Append entities while avoiding duplicates for the same chunk."""
        seen = {
            (e.entity_type, e.name.strip().lower(), e.source_chunk_id)
            for e in self._all_entities
        }
        for e in new_entities:
            key = (e.entity_type, e.name.strip().lower(), e.source_chunk_id)
            if e.name.strip() and key not in seen:
                self._all_entities.append(e)
                seen.add(key)

    # ── Pipeline 2: Query ─────────────────────────────────────────────

    def query(
        self, query_text: str, stream: bool = False,
        intent_override: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> tuple[GeneratedResponse, ValidationReport, list[SearchResult]]:
        """
        Run the full query pipeline: classify → retrieve → generate → validate.

        Args:
            query_text: The user's question.
            stream:     If True, returns a streaming generator in the response.
            intent_override: If set, skip classifier and force this intent
                             ("answer", "compare", "gap_analysis", "summarize").
            top_k:      Override the number of chunks to retrieve.

        Returns:
            Tuple of (GeneratedResponse, ValidationReport, SearchResults).
        """
        from agents.retrieval.query_classifier import QueryClassifier
        from agents.retrieval.retrieval_agent import RetrievalAgent
        from agents.analysis.extraction_agent import ExtractionAgent
        from agents.analysis.llm_generator import LLMGenerator
        from agents.synthesis.validation_agent import ValidationAgent
        from core.models import QueryIntent

        if self._indexing_agent is None or not self._indexing_agent.is_loaded:
            from agents.ingestion.indexing_agent import IndexingAgent
            self._indexing_agent = IndexingAgent()
            self._indexing_agent.load()

        if self._query_classifier is None:
            self._query_classifier = QueryClassifier()
        if self._retrieval_agent is None:
            self._retrieval_agent = RetrievalAgent(self._indexing_agent)
        if self._extraction_agent is None:
            self._extraction_agent = ExtractionAgent()
        if self._llm_generator is None:
            self._llm_generator = LLMGenerator()
        if self._validation_agent is None:
            self._validation_agent = ValidationAgent()

        # ── Classify ──────────────────────────────────────────────────
        self._emit("Query Classifier", AgentState.RUNNING, "Classifying intent...")
        t_pipeline_start = time.time()

        if intent_override:
            # Force the specified intent, skip classifier
            intent_map = {
                "answer": QueryIntent.ANSWER,
                "compare": QueryIntent.COMPARE,
                "gap_analysis": QueryIntent.GAP_ANALYSIS,
                "summarize": QueryIntent.SUMMARIZE,
            }
            forced_intent = intent_map.get(intent_override, QueryIntent.ANSWER)
            classified = ClassifiedQuery(
                original_query=query_text,
                refined_query=query_text,
                intent=forced_intent,
            )
            self._emit(
                "Query Classifier", AgentState.DONE,
                f"Intent: {classified.intent.value} (forced)", 1.0,
            )
        else:
            classified = self._query_classifier.classify(query_text)
            self._emit(
                "Query Classifier", AgentState.DONE,
                f"Intent: {classified.intent.value}", 1.0,
            )

        # ── Retrieve ──────────────────────────────────────────────────
        self._emit("Retrieval Agent", AgentState.RUNNING, "Searching indexes...")

        q_lower = query_text.lower()
        targets_single_file = "(file:" in q_lower
        is_corpus_wide = (
            classified.intent in (QueryIntent.COMPARE, QueryIntent.GAP_ANALYSIS)
            or (classified.intent == QueryIntent.SUMMARIZE and not targets_single_file)
            or any(
                phrase in q_lower
                for phrase in (
                    "uploaded paper", "uploaded research", "these papers",
                    "all papers", "across the", "topics are discussed",
                    "what topics", "main takeaways", "which papers",
                )
            )
        )

        # For COMPARE or corpus-wide questions, fetch a wider pool for multi-doc coverage
        retrieve_k = top_k
        if is_corpus_wide:
            retrieve_k = max(retrieve_k or 0, 30)
        else:
            retrieve_k = retrieve_k or None  # Use default

        results = self._retrieval_agent.search(classified, top_k=retrieve_k)

        # ── Document-diversity enforcement for multi-paper queries ────
        if is_corpus_wide and len(results) > 0:
            num_unique = len({r.chunk.doc_filename for r in results})
            if classified.intent == QueryIntent.COMPARE:
                self._emit(
                    "Comparison Agent", AgentState.RUNNING,
                    "Diversifying results across all papers...",
                )
            compare_k = max(top_k or 12, num_unique * 2)
            results = self._diversify_results(results, final_k=compare_k)
            if classified.intent == QueryIntent.COMPARE:
                doc_names = set(r.chunk.doc_filename for r in results)
                self._emit(
                    "Comparison Agent", AgentState.RUNNING,
                    f"Comparing {len(doc_names)} papers: {', '.join(doc_names)}",
                    progress=0.3,
                )

        self._emit(
            "Retrieval Agent", AgentState.DONE,
            f"Found {len(results)} relevant chunks", 1.0,
        )

        # ── Extract entities ──────────────────────────────────────────
        self._emit("Extraction Agent", AgentState.RUNNING, "Extracting entities...")
        entities = self._extraction_agent.extract_batch(
            [r.chunk for r in results[:5]]
        )
        self._merge_entities(entities)
        self._emit(
            "Extraction Agent", AgentState.DONE,
            f"Total {len(self._all_entities)} entities", 1.0,
        )

        # ── Generate ─────────────────────────────────────────────────
        if classified.intent == QueryIntent.COMPARE:
            self._emit(
                "Comparison Agent", AgentState.RUNNING,
                "Generating cross-paper comparison tables...",
                progress=0.6,
            )

        self._emit("LLM Generator", AgentState.RUNNING, "Generating response...")
        response = self._llm_generator.generate(classified, results)
        self._emit("LLM Generator", AgentState.DONE, "Response generated", 1.0)

        if classified.intent == QueryIntent.COMPARE:
            self._emit(
                "Comparison Agent", AgentState.DONE,
                "Multi-paper comparison complete", 1.0,
            )

        # ── Validate ──────────────────────────────────────────────────
        self._emit("Validation Agent", AgentState.RUNNING, "Checking faithfulness...")
        validation = self._validation_agent.validate(
            response.answer, results, response.confidence,
        )
        self._emit(
            "Validation Agent", AgentState.DONE,
            f"Faithfulness: {validation.faithfulness_score:.0%}", 1.0,
        )

        # ── Attribution ───────────────────────────────────────────────
        attribution = None
        if self._citation_registry is not None and self._citation_registry.size > 0:
            self._emit("Citation Agent", AgentState.RUNNING, "Attributing claims to sources...")
            try:
                from agents.synthesis.citation_agent import ClaimAttributor
                if self._claim_attributor is None:
                    self._claim_attributor = ClaimAttributor()

                attribution = self._claim_attributor.attribute(
                    response.answer, results, self._citation_registry,
                )
                self._emit(
                    "Citation Agent", AgentState.DONE,
                    f"{attribution.supported_claims}/{attribution.total_claims} claims supported",
                    1.0,
                )
            except Exception as e:
                logger.error(f"Attribution failed: {e}")
                self._emit("Citation Agent", AgentState.ERROR, str(e))

        # ── Log total pipeline time ───────────────────────────────────
        total_pipeline_ms = (time.time() - t_pipeline_start) * 1000
        logger.info(
            f"Pipeline total: {total_pipeline_ms:.0f}ms | "
            f"intent={classified.intent.value} | "
            f"chunks={len(results)} | "
            f"model={self._settings.llm_model}"
        )

        return response, validation, results, attribution

    def _diversify_results(
        self, results: list[SearchResult], final_k: int = 10,
    ) -> list[SearchResult]:
        """
        Re-rank search results to ensure all documents are represented.

        Uses round-robin selection: picks the top chunk from each document
        in turn, then fills remaining slots by score.
        """
        from collections import defaultdict

        # Group results by document filename
        doc_buckets: dict[str, list[SearchResult]] = defaultdict(list)
        for r in results:
            doc_buckets[r.chunk.doc_filename].append(r)

        num_docs = len(doc_buckets)
        if num_docs <= 1:
            return results[:final_k]

        # Ensure minimum chunks per document
        min_per_doc = max(2, final_k // num_docs)
        diversified: list[SearchResult] = []
        used_ids: set[str] = set()

        # Round-robin across documents so no paper is starved if context is capped later
        max_len = max(len(v) for v in doc_buckets.values())
        doc_items = list(doc_buckets.items())
        for round_idx in range(min_per_doc):
            for doc_name, doc_results in doc_items:
                if round_idx < len(doc_results):
                    r = doc_results[round_idx]
                    if r.chunk.id not in used_ids:
                        diversified.append(r)
                        used_ids.add(r.chunk.id)

        # Ensure each document also contributes its best conclusion/limitations chunk
        _gap_kws = (
            "limitation", "future", "conclusion", "challenge", "gap",
            "weakness", "further", "generaliz", "external validation",
        )
        for doc_name, doc_results in doc_items:
            unused = [r for r in doc_results if r.chunk.id not in used_ids]
            if not unused:
                continue
            best_gap = max(
                unused,
                key=lambda r: (
                    sum(1 for kw in _gap_kws if kw in r.chunk.text.lower()),
                    r.chunk.page_num,
                ),
            )
            if sum(1 for kw in _gap_kws if kw in best_gap.chunk.text.lower()) > 0:
                diversified.append(best_gap)
                used_ids.add(best_gap.chunk.id)

        # Round 2: Fill remaining slots round-robin across docs
        remaining = max(final_k, num_docs * 2) - len(diversified)
        if remaining > 0:
            for round_idx in range(min_per_doc, max_len):
                for doc_name, doc_results in doc_items:
                    if round_idx < len(doc_results):
                        r = doc_results[round_idx]
                        if r.chunk.id not in used_ids:
                            diversified.append(r)
                            used_ids.add(r.chunk.id)
                            remaining -= 1
                            if remaining <= 0:
                                break
                if remaining <= 0:
                    break

        # Re-assign rank numbers while preserving balanced round-robin order
        for i, r in enumerate(diversified):
            r.rank = i + 1

        logger.info(
            f"Diversified results: {len(diversified)} chunks from "
            f"{len(doc_buckets)} documents "
            f"({', '.join(f'{k}: {len(v)}' for k, v in doc_buckets.items())})"
        )

        return diversified

    # ── Pipeline 3: Analyze ───────────────────────────────────────────

    def analyze(self) -> tuple[GapReport, dict, list[ExtractedEntity]]:
        """
        Run deep analysis: gap detection + knowledge graph.

        Returns:
            Tuple of (GapReport, graph_stats, all_entities).
        """
        from agents.analysis.gap_detection import GapDetectionAgent
        from agents.synthesis.knowledge_graph import KnowledgeGraphAgent

        if self._indexing_agent is None or not self._indexing_agent.is_loaded:
            from agents.ingestion.indexing_agent import IndexingAgent
            self._indexing_agent = IndexingAgent()
            self._indexing_agent.load()

        if self._gap_agent is None:
            self._gap_agent = GapDetectionAgent()
        if self._kg_agent is None:
            self._kg_agent = KnowledgeGraphAgent()

        # ── Gap Detection ─────────────────────────────────────────────
        self._emit("Gap Detection", AgentState.RUNNING, "Clustering embeddings...")
        embeddings = self._indexing_agent.get_all_embeddings()
        chunk_ids = self._indexing_agent.chunk_ids
        chunk_texts = [
            self._indexing_agent.chunk_map[cid].text for cid in chunk_ids
        ]
        gap_report = self._gap_agent.detect(embeddings, chunk_ids, chunk_texts)
        self._emit("Gap Detection", AgentState.DONE, f"Found {len(gap_report.gaps)} gaps", 1.0)

        # ── Knowledge Graph ───────────────────────────────────────────
        self._emit("Knowledge Graph", AgentState.RUNNING, "Extracting triples...")

        # Use a sample of chunks for KG extraction (API rate limits)
        sample_chunks = [
            self._indexing_agent.chunk_map[cid]
            for cid in chunk_ids[:20]
        ]
        triples = self._kg_agent.extract_triples(sample_chunks)
        self._all_triples.extend(triples)

        G = self._kg_agent.build_graph(triples)
        self._kg_agent.save_graph(G)
        stats = self._kg_agent.get_stats(G)

        self._emit(
            "Knowledge Graph", AgentState.DONE,
            f"{stats['total_nodes']} nodes, {stats['total_edges']} edges", 1.0,
        )

        return gap_report, stats, self._all_entities

    # ── Accessors ─────────────────────────────────────────────────────

    def set_citation_registry(self, registry) -> None:
        """Inject the session-state-backed citation registry."""
        self._citation_registry = registry

    @property
    def citation_registry(self):
        return self._citation_registry

    @property
    def indexing_agent(self):
        return self._indexing_agent

    @property
    def kg_agent(self):
        return self._kg_agent

    @property
    def all_entities(self):
        return self._all_entities

    @property
    def all_chunks(self):
        return self._all_chunks
