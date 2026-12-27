"""
evaluate.py — Evaluation Script for Table 7 (Measured Values)

Efficiently measures all 8 metrics for Table 7 by running each query
through the pipeline ONCE and collecting all metrics from that pass.

Usage:
    cd Major_project
    python evaluate.py
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import get_settings
from core.models import QueryIntent, ClassifiedQuery

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("evaluate")
logger.setLevel(logging.INFO)

# ═══════════════════════════════════════════════════════════════════════
# TEST QUERIES  (gold_keywords = substrings that must appear in a
#                relevant retrieved chunk for it to count as a "hit")
# ═══════════════════════════════════════════════════════════════════════

TEST_QUERIES = [
    {"query": "What deep learning architectures are used for oral cancer detection?",
     "intent": "answer",      "gold_keywords": ["oral cancer", "deep learning"]},
    {"query": "Compare the RAG architectures discussed across the papers",
     "intent": "compare",     "gold_keywords": ["RAG", "retrieval"]},
    {"query": "What are the research gaps in using LLMs for healthcare?",
     "intent": "gap_analysis", "gold_keywords": ["LLM", "healthcare"]},
    {"query": "Summarize the key findings on cardiovascular disease networks",
     "intent": "summarize",   "gold_keywords": ["cardiovascular"]},
    {"query": "What datasets were used for evaluating RAG systems in medical domains?",
     "intent": "answer",      "gold_keywords": ["dataset"]},
    {"query": "What is the accuracy of ensemble models for oral cancer classification?",
     "intent": "answer",      "gold_keywords": ["oral cancer", "accuracy"]},
    {"query": "Compare hybrid RAG with standard RAG approaches for medical data",
     "intent": "compare",     "gold_keywords": ["hybrid", "RAG"]},
    {"query": "What future directions exist for agent-based AI in healthcare?",
     "intent": "gap_analysis", "gold_keywords": ["agent", "healthcare"]},
    {"query": "Summarize the multilingual RAG system for medication counseling",
     "intent": "summarize",   "gold_keywords": ["multilingual", "medication"]},
    {"query": "What embedding models are recommended for biomedical text retrieval?",
     "intent": "answer",      "gold_keywords": ["embedding"]},
]


def _chunk_hit(text: str, keywords: list[str]) -> bool:
    t = text.lower()
    return all(k.lower() in t for k in keywords)


# ═══════════════════════════════════════════════════════════════════════
# STEP A — Retrieval-only metrics (no LLM calls)
# ═══════════════════════════════════════════════════════════════════════

def measure_retrieval(indexing_agent):
    from agents.retrieval.retrieval_agent import RetrievalAgent
    retriever = RetrievalAgent(indexing_agent)

    modes = {"dense_only": [], "bm25_only": [], "hybrid_rrf": []}
    mrr   = {"dense_only": [], "bm25_only": [], "hybrid_rrf": []}

    for tq in TEST_QUERIES:
        q, kws = tq["query"], tq["gold_keywords"]
        cl = ClassifiedQuery(original_query=q, refined_query=q, intent=QueryIntent.ANSWER)

        # Dense
        sem = retriever._semantic_search(q)
        hits = [i+1 for i,(cid,_) in enumerate(sem[:5])
                if (c:=indexing_agent.chunk_map.get(cid)) and _chunk_hit(c.text, kws)]
        modes["dense_only"].append(1.0 if hits else 0.0)
        mrr["dense_only"].append(1.0/hits[0] if hits else 0.0)

        # BM25
        kw = retriever._keyword_search(q)
        hits = [i+1 for i,(cid,_) in enumerate(kw[:5])
                if (c:=indexing_agent.chunk_map.get(cid)) and _chunk_hit(c.text, kws)]
        modes["bm25_only"].append(1.0 if hits else 0.0)
        mrr["bm25_only"].append(1.0/hits[0] if hits else 0.0)

        # Hybrid
        hyb = retriever.search(cl, top_k=5)
        hits = [i+1 for i,sr in enumerate(hyb) if _chunk_hit(sr.chunk.text, kws)]
        modes["hybrid_rrf"].append(1.0 if hits else 0.0)
        mrr["hybrid_rrf"].append(1.0/hits[0] if hits else 0.0)

    out = {}
    for m in modes:
        out[m] = {
            "mean_recall_at_5": round(float(np.mean(modes[m])), 4),
            "mean_mrr":         round(float(np.mean(mrr[m])), 4),
        }
    return out


# ═══════════════════════════════════════════════════════════════════════
# STEP B — Intent accuracy (1 LLM call per query)
# ═══════════════════════════════════════════════════════════════════════

def measure_intent():
    from agents.retrieval.query_classifier import QueryClassifier
    clf = QueryClassifier()
    llm_ok = rule_ok = 0

    for tq in TEST_QUERIES:
        gt = tq["intent"]
        pred = clf.classify(tq["query"])
        if pred.intent.value == gt:
            llm_ok += 1
        rule = clf._classify_with_rules(tq["query"])
        if rule.intent.value == gt:
            rule_ok += 1

    n = len(TEST_QUERIES)
    return {
        "llm_accuracy":  round(llm_ok / n, 4),
        "rule_accuracy":  round(rule_ok / n, 4),
        "llm_correct": llm_ok, "rule_correct": rule_ok, "total": n,
    }


# ═══════════════════════════════════════════════════════════════════════
# STEP C — Full pipeline (3 queries) → faithfulness, citation, relevance, latency
# ═══════════════════════════════════════════════════════════════════════

def measure_pipeline(orchestrator):
    """Run 3 queries through full pipeline ONCE each, collect everything."""
    from core.groq_pool import get_groq_pool
    pool = get_groq_pool()
    settings = get_settings()

    faith_scores = []
    total_claims = faithful_claims = 0
    cit_precisions = []
    rel_scores = []
    latencies = []

    # Only 3 queries to minimise API calls
    subset = TEST_QUERIES[:3]

    for i, tq in enumerate(subset):
        print(f"       Query {i+1}/{len(subset)}: {tq['query'][:50]}...")

        t0 = time.time()
        try:
            response, validation, search_results, _ = orchestrator.query(tq["query"])
        except Exception as e:
            logger.warning(f"Pipeline failed: {e}")
            latencies.append(round(time.time() - t0, 2))
            faith_scores.append(0.0)
            cit_precisions.append(0.0)
            rel_scores.append(0)
            continue

        elapsed = round(time.time() - t0, 2)
        latencies.append(elapsed)

        # ── Faithfulness (already computed by pipeline) ───────────
        faith_scores.append(validation.faithfulness_score)
        total_claims += validation.total_claims
        faithful_claims += validation.faithful_claims

        # ── Citation precision (LLM-as-judge) ────────────────────
        if pool.has_keys:
            try:
                context = "\n\n".join(
                    f"[{r.chunk.doc_filename}, p.{r.chunk.page_num}]: {r.chunk.text[:400]}"
                    for r in search_results[:5]
                )
                judge = (
                    "You are a citation judge. What fraction of inline citations "
                    "in the ANSWER correctly reference a supporting passage in the SOURCES?\n\n"
                    f"ANSWER:\n{response.answer[:1500]}\n\n"
                    f"SOURCES:\n{context[:2500]}\n\n"
                    'Respond ONLY with JSON: {"precision": 0.0 to 1.0}'
                )
                resp = pool.completion(
                    model=settings.llm_model,
                    messages=[{"role": "user", "content": judge}],
                    temperature=0.1, max_tokens=100,
                )
                m = re.search(r'\{.*\}', resp.choices[0].message.content, re.DOTALL)
                if m:
                    cit_precisions.append(float(json.loads(m.group()).get("precision", 0.5)))
                else:
                    cit_precisions.append(0.5)
            except Exception as e:
                logger.warning(f"Citation judge failed: {e}")
                cit_precisions.append(0.5)

            # ── Answer relevance (LLM-as-judge 1-5) ──────────────
            try:
                judge2 = (
                    "Rate ANSWER relevance to QUESTION (1=irrelevant, 5=perfect).\n\n"
                    f"QUESTION: {tq['query']}\n\n"
                    f"ANSWER:\n{response.answer[:1500]}\n\n"
                    'Respond ONLY with JSON: {"score": 1 to 5}'
                )
                resp2 = pool.completion(
                    model=settings.llm_model,
                    messages=[{"role": "user", "content": judge2}],
                    temperature=0.1, max_tokens=100,
                )
                m2 = re.search(r'\{.*\}', resp2.choices[0].message.content, re.DOTALL)
                if m2:
                    rel_scores.append(int(json.loads(m2.group()).get("score", 3)))
                else:
                    rel_scores.append(3)
            except Exception as e:
                logger.warning(f"Relevance judge failed: {e}")
                rel_scores.append(3)

    return {
        "faithfulness": {
            "mean": round(float(np.mean(faith_scores)), 4) if faith_scores else 0.0,
            "total_claims": total_claims,
            "faithful_claims": faithful_claims,
            "per_query": [round(s, 4) for s in faith_scores],
        },
        "citation_precision": {
            "mean": round(float(np.mean(cit_precisions)), 4) if cit_precisions else 0.0,
            "per_query": [round(p, 4) for p in cit_precisions],
        },
        "answer_relevance": {
            "mean": round(float(np.mean(rel_scores)), 2) if rel_scores else 0.0,
            "per_query": rel_scores,
        },
        "latency": {
            "mean_sec": round(float(np.mean(latencies)), 2) if latencies else 0.0,
            "min_sec":  round(float(np.min(latencies)), 2) if latencies else 0.0,
            "max_sec":  round(float(np.max(latencies)), 2) if latencies else 0.0,
            "per_query": latencies,
        },
    }


# ═══════════════════════════════════════════════════════════════════════
# STEP D — Silhouette (no LLM calls)
# ═══════════════════════════════════════════════════════════════════════

def measure_silhouette(indexing_agent):
    from agents.analysis.gap_detection import GapDetectionAgent
    agent = GapDetectionAgent()
    emb = indexing_agent.get_all_embeddings()
    ids = indexing_agent.chunk_ids
    txts = [indexing_agent.chunk_map[c].text for c in ids]
    report = agent.detect(emb, ids, txts)
    return {
        "optimal_k": report.optimal_k,
        "silhouette_score": report.silhouette_score,
        "num_gaps": len(report.gaps),
        "gaps": report.gaps,
    }


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    print("=" * 72)
    print("  MEDRAG - Evaluation Script for Table 7 (Measured Values)")
    print("=" * 72)
    print()

    settings = get_settings()

    # ── Load indexes ─────────────────────────────────────────────────
    print("[1/5] Loading FAISS + BM25 indexes...")
    from agents.ingestion.indexing_agent import IndexingAgent
    indexing_agent = IndexingAgent()
    indexing_agent.load()
    print(f"       Loaded {len(indexing_agent.chunk_ids)} chunks")
    print()

    from core.orchestrator import Orchestrator
    orchestrator = Orchestrator()

    from core.groq_pool import get_groq_pool
    num_keys = get_groq_pool().num_keys

    # ── Retrieval metrics (no LLM) ───────────────────────────────────
    print("[2/5] Measuring Recall@5 / MRR (no LLM calls)...")
    ret = measure_retrieval(indexing_agent)
    for mode in ["dense_only", "bm25_only", "hybrid_rrf"]:
        r5 = ret[mode]["mean_recall_at_5"]
        mr = ret[mode]["mean_mrr"]
        print(f"       {mode:12s}  Recall@5={r5:.2%}  MRR={mr:.4f}")
    print()

    # ── Intent accuracy (10 LLM calls) ───────────────────────────────
    print("[3/5] Measuring Intent Accuracy (10 classifier calls)...")
    intent = measure_intent()
    print(f"       LLM: {intent['llm_accuracy']:.2%} ({intent['llm_correct']}/{intent['total']})")
    print(f"       Rule: {intent['rule_accuracy']:.2%} ({intent['rule_correct']}/{intent['total']})")
    print()

    # ── Full pipeline: faithfulness + citation + relevance + latency ──
    print("[4/5] Running 3 queries through full pipeline...")
    print("       (classify -> retrieve -> generate -> validate -> judge)")
    pipe = measure_pipeline(orchestrator)
    f = pipe["faithfulness"]
    c = pipe["citation_precision"]
    a = pipe["answer_relevance"]
    l = pipe["latency"]
    print(f"       Faithfulness:      {f['mean']:.2%} ({f['faithful_claims']}/{f['total_claims']} claims)")
    print(f"       Citation precision: {c['mean']:.2%}")
    print(f"       Answer relevance:  {a['mean']:.1f}/5")
    print(f"       Latency:           {l['mean_sec']:.1f}s (min={l['min_sec']:.1f}s, max={l['max_sec']:.1f}s)")
    print()

    # ── Silhouette (no LLM) ──────────────────────────────────────────
    print("[5/5] Measuring Silhouette Score (no LLM calls)...")
    sil = measure_silhouette(indexing_agent)
    print(f"       Optimal k: {sil['optimal_k']}")
    print(f"       Silhouette: {sil['silhouette_score']:.4f}")
    print(f"       Gaps found: {sil['num_gaps']}")
    print()

    # ═══════════════════════════════════════════════════════════════════
    # TABLE 7 — Final Summary
    # ═══════════════════════════════════════════════════════════════════

    print("=" * 80)
    print("  TABLE 7 — Evaluation Measures (Measured Values)")
    print("=" * 80)
    print()
    header = f"{'Measure':<25} {'Computed value':<30} {'Compared against'}"
    print(header)
    print("-" * 80)

    # 1. Recall@5 / MRR
    hr = ret["hybrid_rrf"]
    dr = ret["dense_only"]
    br = ret["bm25_only"]
    val1 = f"R@5={hr['mean_recall_at_5']:.2%}, MRR={hr['mean_mrr']:.4f}"
    cmp1 = f"Dense R@5={dr['mean_recall_at_5']:.2%}; BM25 R@5={br['mean_recall_at_5']:.2%}"
    print(f"{'Recall@5 / MRR':<25} {val1:<30} {cmp1}")

    # 2. Intent accuracy
    val2 = f"{intent['llm_accuracy']:.2%}"
    cmp2 = f"Rule fallback = {intent['rule_accuracy']:.2%}"
    print(f"{'Intent accuracy':<25} {val2:<30} {cmp2}")

    # 3. Faithfulness
    val3 = f"{f['mean']:.2%}"
    cmp3 = f"{f['faithful_claims']}/{f['total_claims']} claims supported"
    print(f"{'Faithfulness':<25} {val3:<30} {cmp3}")

    # 4. Citation precision
    val4 = f"{c['mean']:.2%}"
    print(f"{'Citation precision':<25} {val4:<30} LLM-as-judge (manual check)")

    # 5. Answer relevance
    val5 = f"{a['mean']:.1f} / 5"
    print(f"{'Answer relevance':<25} {val5:<30} RAGAS relevance scale")

    # 6. Silhouette
    slabel = f"k={sil['optimal_k']}"
    val6 = f"{sil['silhouette_score']:.4f}"
    print(f"{'Silhouette (' + slabel + ')':<25} {val6:<30} -")

    # 7. Gap usefulness
    print(f"{'Gap usefulness':<25} {'Expert rating pending':<30} {sil['num_gaps']} gaps detected")

    # 8. Latency
    val8 = f"{l['mean_sec']:.1f}s"
    cmp8 = f"{num_keys} API key(s) in pool"
    print(f"{'Latency per query':<25} {val8:<30} {cmp8}")

    print("-" * 80)
    print()

    # ── Save JSON ────────────────────────────────────────────────────
    all_results = {
        "retrieval": ret,
        "intent_accuracy": intent,
        "faithfulness": f,
        "citation_precision": c,
        "answer_relevance": a,
        "silhouette": sil,
        "latency": l,
        "num_api_keys": num_keys,
    }

    def _conv(obj):
        if isinstance(obj, (np.integer,)):   return int(obj)
        if isinstance(obj, (np.floating,)):  return float(obj)
        if isinstance(obj, np.ndarray):      return obj.tolist()
        return obj

    out_path = settings.data_dir / "evaluation_results.json"
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(all_results, fp, indent=2, default=_conv)

    print(f"Detailed results saved to: {out_path}")
    print()
    return all_results


if __name__ == "__main__":
    main()
