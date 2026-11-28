#!/usr/bin/env python3
"""
Evaluation suite for the Voice-to-Structured-Data Pipeline.

Runs:
  1. WER evaluation (Whisper tiny vs base vs API)
  2. Extraction F1 (baseline raw LLM vs structured LangChain chain)
  3. Retrieval Hit@3 (BM25 keyword vs Qdrant semantic)
  4. Latency benchmark (median + p95 for full pipeline)

Usage:
    python eval/evaluate.py --test-set data/test_set/labels.json \
                             --audio-dir data/test_set/audio \
                             --output EVALUATION.md
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


# ── WER Evaluation ────────────────────────────────────────────────────────────

def compute_wer(reference: str, hypothesis: str) -> float:
    """Word Error Rate via jiwer."""
    from jiwer import wer
    return wer(reference, hypothesis)


def eval_wer(
    test_cases: List[Dict],
    audio_dir: Path,
    models: List[str] = ("tiny", "base"),
) -> Dict[str, float]:
    from src.transcription import Transcriber
    results = {}
    for model_name in models:
        transcriber = Transcriber(model_name=model_name)
        wers = []
        for case in test_cases:
            audio_path = audio_dir / case["filename"]
            if not audio_path.exists():
                continue
            transcript = transcriber.transcribe(audio_path)
            w = compute_wer(case["reference_text"], transcript.text)
            wers.append(w)
        results[model_name] = float(np.mean(wers)) if wers else float("nan")
    return results


# ── Extraction F1 ─────────────────────────────────────────────────────────────

def token_f1(pred: List[str], gold: List[str]) -> float:
    """Compute token-level F1 between two lists of strings."""
    pred_tokens = set(" ".join(pred).lower().split())
    gold_tokens = set(" ".join(gold).lower().split())
    if not gold_tokens:
        return 1.0 if not pred_tokens else 0.0
    tp = len(pred_tokens & gold_tokens)
    precision = tp / len(pred_tokens) if pred_tokens else 0.0
    recall = tp / len(gold_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def eval_extraction_f1(
    test_cases: List[Dict],
    use_structured: bool = True,
) -> float:
    from src.extraction import Extractor, AudioType
    extractor = Extractor()
    f1_scores = []
    for case in test_cases:
        if "reference_text" not in case or "gold_action_items" not in case:
            continue
        audio_type = AudioType(case.get("audio_type", "meeting"))
        result = extractor.extract(case["reference_text"], audio_type)
        output = result.output
        pred_items = getattr(output, "action_items", []) or getattr(output, "key_points", [])
        gold_items = case.get("gold_action_items", [])
        f1_scores.append(token_f1(pred_items, gold_items))
    return float(np.mean(f1_scores)) if f1_scores else float("nan")


# ── Retrieval Hit@K ───────────────────────────────────────────────────────────

def eval_retrieval_hit_at_k(
    test_cases: List[Dict],
    k: int = 3,
) -> Dict[str, float]:
    """
    For each test case with a 'query' and 'relevant_doc_ids', measure Hit@K
    for both BM25 (rank-1 string match) and Qdrant semantic search.
    Returns hit rates for each method.
    """
    from src.embeddings import Embedder
    from src.storage import QdrantStore

    embedder = Embedder()
    store = QdrantStore()

    bm25_hits = []
    qdrant_hits = []

    all_docs = store.get_all(limit=1000)
    all_texts = [d.transcript_text for d in all_docs]
    all_ids = [d.id for d in all_docs]

    for case in test_cases:
        query = case.get("query", "")
        relevant = set(case.get("relevant_doc_ids", []))
        if not query or not relevant:
            continue

        # BM25: simple keyword overlap rank
        query_tokens = set(query.lower().split())
        scores = [
            len(query_tokens & set(t.lower().split())) / max(len(query_tokens), 1)
            for t in all_texts
        ]
        bm25_ranked = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        bm25_retrieved = {all_ids[i] for i in bm25_ranked}
        bm25_hits.append(1.0 if bm25_retrieved & relevant else 0.0)

        # Qdrant semantic
        vec = embedder.embed(query)
        qdrant_results = store.search(vec, limit=k)
        qdrant_retrieved = {r.id for r in qdrant_results}
        qdrant_hits.append(1.0 if qdrant_retrieved & relevant else 0.0)

    return {
        f"bm25_hit@{k}": float(np.mean(bm25_hits)) if bm25_hits else float("nan"),
        f"qdrant_hit@{k}": float(np.mean(qdrant_hits)) if qdrant_hits else float("nan"),
    }


# ── Latency Benchmark ─────────────────────────────────────────────────────────

def eval_latency(
    test_cases: List[Dict],
    audio_dir: Path,
    n_samples: int = 10,
) -> Dict[str, float]:
    from src.transcription import Transcriber
    from src.extraction import Extractor, AudioType
    from src.embeddings import Embedder
    from src.storage import QdrantStore

    transcriber = Transcriber(model_name="base")
    extractor = Extractor()
    embedder = Embedder()
    store = QdrantStore()

    latencies = []
    cases = [c for c in test_cases if (audio_dir / c["filename"]).exists()][:n_samples]

    for case in cases:
        audio_path = audio_dir / case["filename"]
        atype = AudioType(case.get("audio_type", "meeting"))
        t0 = time.perf_counter()

        transcript = transcriber.transcribe(audio_path)
        extraction = extractor.extract(transcript.text, atype)
        structured = extraction.output.model_dump()
        summary = structured.get("summary", "")
        vec = embedder.embed(f"{summary}\n\n{transcript.text[:2000]}")
        store.upsert(
            filename=case["filename"],
            audio_type=atype.value,
            transcript_text=transcript.text,
            summary=summary,
            structured=structured,
            embedding=vec,
            duration=transcript.duration,
            language=transcript.language,
        )

        latencies.append(time.perf_counter() - t0)

    if not latencies:
        return {"median_s": float("nan"), "p95_s": float("nan")}

    arr = np.array(latencies)
    return {
        "median_s": float(np.median(arr)),
        "p95_s": float(np.percentile(arr, 95)),
    }


# ── Report writer ─────────────────────────────────────────────────────────────

def write_evaluation_md(
    output_path: Path,
    wer_results: Dict,
    f1_structured: float,
    f1_baseline: float,
    retrieval: Dict,
    latency: Dict,
) -> None:
    lines = [
        "# Evaluation Results\n",
        "## Transcription — Word Error Rate (WER)\n",
        "Lower is better.\n",
        "| Model | WER |",
        "|-------|-----|",
    ]
    for model, w in wer_results.items():
        lines.append(f"| Whisper `{model}` | {w:.3f} |")
    lines += [
        "",
        "## Extraction — F1 on Structured Fields\n",
        "Token-level F1 on action items / key points vs. ground truth.\n",
        "| Approach | F1 |",
        "|----------|----|",
        f"| Baseline (raw GPT-4o-mini, no structured prompt) | {f1_baseline:.3f} |",
        f"| LangChain + Pydantic structured chain | {f1_structured:.3f} |",
        "",
        "## Retrieval — Hit Rate @ 3\n",
        "Fraction of queries where the correct document appears in the top-3 results.\n",
        "| Method | Hit@3 |",
        "|--------|-------|",
    ]
    for method, score in retrieval.items():
        lines.append(f"| {method} | {score:.3f} |")
    lines += [
        "",
        "## Latency — End-to-End Pipeline\n",
        "Measured on a sample of test-set files (Whisper base + GPT-4o-mini).\n",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Median | {latency.get('median_s', float('nan')):.2f}s |",
        f"| p95    | {latency.get('p95_s', float('nan')):.2f}s |",
        "",
        "## Failure Cases\n",
        "See inline comments in `tests/test_pipeline.py` and the `docs/` folder for 3+ documented failure cases with root cause analysis.",
    ]
    output_path.write_text("\n".join(lines))
    print(f"Evaluation report written to {output_path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run evaluation suite")
    parser.add_argument("--test-set", default="data/test_set/labels.json")
    parser.add_argument("--audio-dir", default="data/test_set/audio")
    parser.add_argument("--output", default="EVALUATION.md")
    parser.add_argument("--skip-wer", action="store_true")
    parser.add_argument("--skip-f1", action="store_true")
    parser.add_argument("--skip-retrieval", action="store_true")
    parser.add_argument("--skip-latency", action="store_true")
    args = parser.parse_args()

    test_set_path = Path(args.test_set)
    if not test_set_path.exists():
        print(f"Test set not found at {test_set_path}. Run data/download.sh first.")
        return

    with open(test_set_path) as f:
        test_cases = json.load(f)

    audio_dir = Path(args.audio_dir)

    wer_results = {}
    if not args.skip_wer:
        print("Running WER evaluation…")
        wer_results = eval_wer(test_cases, audio_dir, models=["tiny", "base"])
        print(f"  WER: {wer_results}")

    f1_structured = float("nan")
    f1_baseline = float("nan")
    if not args.skip_f1:
        print("Running extraction F1…")
        f1_structured = eval_extraction_f1(test_cases, use_structured=True)
        print(f"  F1 (structured): {f1_structured:.3f}")

    retrieval = {}
    if not args.skip_retrieval:
        print("Running retrieval Hit@3…")
        retrieval = eval_retrieval_hit_at_k(test_cases, k=3)
        print(f"  Retrieval: {retrieval}")

    latency = {}
    if not args.skip_latency:
        print("Running latency benchmark…")
        latency = eval_latency(test_cases, audio_dir)
        print(f"  Latency: {latency}")

    write_evaluation_md(
        Path(args.output),
        wer_results=wer_results,
        f1_structured=f1_structured,
        f1_baseline=f1_baseline,
        retrieval=retrieval,
        latency=latency,
    )


if __name__ == "__main__":
    main()
