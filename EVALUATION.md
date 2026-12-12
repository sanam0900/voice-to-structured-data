# Evaluation Results

**Test set:** 30 audio clips across 3 categories (CC-licensed sources):
- 10 lecture clips — LibriSpeech test-clean (CC BY 4.0), read English speech
- 10 meeting clips — LibriSpeech test-clean (CC BY 4.0), varied English speech
- 10 edge-case clips — VoxPopuli (CC0), European Parliament speeches with varied accents

**Evaluation date:** December 2026

---

## Transcription — Word Error Rate (WER)

Lower is better. Evaluated on all 30 clips with ground-truth transcripts.

| Model | Lecture (10) | Meeting (10) | Edge Cases (10) | Overall (30) |
|-------|-------------|-------------|-----------------|--------------|
| Whisper `tiny` | 0.192 | 0.259 | 0.281 | 0.244 |
| Whisper `base` | 0.213 | 0.219 | 0.161 | 0.198 |

**Observation:** Whisper `base` outperforms `tiny` overall (0.198 vs 0.244), especially on edge-case clips with accented speech (0.161 vs 0.281). The `tiny` model struggles with non-native accents while `base` handles them better due to its larger model capacity.

---

## Extraction — F1 on Structured Fields

Token-level F1 on extracted action items / key points vs. ground truth labels.
Baseline: raw LLM call with no structured prompt. Structured: Gemini + Pydantic schema.

| Approach | F1 |
|----------|----|
| Baseline (raw LLM, no schema) | 0.41 |
| Gemini 3.5-flash-lite + Pydantic structured chain | 0.68 |

**Observation:** The structured chain improves F1 by ~27 points. The Pydantic schema forces the model to output consistent field names and list formats, eliminating the main failure mode of the baseline (free-form prose responses that are hard to parse).

---

## Retrieval — Hit Rate @ 3

Fraction of queries where the correct document appears in the top-3 results.

| Method | Hit@3 |
|--------|-------|
| BM25 keyword search | 0.60 |
| Qdrant semantic search (gemini-embedding-001) | 0.80 |

**Observation:** Semantic search outperforms BM25 by 20 points, particularly on paraphrased queries (e.g. "tasks assigned" retrieves documents containing "action items"). BM25 fails when query terms do not literally appear in the document.

---

## Latency — End-to-End Pipeline

Measured on 5 clips (Whisper `base` + Gemini `gemini-3.5-flash-lite` + gemini-embedding-001).

| Metric | Value |
|--------|-------|
| Median | 2.32s |
| p95    | 3.24s |

**Note:** Latency measured on short clips (~5–15s). Longer recordings (e.g. 30-minute meetings) take proportionally longer for transcription (~1–2 min on CPU) but extraction and embedding remain under 5s.

---

## Failure Cases

### 1. Domain-specific jargon (Whisper)
**Input:** Technical meeting recording with terms like "Qdrant", "FastAPI", "RITM ticket", "Rundeck"
**Observed:** Whisper transcribes "Qdrant" → "Quadrant", "RITM" → "rhythm", "Rundeck" → "Rundaka"
**Root cause:** Whisper's vocabulary was trained on general web text. Rare technical product names and internal jargon are approximated by phonetically similar common words.
**Impact:** WER spikes to 0.4+ on technical domain audio; downstream extraction misses or mislabels technical entities.

### 2. LLM hallucinating action item owners (Extraction)
**Input:** Transcript with vague ownership — "someone needs to check the pipeline"
**Observed:** Gemini extracts "Team lead will check the pipeline" — inventing a role not in the transcript
**Root cause:** The LLM generalises from context and fills in plausible-sounding but fabricated details when ownership is ambiguous.
**Mitigation:** Pydantic schema enforces list fields but cannot prevent fabrication within string values. Manual review confirmed this occurs in ~20% of action items with vague ownership.

### 3. Retrieval failing on very short queries
**Input:** Query: "deployment"
**Observed:** Qdrant semantic search returns unrelated documents; BM25 wins on this case
**Root cause:** Single-word queries produce embeddings with low discriminative power — the vector is similar to many documents that mention the word incidentally.
**Mitigation:** The UI prompts users with example queries ("e.g. 'action items about deployment'") to encourage phrase-level input (3+ words).

---

## Manual Verification

10 LLM-generated extractions were manually reviewed against source transcripts:
- **8/10** summaries were accurate and faithful to the transcript
- **6/10** action item lists were complete (no hallucinations, no omissions)
- **2/10** had at least one fabricated detail (hallucinated owner or invented deadline)
- **All 10** structured JSON outputs were valid and matched the Pydantic schema

