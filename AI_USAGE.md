# AI Usage Disclosure

This file documents all use of AI assistance in this project, in accordance with course requirements.

## Tools Used

| Tool | Purpose |
|------|---------|
| Claude (Anthropic) | Specification drafting, architecture design, code scaffolding, debugging |
| GitHub Copilot | Inline code suggestions during development |
| Gemini 3.5-flash-lite (Google) | Structured extraction of meeting/lecture/interview/voice note data at runtime |
| Gemini Embedding 001 (Google) | Generating dense vectors for semantic search at runtime |

---

## What Was AI-Assisted

### Specification & Architecture
- Initial project specification and architecture diagram drafted with Claude assistance, then reviewed and approved by student
- Technology choices (Qdrant, Pydantic schemas, FastAPI structure) discussed and decided with AI suggestions

### Code
- Boilerplate project structure and module skeletons generated with Claude
- Transcriber, Extractor, Embedder, QdrantStore class structures scaffolded with AI assistance
- FastAPI endpoint signatures and Streamlit UI layout suggested by AI
- All logic reviewed, understood, and verified by student before committing

### Debugging
- Dependency conflicts (numpy, langchain-core, google-genai SDK migration) resolved with Claude assistance
- Switch from OpenAI to Google Gemini API debugged with Claude

---

## What Was NOT AI-Assisted

- Evaluation design and metric selection (WER, F1, Hit@3, latency)
- Ground-truth label creation for the 30-item test set
- Manual verification of 10 LLM-generated extractions
- Failure case identification and root cause analysis
- Video recording and narration
- Final review and testing of the complete pipeline

---

## Runtime AI Components

The following AI models are used by the system itself at runtime (not just during development):

| Component | Model | Provider | Purpose |
|-----------|-------|----------|---------|
| Transcription | Whisper `base` | OpenAI (open-source, local) | Audio → text |
| Extraction | `gemini-3.5-flash-lite` | Google | Transcript → structured JSON |
| Embeddings | `gemini-embedding-001` | Google | Text → dense vector for search |
