# Engineering Case Study

## Problem

Semantic search is difficult to review when a result cannot be traced back to the uploaded document and source location. This project keeps retrieval evidence inspectable while supporting common hiring-document formats.

## System Design

1. Validate the uploaded TXT, PDF, or DOCX file and enforce size/page limits.
2. Extract labeled text segments and build deterministic overlapping chunks.
3. Encode chunks with a normalized sentence-transformer embedding.
4. Persist vectors in a local FAISS index and traceability metadata in JSONL.
5. Return ranked evidence with document identity, source label, similarity score, and matched text.

The FAISS index and metadata are loaded together at startup and appended after successful ingestion. Tests replace the embedding model with a deterministic local implementation, so verification does not require network access or a model download.

## Verification

Run from a Python 3.11 virtual environment:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pip_audit -r requirements.txt -r requirements-dev.txt --progress-spinner off
python scripts/generate_synthetic_fixture.py --check
python scripts/check_public_data.py
python -m compileall -q app.py config.py services scripts tests
EVIDENCE_USE_FAKE_EMBEDDINGS=1 python -m pytest -q -W error
```

Seven deterministic tests cover chunk size and overlap, TXT and synthetic-PDF ingest-to-search evidence, bounded upload reads, unsupported uploads, empty documents, and the no-index response. CI runs the same dependency audit, fixture reproducibility, public-data, compilation, and warnings-as-errors checks.

FAISS indexes and metadata records are runtime artifacts and are intentionally excluded from the public tree. Tests create isolated temporary stores, verify matching document/page evidence, and leave no personal or user-provided document data in Git.

## Known Limits

- No authentication, authorization, or tenant-specific index isolation.
- Local FAISS/JSONL persistence is not transactional and is not designed for concurrent writers.
- No deletion, compaction, hosted replication, or production monitoring.
- PDF page attribution is fixture-tested; DOCX heading attribution remains a follow-up.
- Docker build and deployed health checks are not part of CI yet.

## What I Learned

Retrieval quality is only part of a useful search system. Preserving document identity and source labels makes results reviewable, while isolated fake embeddings make the core behavior reproducible. Persisting vectors and metadata separately also exposes the transactional guarantees a production multi-writer design would need.

## Next Evidence

1. Add a synthetic DOCX fixture with heading assertions.
2. Add a temporary-container smoke test.
3. Introduce a storage interface before adding a hosted vector database.
