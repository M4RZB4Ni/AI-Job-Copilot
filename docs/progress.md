# Progress Log

## Week 1

- Restructured project into a proper app/ package (api, services, models, core).
- Scaffolded FastAPI app with a working hello-world endpoint.
- Set up virtual environment and requirements.txt.
- Added /analyze POST endpoint with Pydantic request/response models.

## Retrieval evaluation baseline

- Evaluated section-level chunking with the sample documents and the local BAAI/bge-small-en-v1.5 embedding model.
- Hit rate @3: 9/10 (90%); hit rate @1: 5/10 (50%); mean reciprocal rank: 0.70.
- The state-management libraries query missed the expected CV Skills section in the top three results.
- The Rust and embedded firmware query has no expected answer and is reported separately, so it is not included in the 10 scored questions.
- This small evaluation set is a baseline for comparing chunking strategies, not a measure of general search quality.

## Task #32 — section and bullet strategy comparison

- Added CHUNK_STRATEGY=section|bullet (default: section) to chunking, embedding, ingestion, and synchronization scripts.
- Environment and database strings are converted to ChunkStrategy enum members at the boundaries; internal strategy selection uses the enum.
- Bullet chunks retain the document title and last heading in embedded text, and the full parent-section path in the existing database section column. Wrapped lines and nested bullets stay with their parent bullet.
- Standalone Tech sections are skipped by the bullet strategy. This comparison therefore measures splitting plus Tech-section removal, rather than splitting alone.
- Synchronization stores chunk_strategy alongside source_hash. Switching strategies rebuilds unchanged documents; repeating a sync with the same strategy skips them. Schema initialization also works on a fresh database.
- Evaluated both strategies on the same four sample documents, BAAI/bge-small-en-v1.5 model, ten scored questions, and top-three limit:
  - Chunk count: section 21; bullet 78.
  - Hit rate @3: section 9/10 (90%); bullet 9/10 (90%).
  - Hit rate @1: section 5/10 (50%); bullet 9/10 (90%).
  - Mean reciprocal rank within the top three: section 0.70; bullet 0.90.
  - Precision @3 according to the current labels: section 14/30 (47%); bullet 21/30 (70%).
- The state-management libraries question still misses under both strategies. The no-answer Rust query remains informational and is excluded from the metrics.
- The evaluation labels identify parent sections, not individual bullets. A matching parent does not guarantee that a particular bullet answers the question, and multiple bullets from the same section can occupy the top three. Treat the bullet precision as provisional until labels are refined.
- Verified strategy switching in both directions, unchanged-document skipping, evaluation rejection of mismatched strategies, and database writes/search in an isolated test schema. Restored the sample database to section chunks after the comparison.
- Validation: all 16 chunking, synchronization, evaluation-guard, and enum configuration tests passed. Enum serialization was verified with both database write paths in an isolated schema. An earlier broader selected run had 31 passing tests (plus 31 subtests) and eight failures in the unchanged test_application_usage.py, whose analysis tests still patch the removed app.services.llm.client interface.

To reproduce a strategy evaluation in PowerShell from the repository root:

```powershell
$env:DATA_DIR = 'data/sample'
$env:CHUNK_STRATEGY = 'bullet' # Use 'section' for the baseline.
.\venv\Scripts\python.exe -m scripts.sync_documents
.\venv\Scripts\python.exe -m scripts.evaluate_retrieval
```

These environment settings apply to the current terminal. Run synchronization again after switching strategy; evaluation checks both the sample hashes and stored strategy before scoring.

## Document ingestion service refactor

- Moved source hashing, file reading, full ingestion, and incremental synchronization into app/services/document_ingestion.py. Callers provide the data directory and ChunkStrategy explicitly.
- Ingestion returns a chunk count; synchronization returns a SyncResult with the source changes and embedded chunk counts. Services do not print CLI output.
- The ingest and sync scripts now only load configuration, call the service, and display results. Evaluation imports hashing from the application service instead of another script.
- Preserved the empty-ingestion behavior (keep existing rows), per-source synchronization replacements, and removal of sources absent from the selected directory.
- Validation: 24 focused tests passed. Both CLI entry points and the evaluation guard passed against an isolated PostgreSQL schema, including a bullet-to-section switch. The existing searchable collection was not replaced by these checks.
