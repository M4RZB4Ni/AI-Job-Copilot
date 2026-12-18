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

## Task #33 — small-to-big retrieval

- Each chunk now stores the full parent section in section_text, alongside the unchanged text used for embedding. Sync rebuilds legacy sources missing this context even when their content hashes and strategies are unchanged.
- Added an application retrieval service that searches ten candidate chunks, groups by (source, section), and returns up to the requested number of unique sections. Each score is the best matched chunk score; matched pieces remain ordered by score. A concentrated candidate pool can yield fewer sections than requested.
- POST /search now uses grouped retrieval. Existing text remains the highest-scoring matching chunk; the additive section_text field contains full parent context, and matched_bullets includes each matched piece's text, score, and chunk_index. With section-strategy data, a matched piece is a whole section; use bullet-strategy data for the small-to-big experiment.
- Kept raw vector search and the default evaluation mode available for baseline comparison. Added --mode small-to-big, which requires synchronized bullet data and checks every query for duplicate parent sections.
- Re-ran all three variants in an isolated PostgreSQL schema with the same sample documents, embedding model, questions, and final top-three limit:
  - Hit rate @3: section 9/10 (90%); bullet 9/10 (90%); small-to-big 9/10 (90%).
  - Hit rate @1: section 5/10 (50%); bullet 9/10 (90%); small-to-big 9/10 (90%).
  - Mean reciprocal rank: section 0.70; bullet 0.90; small-to-big 0.90.
  - Precision @3 under current labels: section 14/30 (47%); bullet 21/30 (70%); small-to-big 15/30 (50%).
- Grouped results contained no duplicate (source, section) pairs. The state-management question still missed. Grouping replaces repeated bullets with other sections, so bullet precision and unique-section precision describe different result units; these measurements do not establish whether extra context improves generation.
- Validation: 34 focused unit/API tests and two isolated PostgreSQL integration tests passed. Coverage includes grouping, cross-source headings, best scores, API response fields, candidate limits, missing parent context, and legacy-table migration followed by sync. Upgraded the four local sample sources with parent context while preserving the section strategy.

To evaluate the small-to-big variant in PowerShell:

```powershell
$env:DATA_DIR = 'data/sample'
$env:CHUNK_STRATEGY = 'bullet'
.\venv\Scripts\python.exe -m scripts.sync_documents
.\venv\Scripts\python.exe -m scripts.evaluate_retrieval --mode small-to-big
```

Use --mode chunks on the same bullet data to reproduce raw bullet retrieval. For the original section baseline, switch CHUNK_STRATEGY to section and run sync before evaluating in chunks mode. Changing the selected directory reconciles the collection to that directory.

## Task #13 — retrieval-backed job analysis

- POST /analyze now embeds the posting and retrieves up to three unique parent sections before calling the configured LLM provider. Blocking embedding and database retrieval run in a worker thread.
- The prompt includes the original posting plus each section's source, path, and stored parent text. Each section is capped at 4,000 characters with an explicit truncation flag. Job postings and retrieved documents are identified as untrusted input data.
- Preserved role, seniority, key_requirements, and red_flags. Added matching_experience (requirement/experience pairs), tailored_suggestions, and gaps (insufficient retrieved evidence, rather than assertions that a skill is absent). The Pydantic response model also defines the provider's JSON schema.
- Empty retrieval permits posting analysis but requires empty experience/suggestion lists. Retrieval failures stop before a provider call. Billable responses are logged before schema validation or rejection of unsupported no-context suggestions.
- Updated the old usage tests for the provider abstraction and fixed blank provider error messages to use their SDK fallback. Manual HTTP/provider smoke scripts now run only when invoked directly, so pytest collection cannot trigger their calls.
- Validation: the full test suite passed 72 tests plus 61 subtests, with six database tests skipped by default. All three retrieval/database integration tests then passed separately in isolated PostgreSQL schemas. The new integration case uses real cached embeddings and sample documents with a fake LLM provider and fake usage logger; it verifies that the sportsbook payment evidence reaches the prompt and the analysis returns experience-specific suggestions.
- No paid LLM calls were made. Live-provider output quality remains unverified. Prompt instructions do not guarantee faithful output; per-suggestion citations and source validation remain task #14. A single posting embedding is used for retrieval, and evidence outside the selected sections or truncated excerpts may be missed.
