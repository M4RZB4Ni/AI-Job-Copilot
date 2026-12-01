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
