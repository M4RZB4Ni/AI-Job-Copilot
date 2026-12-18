import argparse
import json

from app.config import BASE_DIR, CHUNK_STRATEGY
from app.core.enums import ChunkStrategy, RetrievalMode
from app.models.chunk import SearchResult
from app.services.embeddings import embed_query
from app.services.vector_service import get_source_hashes, get_source_strategies, search
from app.services.document_ingestion import file_hash
from app.services.retrieval import search_sections

SAMPLE_DIR = BASE_DIR / "data" / "sample"          # "/" joins path parts
QUESTIONS_FILE = BASE_DIR / "eval" / "questions.json"
TOP_K = 3  # a question counts as a HIT if a correct chunk is among the best 3 results

# How a question is described in questions.json:
#   "question"  the text we search for
#   "expected"  the chunks that count as correct answers. Each entry has:
#                 "source"            the file name (must match exactly)
#                 "section_contains"  optional text that must appear in the section
#                                     name. Leave it out to accept ANY section of that file.
#   An empty "expected" list means "there is no good answer". Such a question is not
#   scored. It only shows how high the scores are for irrelevant results.


def is_match(result: SearchResult, expected: dict) -> bool:
    if result.source != expected["source"]:
        return False
    # dict.get(key, default) returns the default when the key is missing (no error).
    # "x in text" is a substring test, and "" is contained in every text,
    # so a missing section_contains accepts every section of the file.
    return expected.get("section_contains", "") in result.section


def check_table_matches_sample() -> None:
    # The questions were written for data/sample. If the table holds other data
    # (your private files), the numbers would be meaningless, so we stop here.
    stored = get_source_hashes()  # {file name: hash} for what is in the table now
    wanted = {path.name: file_hash(path.read_text(encoding="utf-8")) for path in SAMPLE_DIR.glob("*.md")}
    strategies = get_source_strategies()
    if stored != wanted or strategies != {name: {CHUNK_STRATEGY} for name in wanted}:
        # SystemExit(message) prints the message and ends the program with an error code.
        raise SystemExit(
            "The table does not match data/sample and the configured CHUNK_STRATEGY. "
            "Set DATA_DIR=data/sample and CHUNK_STRATEGY to the desired strategy, "
            "then run: python -m scripts.sync_documents"
        )


def main(mode: RetrievalMode = RetrievalMode.CHUNKS) -> None:
    if mode == RetrievalMode.SMALL_TO_BIG and CHUNK_STRATEGY != ChunkStrategy.BULLET:
        raise SystemExit("Small-to-big evaluation requires CHUNK_STRATEGY=bullet and synchronized bullet data.")
    check_table_matches_sample()
    print(f"Chunk strategy: {CHUNK_STRATEGY.value}")
    print(f"Retrieval mode: {mode.value}")
    search_function = search_sections if mode == RetrievalMode.SMALL_TO_BIG else search
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))  # text -> Python list of dicts

    hits = 0
    scored = 0
    top1_hits = 0
    reciprocal_sum = 0.0   # sum of 1/rank over questions: rank 1 -> 1.0, rank 2 -> 0.5, rank 3 -> 0.33, miss -> 0
    correct_slots = 0      # how many returned results were correct
    total_slots = 0        # how many results were returned in total
    for item in questions:
        results = search_function(embed_query(item["question"]), limit=TOP_K)
        if mode == RetrievalMode.SMALL_TO_BIG:
            keys = [(result.source, result.section) for result in results]
            if len(keys) != len(set(keys)):
                raise RuntimeError("Small-to-big retrieval returned duplicate parent sections.")
        expected = item["expected"]

        if not expected:
            print(f"[INFO] {item['question']}")
            if results:
                best = results[0]
                print(f"       no good answer exists. Best score: {best.score:.3f} ({best.source} | {best.section})")
            continue  # skip to the next question

        # flags has one True/False per result: is that result a correct answer?
        # any(...) is True when at least one expected entry matches.
        flags = [any(is_match(result, e) for e in expected) for result in results]
        scored += 1
        # flags.index(True) is the position of the first True (counting from 0), so +1 gives the rank.
        rank = flags.index(True) + 1 if True in flags else None
        if rank is not None:
            hits += 1
            if rank == 1:
                top1_hits += 1
        reciprocal_sum += 1 / rank if rank else 0
        correct_slots += sum(flags)   # sum() of booleans counts the True values
        total_slots += len(flags)

        status = f"HIT at rank {rank}" if rank else "MISS"
        print(f"[{status}] {item['question']}")
        # enumerate(..., start=1) numbers the results 1, 2, 3 instead of 0, 1, 2.
        for position, (result, correct) in enumerate(zip(results, flags), start=1):
            mark = "*" if correct else " "  # * marks a correct answer
            print(f"   {mark} {position}. {result.score:.3f}  {result.source} | {result.section}")

    # :.0% formats 0.7 as "70%".
    print(f"\nHit rate @{TOP_K}: {hits}/{scored} = {hits / scored:.0%}")
    print(f"Hit rate @1: {top1_hits}/{scored} = {top1_hits / scored:.0%}")
    print(f"Mean reciprocal rank: {reciprocal_sum / scored:.2f}")   # 1.0 would mean every first hit was rank 1
    print(f"Precision @{TOP_K}: {correct_slots}/{total_slots} = {correct_slots / total_slots:.0%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate chunk or small-to-big retrieval on sample data.")
    parser.add_argument("--mode", choices=[mode.value for mode in RetrievalMode], default=RetrievalMode.CHUNKS.value)
    main(RetrievalMode(parser.parse_args().mode))
