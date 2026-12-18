from enum import Enum

class ProviderName(Enum):
    ANTHROPIC = "anthropic"
    OPENAI = "openai"


class ChunkStrategy(Enum):
    SECTION = "section"
    BULLET = "bullet"


class RetrievalMode(Enum):
    CHUNKS = "chunks"
    SMALL_TO_BIG = "small-to-big"
