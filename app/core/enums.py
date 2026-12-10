from enum import Enum

class ProviderName(Enum):
    ANTHROPIC = "anthropic"
    OPENAI = "openai"


class ChunkStrategy(Enum):
    SECTION = "section"
    BULLET = "bullet"
