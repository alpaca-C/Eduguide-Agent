# Extractor — loaded from extractor.md via _load_sections
from ._loader import _load_sections

_sections = _load_sections("extractor.md")
EXTRACTOR_SYSTEM_PROMPT = _sections["EXTRACTOR_SYSTEM_PROMPT"]
