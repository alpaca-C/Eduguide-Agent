# Chapterizer — loaded from chapterizer.md
from ._loader import _load_sections

_sections = _load_sections("chapterizer.md")
CHAPTER_DETECTOR_PROMPT = _sections["CHAPTER_DETECTOR_PROMPT"]
CHAPTER_REVIEWER_PROMPT = _sections["CHAPTER_REVIEWER_PROMPT"]
