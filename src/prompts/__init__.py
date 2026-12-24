"""Prompt templates for all agents — centralized for easy tuning."""

from .qa import SYSTEM_PROMPT, ROUTER_PROMPT, SYNTHESIS_PROMPT
from .extractor import EXTRACTOR_SYSTEM_PROMPT
from .chapterizer import CHAPTER_DETECTOR_PROMPT, CHAPTER_REVIEWER_PROMPT

__all__ = [
    "SYSTEM_PROMPT", "ROUTER_PROMPT",
    "SYNTHESIS_PROMPT",
    "EXTRACTOR_SYSTEM_PROMPT",
    "CHAPTER_DETECTOR_PROMPT", "CHAPTER_REVIEWER_PROMPT",
]
