# QA Agent Prompts — per-sub-agent prompt templates

from .router import SYSTEM_PROMPT, ROUTER_PROMPT
from .solver import SYNTHESIS_PROMPT

__all__ = [
    "SYSTEM_PROMPT", "ROUTER_PROMPT",
    "SYNTHESIS_PROMPT",
]
