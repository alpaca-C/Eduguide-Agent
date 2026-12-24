# Document Element Types — multi-modal content primitives
#
# Four element types + a union alias. Each element carries an `element_type`
# discriminant string so consumers can switch without isinstance() chains.
#
# Adding a new element type requires:
#   1. Define the dataclass below with element_type = "..."
#   2. Add it to the DocumentElement union
#   That's it — no other changes needed.

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TextElement:
    """Plain text block — the default element type."""
    text: str
    element_type: str = "text"
    metadata: dict = field(default_factory=dict)


@dataclass
class ImageElement:
    """Figure, chart, photo, or diagram.

    image_path can be a file path or base64 data URL.
    caption is the VLM-generated or document-embedded description.
    """
    image_path: str = ""          # file path or base64 data URL
    caption: str = ""             # VLM-generated description
    element_type: str = "image"
    metadata: dict = field(default_factory=dict)


@dataclass
class TableElement:
    """Structured table.

    markdown uses pipe-table format because downstream consumers
    (LLM prompts, Markdown renderer) already speak markdown.
    """
    markdown: str = ""            # pipe-format markdown table
    caption: str = ""             # table caption / title
    element_type: str = "table"
    metadata: dict = field(default_factory=dict)


@dataclass
class FormulaElement:
    """Mathematical formula in LaTeX.

    display=True → block formula $$...$$
    display=False → inline formula $...$
    """
    latex: str                    # LaTeX source (e.g. r"\nabla \cdot \mathbf{E}")
    display: bool = False         # True=block ($$), False=inline ($)
    element_type: str = "formula"
    metadata: dict = field(default_factory=dict)


# Union type for type annotations (evaluated as string at runtime
# thanks to `from __future__ import annotations`).
DocumentElement = TextElement | ImageElement | TableElement | FormulaElement
