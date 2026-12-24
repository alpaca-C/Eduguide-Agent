# Unit tests for document element dataclasses (multi-modal primitives)

from __future__ import annotations

from src.documents.elements import (
    TextElement,
    ImageElement,
    TableElement,
    FormulaElement,
)


class TestTextElement:
    def test_defaults(self):
        el = TextElement("hello world")
        assert el.text == "hello world"
        assert el.element_type == "text"
        assert el.metadata == {}

    def test_metadata(self):
        el = TextElement("text", metadata={"page": 5})
        assert el.metadata["page"] == 5


class TestImageElement:
    def test_defaults(self):
        el = ImageElement()
        assert el.image_path == ""
        assert el.caption == ""
        assert el.element_type == "image"
        assert el.metadata == {}

    def test_with_caption(self):
        el = ImageElement(image_path="/tmp/fig1.png", caption="Figure 1: Architecture")
        assert el.image_path == "/tmp/fig1.png"
        assert el.caption == "Figure 1: Architecture"


class TestTableElement:
    def test_defaults(self):
        el = TableElement()
        assert el.markdown == ""
        assert el.caption == ""
        assert el.element_type == "table"

    def test_with_markdown(self):
        el = TableElement(
            markdown="| A | B |\n|---|---|\n| 1 | 2 |",
            caption="Table 1: Test Data",
        )
        assert "| A | B |" in el.markdown
        assert el.caption == "Table 1: Test Data"


class TestFormulaElement:
    def test_inline_formula(self):
        el = FormulaElement(latex=r"E=mc^2")
        assert el.latex == r"E=mc^2"
        assert el.display is False
        assert el.element_type == "formula"

    def test_display_formula(self):
        el = FormulaElement(latex=r"\nabla \cdot \mathbf{E}", display=True)
        assert el.display is True
        assert el.latex == r"\nabla \cdot \mathbf{E}"
