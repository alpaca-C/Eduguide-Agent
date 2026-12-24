# DOCX tables and Word equations (OMML) are imported as structured elements.

from __future__ import annotations

from docx import Document as DocxDocument
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

from src.api.router_knowledge import _build_segments, _elements_for_text
from src.documents.chunker import chunk_document
from src.documents.parser import parse_document


def _append_omml(paragraph, inner: str):
    xml = f"<m:oMath {nsdecls('m', 'w')}>{inner}</m:oMath>"
    paragraph._p.append(parse_xml(xml))


def _append_display_omml(paragraph, inner: str):
    xml = (
        f"<m:oMathPara {nsdecls('m', 'w')}>"
        f"<m:oMath>{inner}</m:oMath>"
        f"</m:oMathPara>"
    )
    paragraph._p.append(parse_xml(xml))


def _fraction(num: str, den: str) -> str:
    return (
        "<m:f><m:num><m:r><m:t>" + num + "</m:t></m:r></m:num>"
        "<m:den><m:r><m:t>" + den + "</m:t></m:r></m:den></m:f>"
    )


def _script(base: str, sup: str) -> str:
    return (
        "<m:sSup><m:e><m:r><m:t>" + base + "</m:t></m:r></m:e>"
        "<m:sup><m:r><m:t>" + sup + "</m:t></m:r></m:sup></m:sSup>"
    )


def test_docx_table_is_extracted_with_caption_and_markdown(tmp_path):
    doc = DocxDocument()
    doc.add_paragraph("第一章 绪论", style="Heading 1")
    doc.add_paragraph("本章介绍实验设置。")
    doc.add_paragraph("表 1-1 实验参数")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "参数"
    table.cell(0, 1).text = "取值"
    table.cell(1, 0).text = "学习率"
    table.cell(1, 1).text = "0.01"

    path = tmp_path / "table.docx"
    doc.save(path)

    parsed = parse_document(path)
    tables = [el for el in parsed.elements if el.element_type == "table"]

    assert len(tables) == 1
    element = tables[0]
    assert element.caption == "表 1-1 实验参数"
    assert "| 参数 | 取值 |" in element.markdown
    assert "| 学习率 | 0.01 |" in element.markdown
    assert element.metadata["rows"] == 2
    assert element.metadata["cols"] == 2
    assert element.metadata["table_index"] == 0
    assert isinstance(element.metadata["offset"], int)
    # Table text belongs to the table chunk, not the surrounding prose.
    assert "学习率" not in parsed.content
    assert parsed.metadata["tables_extracted"] == 1


def test_docx_tables_are_assigned_to_their_chapter(tmp_path):
    doc = DocxDocument()
    doc.add_paragraph("第一章 绪论", style="Heading 1")
    doc.add_paragraph("第一章正文。")
    doc.add_paragraph("表 1-1 第一章参数")
    t1 = doc.add_table(rows=2, cols=1)
    t1.cell(0, 0).text = "第一章表头"
    t1.cell(1, 0).text = "第一章数据"
    doc.add_paragraph("第二章 方法", style="Heading 1")
    doc.add_paragraph("第二章正文。")
    doc.add_paragraph("表 2-1 第二章参数")
    t2 = doc.add_table(rows=2, cols=1)
    t2.cell(0, 0).text = "第二章表头"
    t2.cell(1, 0).text = "第二章数据"

    path = tmp_path / "table_chapters.docx"
    doc.save(path)
    parsed = parse_document(path)

    segments = _build_segments(parsed, [
        {"title": "第一章 绪论", "start_marker": "第一章 绪论"},
        {"title": "第二章 方法", "start_marker": "第二章 方法"},
    ])
    first = _elements_for_text(parsed, segments["第一章绪论"])
    second = _elements_for_text(parsed, segments["第二章方法"])

    assert [el.caption for el in first if el.element_type == "table"] == [
        "表 1-1 第一章参数",
    ]
    assert [el.caption for el in second if el.element_type == "table"] == [
        "表 2-1 第二章参数",
    ]


def test_docx_formulas_are_converted_to_latex(tmp_path):
    doc = DocxDocument()
    doc.add_paragraph("第一章 公式", style="Heading 1")
    inline = doc.add_paragraph("行内公式：")
    _append_omml(inline, _fraction("a+b", "c"))

    display = doc.add_paragraph()
    _append_display_omml(display, _script("x", "2"))

    delimiter = doc.add_paragraph()
    _append_omml(
        delimiter,
        "<m:r><m:t>p</m:t></m:r>"
        "<m:d>"
        "<m:e><m:r><m:t>c</m:t></m:r></m:e>"
        "<m:e><m:r><m:t>x</m:t></m:r></m:e>"
        "</m:d>",
    )

    path = tmp_path / "formulas.docx"
    doc.save(path)
    parsed = parse_document(path)
    formulas = [el for el in parsed.elements if el.element_type == "formula"]

    assert len(formulas) == 3
    assert formulas[0].display is False
    assert formulas[0].latex == r"\frac{a+b}{c}"
    assert formulas[1].display is True
    assert formulas[1].latex == "x^{2}"
    assert r"\left(c | x\right)" in formulas[2].latex
    assert parsed.metadata["formulas_extracted"] == 3

    chunks = chunk_document(parsed, chapter_title="第一章 公式")
    formula_chunks = [c for c in chunks if c.element_type == "formula"]
    assert len(formula_chunks) == 3
    assert formula_chunks[0].text == r"$\frac{a+b}{c}$"
    assert formula_chunks[1].text == "$$x^{2}$$"
    assert formula_chunks[1].metadata["display"] is True


def test_formulas_are_assigned_to_their_chapter(tmp_path):
    doc = DocxDocument()
    doc.add_paragraph("第一章 绪论", style="Heading 1")
    doc.add_paragraph("第一章正文。")
    first_math = doc.add_paragraph()
    _append_omml(first_math, _fraction("1", "2"))
    doc.add_paragraph("第二章 方法", style="Heading 1")
    doc.add_paragraph("第二章正文。")
    second_math = doc.add_paragraph()
    _append_omml(second_math, _fraction("3", "4"))

    path = tmp_path / "formula_chapters.docx"
    doc.save(path)
    parsed = parse_document(path)

    segments = _build_segments(parsed, [
        {"title": "第一章 绪论", "start_marker": "第一章 绪论"},
        {"title": "第二章 方法", "start_marker": "第二章 方法"},
    ])
    first = _elements_for_text(parsed, segments["第一章绪论"])
    second = _elements_for_text(parsed, segments["第二章方法"])

    assert [el.latex for el in first if el.element_type == "formula"] == [
        r"\frac{1}{2}",
    ]
    assert [el.latex for el in second if el.element_type == "formula"] == [
        r"\frac{3}{4}",
    ]


def test_formula_inside_table_cell_is_extracted(tmp_path):
    doc = DocxDocument()
    doc.add_paragraph("第一章 绪论", style="Heading 1")
    doc.add_paragraph("第一章正文。")
    table = doc.add_table(rows=1, cols=1)
    _append_omml(table.cell(0, 0).paragraphs[0], _fraction("5", "6"))

    path = tmp_path / "table_formula.docx"
    doc.save(path)
    parsed = parse_document(path)

    formulas = [el for el in parsed.elements if el.element_type == "formula"]
    assert [el.latex for el in formulas] == [r"\frac{5}{6}"]
    assert isinstance(formulas[0].metadata["offset"], int)


def test_table_only_docx_is_not_rejected(tmp_path):
    doc = DocxDocument()
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "名称"
    table.cell(0, 1).text = "值"
    table.cell(1, 0).text = "阈值"
    table.cell(1, 1).text = "0.5"

    path = tmp_path / "table_only.docx"
    doc.save(path)
    parsed = parse_document(path)

    assert parsed.content == ""
    assert [el.element_type for el in parsed.elements] == ["table"]
    assert "阈值" in parsed.elements[0].markdown
