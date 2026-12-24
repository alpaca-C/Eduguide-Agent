"""Deterministic answer extraction and grading for math evaluation."""

from __future__ import annotations

from src.evaluation.math_eval.answers import (
    extract_prediction,
    grade_answer,
    parse_numeric,
)


class TestExtraction:
    def test_gsm8k_marker(self):
        assert extract_prediction("She has 3 left. #### 42", "gsm8k") == "42"

    def test_math_boxed_fraction(self):
        text = r"所以结果为 \boxed{\frac{1}{2}}。"
        assert extract_prediction(text, "math") == r"\frac{1}{2}"

    def test_chinese_marker(self):
        assert extract_prediction("计算过程略。答案：24 cm", "cmath") == "24 cm"

    def test_bare_gold_is_not_mangled(self):
        assert extract_prediction("4", "aime") == "4"

    def test_marker_strips_trailing_punctuation(self):
        assert extract_prediction("最终答案：8。", "") == "8"


class TestNumeric:
    def test_plain_integer(self):
        assert parse_numeric("42") == 42.0

    def test_fraction(self):
        assert parse_numeric(r"\frac{1}{2}") == 0.5

    def test_percentage(self):
        assert parse_numeric("50%") == 0.5

    def test_ambiguous_coordinates_return_none(self):
        assert parse_numeric("(1, 2)") is None

    def test_unit_bearing_number(self):
        assert parse_numeric("24 cm") == 24.0

    def test_bold_number(self):
        assert parse_numeric("**13 年**") == 13.0

    def test_unbraced_fraction(self):
        assert parse_numeric(r"\frac12") == 0.5
        assert parse_numeric(r"\frac 59") == 5 / 9
        assert parse_numeric(r"\frac43") == 4 / 3

    def test_mixed_number(self):
        assert parse_numeric(r"137\frac{1}{2}") == 137.5
        assert parse_numeric(r"1\frac45") == 1.8
        assert parse_numeric("1 4/5") == 1.8

    def test_base_notation(self):
        assert parse_numeric("4343_6") == 999.0
        assert parse_numeric("999_{10}") == 999.0


class TestGrading:
    def test_gsm8k_numeric(self):
        result = grade_answer("答案是 8", "#### 8", "gsm8k")
        assert result.correct
        assert result.method in {"exact", "numeric"}

    def test_decimal_equals_fraction(self):
        result = grade_answer("0.5", r"\boxed{\frac{1}{2}}", "math")
        assert result.correct
        assert result.method in {"numeric", "symbolic"}

    def test_algebraic_equivalence(self):
        result = grade_answer(r"(x+1)^2", r"x^2 + 2x + 1", "math")
        assert result.correct
        assert result.method == "symbolic"

    def test_sqrt_without_braces(self):
        result = grade_answer(r"\frac{\sqrt3}{3}", r"\frac{\sqrt{3}}{3}", "math")
        assert result.correct
        assert result.method in {"exact", "symbolic", "numeric"}

    def test_boxed_equation_rhs(self):
        pred = r"\boxed{\sum_{j=1}^\infty \frac{1}{(j+k)^3}=p-q}"
        result = grade_answer(pred, "p - q", "math")
        assert result.correct
        assert result.method == "equation_rhs"

    def test_equation_rhs_is_not_any_occurrence(self):
        assert grade_answer("2+2=5", "4", "gsm8k").correct is False

    def test_multiple_answers_require_all(self):
        assert grade_answer("2", "2, 3", "math").correct is False
        # Solution sets are unordered: "2, 3" and "3, 2" are the same set.
        assert grade_answer("2, 3", "3, 2", "math").correct is True
        assert grade_answer("3, 2", "2, 3", "math").correct is True
        assert grade_answer("2, 4", "2, 3", "math").correct is False

    def test_verbose_final_sentence_uses_last_number(self):
        text = "剩余 9 个，每个 2 美元，所以收入为 9 * 2 = 18 美元。"
        result = grade_answer(text, "18", "gsm8k")
        assert result.correct
        assert result.method in {"numeric_final", "equation_rhs"}

    def test_marker_uses_first_number_after_marker(self):
        text = "最终答案：需要 160 分钟，也就是 2 小时 40 分钟。"
        result = grade_answer(text, "160", "gsm8k")
        assert result.correct
        assert result.method == "numeric_final"

    def test_comma_thousands_are_one_number(self):
        text = "成本 130,000，售价 200,000，所以利润为 70,000 美元。"
        result = grade_answer(text, "70000", "gsm8k")
        assert result.correct
        assert result.method == "numeric_final"

    def test_answer_word_beats_trailing_distractor(self):
        text = "总量应满足 2<总量<4，答案 3 合理。常见错误是误答成 1。"
        result = grade_answer(text, "3", "gsm8k")
        assert result.correct
        assert result.method == "numeric_final"

    def test_restatement_after_comma_uses_primary_value(self):
        text = "所以，下载这个文件总共需要 **160 分钟**，即 **2 小时 40 分钟**。"
        result = grade_answer(text, "160", "gsm8k")
        assert result.correct
        assert result.method == "numeric_final"

    def test_prose_restatement_does_not_drop_the_answer(self):
        text = (
            "价值增加 150%，即修缮后的价值是原价的 250%。"
            "利润 = 80,000 × 250% - 130,000 = 70,000 美元。"
        )
        result = grade_answer(text, "70000", "gsm8k")
        assert result.correct
        assert result.method in {"numeric_final", "equation_rhs"}

    def test_parenthetical_unit_restatement(self):
        result = grade_answer("160分钟（2小时40分钟）", "160", "gsm8k")
        assert result.correct
        assert result.method == "numeric_final"

    def test_trailing_formula_parenthetical_is_not_stripped(self):
        text = (
            "因此 \\(m=1,n=115\\)，且 \\(m+n=116\\)。\n\n"
            "各子问题结论一致，无矛盾；所有必要步骤均已解决。"
        )
        result = grade_answer(text, "116", "aime")
        assert result.correct
        assert result.method == "numeric_final"

    def test_equals_unit_restatement(self):
        result = grade_answer("160 分钟=2 小时 40 分钟", "160", "gsm8k")
        assert result.correct
        assert result.method == "numeric_final"

    def test_computation_step_is_not_a_unit_restatement(self):
        text = (
            "蜡烛的融化速率为 2 厘米/小时。从 1:00 PM 到 5:00 PM 经过的时间为 "
            "5-1=4 小时。因此蜡烛总共缩短的长度为 2 厘米/小时*4 小时=8 厘米。"
            "所以，蜡烛会缩短 **8 厘米**。"
        )
        result = grade_answer(text, "8", "gsm8k")
        assert result.correct
        assert result.method == "numeric_final"

    def test_marker_sentence_uses_last_number_of_first_sentence(self):
        result = grade_answer("答案：4 小时结束时，John 离家 45 英里。", "45", "gsm8k")
        assert result.correct
        assert result.method == "numeric_final"

    def test_boxed_answer_before_verification_is_not_replaced(self):
        text = (
            "1. 正常工资：工资率为 $10，因此前 40 小时的工资为 400 美元。\n"
            "2. 加班工资：5 小时，每小时 12 美元，因此为 60 美元。\n"
            "因此，总收入为\n"
            "\\[\\boxed{\\$460}\\]\n\n"
            "各子问题结论一致，没有矛盾。"
        )
        result = grade_answer(text, "460", "gsm8k")
        assert result.correct
        assert result.method in {"numeric", "numeric_final"}

    def test_trailing_note_with_distractor_is_ignored(self):
        text = (
            "因此，最后一餐还需要 20 杯。\n\n"
            "说明：子问题记录中曾出现每只鸡每天 2 杯的假设，"
            "但最终计算应使用 60 杯，而不是 40 杯。"
        )
        result = grade_answer(text, "20", "gsm8k")
        assert result.correct
        assert result.method == "numeric_final"

    def test_answer_after_verification_block_is_still_used(self):
        text = (
            "验证：第 12 年时累计利润为 0；第 13 年时为 7.5。\n\n"
            "因此，需要 **13 年** 才开始真正赚钱（前 12 年用于回本）。"
        )
        result = grade_answer(text, "13", "gsm8k")
        assert result.correct
        assert result.method == "numeric_final"

    def test_verification_paragraph_after_answer_is_ignored(self):
        text = (
            "所以，Wendi 在最后一餐还需要给鸡群 **20 杯饲料**。\n\n"
            "验算：若最后一餐给出 20 杯，则 15+25+20=60 杯，\n"
            "与全天总需求 60 杯相等，因此答案自洽。各子问题结论一致，无矛盾。"
        )
        result = grade_answer(text, "20", "gsm8k")
        assert result.correct
        assert result.method == "numeric_final"

    def test_skips_trailing_verification_line(self):
        text = "因此 John 离家 45 英里。\n\n各子问题结论一致，所有必要步骤均已解决"
        result = grade_answer(text, "45", "gsm8k")
        assert result.correct
        assert result.method in {"numeric", "numeric_final"}

    def test_extra_set_answer_is_not_forgiven(self):
        assert grade_answer("2, 4", "2", "gsm8k").correct is False

    def test_scibench_approx_with_unit_conversion(self):
        text = r"35.64\ \text{AU}\approx 3.31\times10^9\ \text{miles}"
        result = grade_answer(text, "35.64", "scibench")
        assert result.correct
        assert result.method == "numeric_approx"

    def test_scibench_rounded_physics_value(self):
        assert grade_answer(
            r"\sqrt{493}\approx 22.2\ \mathrm{mi/h}", "22.2036033112", "scibench",
        ).correct
        assert grade_answer(
            r"W\approx1.84\times10^3\ \mathrm{ft\cdot lb}",
            "1838.50666349", "scibench",
        ).correct
        assert grade_answer(
            r"2400\cos40^\circ\approx1839", "1838.50666349", "scibench",
        ).correct

    def test_scibench_approx_does_not_use_arbitrary_intermediate(self):
        assert grade_answer(
            "We added 5 and 5 to get 10.", "5", "scibench",
        ).correct is False

    def test_scibench_exact_radical_answer(self):
        result = grade_answer(r"\(\sqrt{493}\ \text{mi/h}\)", "22.2036033112", "scibench")
        assert result.correct
        assert result.method == "numeric_approx"

    def test_scibench_exact_pi_answer(self):
        assert grade_answer(
            r"1800\pi\ \mathrm{ft}^3", "5654.86677646", "scibench",
        ).correct
        assert grade_answer(
            r"1248\pi", "3920.70763168", "scibench",
        ).correct

    def test_scibench_exact_fraction_answer(self):
        assert grade_answer(
            r"\frac{1}{17}\Omega", "0.05882352941", "scibench",
        ).correct

    def test_scibench_finite_binomial_sum(self):
        # The question asks for the sum itself; the gold stores its value.
        text = r"\[\sum_{k=27}^{50}\binom{50}{k}\left(\frac12\right)^{50}.\]"
        result = grade_answer(text, "0.3359", "scibench")
        assert result.correct
        assert result.method == "numeric_approx"

    def test_scibench_percent_final_answer(self):
        # 62.5% is the same as 0.625; a trailing interpretation line must not
        # hide the display equation above it.
        text = (
            "所以概率为\n\\[\nP(52.761\\le \\bar X\\le 54.453)\\approx 0.625\n\\]\n\n"
            "该结果提示样本均值落在 [52.761, 54.453] 内的概率约为 62.5%。"
        )
        result = grade_answer(text, "0.6247", "scibench")
        assert result.correct
        assert result.method == "numeric_approx"

    def test_scibench_unit_selects_the_asked_quantity(self):
        # The answer also computes the direction (7.8 degrees), but the
        # question asked for a speed in mi/h.
        text = (
            "所以速度大小约为 \\(22.2\\ \\mathrm{mi/h}\\)，"
            "方向为南偏西 \\(7.8^\\circ\\)。"
        )
        result = grade_answer(text, "22.2036033112", "scibench", unit=r"$\mathrm{mi}/\mathrm{h}$")
        assert result.correct
        assert result.method == "numeric_approx"

    def test_scibench_unit_disambiguates_restatement(self):
        # 10.8 cm and 0.108 m are the same length, but the gold unit is cm.
        text = "因此拉伸 \\(10.8\\,\\mathrm{cm}\\)（即 \\(0.108\\,\\mathrm{m}\\)）。"
        result = grade_answer(text, "10.8", "scibench", unit=r"$\mathrm{cm}$")
        assert result.correct
        assert result.method == "numeric_approx"

    def test_scibench_euler_e_expression(self):
        # A lower-case e in a final expression is Euler's number, not a
        # free variable; a genuinely symbolic expression is still rejected.
        assert grade_answer(r"3e^{1/2}", "4.946", "scibench").correct
        assert grade_answer(r"3\sqrt{e}", "4.946", "scibench").correct
        assert grade_answer(r"x+e", "4.946", "scibench").correct is False

    def test_scibench_scientific_notation_is_one_value(self):
        # 1.19e-4 must not match a gold of 1.19 by its mantissa.
        assert grade_answer(
            r"\(1.19\times 10^{-4}\ \mathrm{cm^3/s}\)", "0.000119", "scibench",
        ).correct
        assert grade_answer(
            r"\(1.19\times 10^{-4}\ \mathrm{cm^3/s}\)", "1.19", "scibench",
        ).correct is False

    def test_scibench_one_significant_figure_gold(self):
        assert grade_answer(
            r"\(6.99\times10^7\ \mathrm{km}\)", "70000000", "scibench",
        ).correct

    def test_scibench_first_approx_beats_unit_conversion(self):
        text = (
            "所以距离约为 \\(35.64\\,\\mathrm{AU}\\)，约 \\(35.6373\\times93\\) "
            "百万英里，约 33.15 亿英里。"
        )
        result = grade_answer(text, "35.64", "scibench")
        assert result.correct
        assert result.method == "numeric_approx"

    def test_scibench_note_block_is_skipped(self):
        text = (
            "因此结果为\n\\[\nr_{\\max}=35.6373\\,\\mathrm{AU}\n\\]\n"
            "约为 \\(35.64\\,\\mathrm{AU}\\)。\n\n"
            "补充：近日点距离为 0.5427 AU。"
        )
        result = grade_answer(text, "35.64", "scibench")
        assert result.correct

    def test_display_delimiter_line_is_not_the_answer(self):
        text = "因此原式\n\\[\n998+\\frac12=\\frac{1997}{2}.\n\\]"
        result = grade_answer(text, r"\frac{1997}{2}", "math")
        assert result.correct
        assert result.method == "numeric_final"

    def test_trailing_fraction_in_equation(self):
        text = "Therefore the limit is\n\\[\ny=\\frac{4}{3}\n\\]"
        result = grade_answer(text, r"\frac43", "math")
        assert result.correct

    def test_common_errors_note_is_ignored(self):
        text = (
            "所以两者的差为\n\\[\n\\sqrt{64}-\\sqrt[3]{64}=8-4=4\n\\]\n\n"
            "常见错误包括：把平方根误写成 8，或忽略只取非负值这一规定。"
        )
        result = grade_answer(text, "4", "math")
        assert result.correct
        assert result.method == "numeric_final"

    def test_inline_verification_does_not_replace_answer(self):
        text = (
            "所以价格为 2500 元时有 9 个顾客。检验：1500*15=22500，"
            "2500*9=22500，二者相等。"
        )
        result = grade_answer(text, "9", "math")
        assert result.correct
        assert result.method == "numeric_final"

    def test_verdict_after_answer_is_not_a_marker(self):
        text = "代入得 y=22500/2500=9。检验无误，所以答案正确。"
        result = grade_answer(text, "9", "math")
        assert result.correct
        assert result.method in {"numeric_final", "equation_rhs"}

    def test_answer_fraction_followed_by_explanation(self):
        text = "所以水平渐近线为 \\(y=\\frac{4}{3}\\)。低次项可忽略，不影响结果。"
        result = grade_answer(text, r"\frac43", "math")
        assert result.correct
        assert result.method in {"numeric_final", "equation_rhs"}

    def test_bold_answer_before_unit_number(self):
        # The answer is the first number in the bolded conclusion; the last
        # number in the sentence is the unit ("1 只 squig"), not the answer.
        text = "因此，**3 棵 treeks 的重量等于 1 只 squig 的重量**。"
        result = grade_answer(text, "3", "math")
        assert result.correct
        assert result.method == "numeric_final"

    def test_inline_math_at_end_is_not_a_parenthetical_tail(self):
        text = "所以，64 的平方根与 64 的立方根之差是 \\(4\\)。"
        result = grade_answer(text, "4", "math")
        assert result.correct
        assert result.method == "numeric_final"

    def test_bold_answer_before_trailing_price(self):
        text = "因此，在 Daniel 的商店，他需要 **9 个人可** 来买标价为 $2500 的电视机。"
        result = grade_answer(text, "9", "math")
        assert result.correct
        assert result.method == "numeric_final"

    def test_boxed_fraction_with_approximate_percent(self):
        text = (
            "因此，恰好 4 次命中的概率为：\n"
            "\\[\n\\boxed{\\frac{2240}{78125}\\approx 2.8672\\%}\n\\]"
        )
        result = grade_answer(text, r"\frac{448}{15625}", "math")
        assert result.correct
        assert result.method in {"numeric", "symbolic"}

    def test_equation_in_prose_final_line(self):
        text = (
            "所以 \\((x,y)\\cdot(2,1)=2x+y=0\\)，即 \\(y=-2x\\)，"
            "写成斜截式为 \\(y=-2x+0\\)。"
        )
        result = grade_answer(text, "y = -2x", "math")
        assert result.correct
        assert result.method == "symbolic"

    def test_base_notation_in_derivation(self):
        text = "因此\n\\[\n999_{10}=4343_6\n\\]\n\n验证：\\(864+108+24+3=999\\)。"
        result = grade_answer(text, "4343_6", "math")
        assert result.correct

    def test_pm_gold_matches_the_two_explicit_values(self):
        result = grade_answer(
            r"3-2\sqrt2,\ 3+2\sqrt2", r"3 \pm 2\sqrt{2}", "math",
        )
        assert result.correct
        assert result.method == "symbolic"

    def test_pm_gold_rejects_extra_values(self):
        result = grade_answer(
            r"-3-2\sqrt2,\ 3-2\sqrt2,\ 3+2\sqrt2,\ -3+2\sqrt2",
            r"3 \pm 2\sqrt{2}",
            "math",
        )
        assert result.correct is False

    def test_matrix_entries_are_compared_individually(self):
        pred = r"\begin{pmatrix}\frac15\\[2pt]-\frac{18}{5}\end{pmatrix}"
        gold = r"\begin{pmatrix} 1/5 \\ -18/5 \end{pmatrix}"
        result = grade_answer(pred, gold, "math")
        assert result.correct
        assert result.method == "matrix"

    def test_symbolic_answer_with_cjk_unit(self):
        assert grade_answer(r"\sqrt{5} 米", r"\sqrt{5}", "math").correct
        # A prose lead-in leaves a full-width comma after CJK stripping.
        assert grade_answer(
            r"因此，水箱的半径为 \(\sqrt{5}\) 米", r"\sqrt{5}", "math",
        ).correct

    def test_word_answer_in_prose(self):
        text = "因此，平均速度最大的学生是 **Evelyn**。各子问题结论一致。"
        result = grade_answer(text, r"\text{Evelyn}", "math")
        assert result.correct
        assert result.method == "text"

    def test_word_answer_needs_a_word_boundary(self):
        assert grade_answer("category", "cat", "math").correct is False
        assert grade_answer("the cat sat", "cat", "math").correct is True

    def test_wrong_answer(self):
        result = grade_answer("7", "8", "gsm8k")
        assert result.correct is False

    def test_empty_prediction(self):
        result = grade_answer("", "8", "gsm8k")
        assert result.correct is False
        assert result.method == "none"
