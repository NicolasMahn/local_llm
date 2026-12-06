"""The exact-answer check must judge the answer, not how the model dresses it."""

from benchmarks.exact_answers import KINDS, grade, questions


def test_a_right_answer_counts_with_emphasis_or_shown_work():
    # Qwen4 bolds its results and often shows the calculation first (2026-12-06);
    # read literally, every one of its letter counts was marked wrong.
    assert grade("count", "4", "**4**")
    assert grade("add", "-8144", "14647 + 40063 = 54710\n\n54710 - 62854 = **-8144**")
    assert grade("add", "117467", "97244 + 23771 = 121015\n\n121015 - 3548 = 117,467.")
    assert grade("sort", "101, 2050, 9000", "[101, 2050, 9000]")
    assert grade("reverse", "cedar anchor", "cedar  anchor")
    assert grade("multiply", "386", "```\n386\n```")


def test_a_wrong_or_missing_answer_does_not_count():
    assert not grade("count", "3", "**2**")
    assert not grade("add", "50774", "10774")
    assert not grade("sort", "101, 2050, 9000", "2050, 101, 9000")
    assert not grade("reverse", "cedar anchor", "anchor cedar")
    assert not grade("multiply", "386", "")


def test_every_run_asks_the_same_questions():
    assert questions(1) == questions(1)
    assert len(questions(3)) == 3 * sum(KINDS.values()) == 420
    assert {kind for kind, _, _ in questions(1)} == set(KINDS)
