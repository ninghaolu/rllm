"""Small offline checks of the rules that control representative selection."""

import deduplicate as dedup


def test_templates():
    assert dedup.template("What was Acme Corp's change from 2021 to 2022?", "acme_corp") == dedup.template("What was Other's change from 2022 to 2023?", "other")
    assert dedup.template("Growth in 2022", "a") != dedup.template("Growth in 25", "a")


def test_formula_reuse():
    assert dedup.formula_shape("a / (a + b)") == dedup.formula_shape("x / (x + y)")
    assert dedup.formula_shape("a / (a + b)") != dedup.formula_shape("a / (b + c)")
    assert dedup.formula_shape("a / b") != dedup.formula_shape("a / (a + b)")


def test_selection(monkeypatch):
    # These synthetic IDs have no corresponding manual scope decisions.
    monkeypatch.setattr(dedup, "MERGE", {})
    monkeypatch.setattr(dedup, "DISTINCT", {})
    bodies = {
        1: "What is the change in revenue?",
        2: "What is the change in revenue?",
        3: "What was the change in revenue?",
        4: "What is the net change in revenue?",
        5: "What is the change in revenues?",
        6: "Change in net income",
    }
    raw = {i: {"company": f"issuer{i}", "question": q} for i, q in bodies.items()}
    review = {i: dict(paths=1, second_check=0, cells=2, unit="amount", expression="a - b") for i in bodies}
    review[1]["paths"] = 2
    review[4]["unit"] = "ratio"
    review[5]["expression"] = "a / b"
    raw[6]["question"] = raw[1]["question"]
    decisions = dedup.select(raw, review, bodies, [(1, 3), (1, 4), (1, 5)])
    assert decisions[1] == ("keep", 1)
    assert decisions[2] == ("identical_body", 1)
    assert decisions[3] == ("guarded_paraphrase", 1)
    assert decisions[4] == ("keep", 4)
    assert decisions[5] == ("keep", 5)
    assert decisions[6] == ("original_template", 1)
