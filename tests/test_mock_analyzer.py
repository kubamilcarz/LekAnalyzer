from services.mock_analyzer import Provider, analyze_raw_text


def test_analyze_raw_text_is_deterministic() -> None:
    raw = "Q1\nA1\nQ2\nA2"
    first = analyze_raw_text(raw_text=raw, provider=Provider.GPT)
    second = analyze_raw_text(raw_text=raw, provider=Provider.GPT)
    assert first == second


def test_analyze_raw_text_pairs_lines_and_handles_odd_tail() -> None:
    raw = "Question 1\nAnswer 1\nQuestion 2"
    rows = analyze_raw_text(raw_text=raw, provider=Provider.CLAUDE)
    assert len(rows) == 2
    assert rows[0]["question"] == "Question 1"
    assert rows[0]["answer"] == "Answer 1"
    assert rows[1]["question"] == "Question 2"
    assert rows[1]["answer"] == ""


def test_probability_is_percent_string() -> None:
    rows = analyze_raw_text(raw_text="Q\nA", provider=Provider.GEMINI)
    assert rows
    probability = rows[0]["probability"]
    assert probability.endswith("%")
    numeric = int(probability.removesuffix("%"))
    assert 0 <= numeric <= 100
