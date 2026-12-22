import pandas as pd

from src.ner.evaluate import error_breakdown, format_example, invalid_fixed_examples, markdown_table, type_confusion


def test_error_breakdown_categories():
    true = [["B-per", "I-per", "O", "B-geo", "O", "B-org", "O", "B-tim", "O", "O"]]
    pred = [["B-per", "I-per", "O", "B-org", "O", "B-org", "I-org", "O", "O", "B-geo"]]
    counts = error_breakdown(true, pred)
    assert counts == {"correct": 1, "type": 1, "boundary": 1, "type_boundary": 0, "missed": 1, "spurious": 1}


def test_error_breakdown_type_and_boundary():
    counts = error_breakdown([["B-per", "I-per", "O"]], [["O", "B-geo", "I-geo"]])
    assert counts["type_boundary"] == 1
    assert counts["spurious"] == 0


def test_perfect_prediction_has_no_errors():
    tags = [["B-per", "I-per", "O", "B-geo"]]
    counts = error_breakdown(tags, tags)
    assert counts["correct"] == 2
    assert sum(counts[k] for k in ["type", "boundary", "type_boundary", "missed", "spurious"]) == 0


def test_type_confusion_counts_words_by_entity_type():
    matrix = type_confusion([["B-per", "I-per", "O"]], [["B-per", "I-org", "B-geo"]], ["O", "per", "org", "geo"])
    assert matrix.loc["per", "per"] == 1
    assert matrix.loc["per", "org"] == 1
    assert matrix.loc["O", "geo"] == 1
    assert matrix.values.sum() == 3


def test_invalid_fixed_examples_selects_sentences_fixed_by_crf():
    sentences = [{"tokens": ["a", "b"], "tags": ["B-per", "I-per"]}, {"tokens": ["c"], "tags": ["O"]}]
    softmax = [["O", "I-per"], ["O"]]
    crf = [["B-per", "I-per"], ["O"]]
    examples = invalid_fixed_examples(sentences, softmax, crf, limit=5)
    assert len(examples) == 1
    assert examples[0]["tokens"] == ["a", "b"]


def test_format_example_aligns_columns():
    text = format_example(["John", "ran"], [("gold", ["B-per", "O"])])
    lines = text.split("\n")
    assert lines[0].index("ran") == lines[1].index("O")


def test_markdown_table():
    df = pd.DataFrame({"F1": [0.5]}, index=pd.Index(["m"], name="model"))
    assert markdown_table(df) == "| model | F1 |\n|---|---|\n| m | 0.5000 |"


def test_lenient_scores_forgive_type_or_boundary():
    from src.ner.evaluate import lenient_scores
    true = [["B-geo", "O", "B-per", "I-per"]]
    pred = [["B-gpe", "O", "O", "B-per"]]
    scores = lenient_scores(true, pred)
    assert scores["exact"] == 0.0
    assert scores["untyped"] == 0.5
    assert scores["overlap"] == 0.5


def test_config_table_lists_trained_runs_only():
    from src.ner.evaluate import config_table
    results = {
        "lookup_baseline": {"config": {"split_dir": "data/splits"}},
        "distilbert_crf": {"best_epoch": 2, "config": {"model_name": "distilbert-base-cased", "epochs": 3, "batch_size": 16,
                                                       "lr": 5e-5, "crf_lr": 1e-2, "seed": 42}},
    }
    table = config_table(results)
    assert list(table.index) == ["DistilBERT + CRF"]
    assert table.loc["DistilBERT + CRF", "CRF lr"] == 1e-2
    assert table.loc["DistilBERT + CRF", "best epoch"] == 2
