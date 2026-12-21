from src.ner.data import (
    build_label_maps,
    deduplicate,
    entity_counts,
    extract_entities,
    split_fingerprint,
    load_entity_corpus,
    load_splits,
    save_splits,
    split_sentences,
)

CSV_TEXT = (
    "Sentence #,Word,POS,Tag\n"
    "Sentence: 1,John,NNP,B-per\n"
    ",Smith,NNP,I-per\n"
    ",visited,VBD,O\n"
    ",Zürich,NNP,B-geo\n"
    "Sentence: 2,None,NN,O\n"
    ",of,IN,O\n"
    ",\x96,:,O\n"
    ",them,PRP,O\n"
    "Sentence: 3,Paris,NNP,B-geo\n"
)


def make_sentences(n):
    return [{"id": i, "tokens": [f"w{i}"], "tags": ["O"]} for i in range(n)]


def test_load_forward_fill_grouping_and_cp1252(tmp_path):
    csv_path = tmp_path / "tiny.csv"
    csv_path.write_bytes(CSV_TEXT.encode("latin1"))
    sentences = load_entity_corpus(csv_path)
    assert [s["id"] for s in sentences] == [1, 2, 3]
    assert sentences[0]["tokens"] == ["John", "Smith", "visited", "Zürich"]
    assert sentences[0]["tags"] == ["B-per", "I-per", "O", "B-geo"]
    assert sentences[1]["tokens"] == ["None", "of", "\u2013", "them"]
    assert sentences[2]["tokens"] == ["Paris"]


def test_deduplicate_keeps_first_occurrence():
    sentences = [
        {"id": 1, "tokens": ["a", "b"], "tags": ["O", "O"]},
        {"id": 2, "tokens": ["c"], "tags": ["O"]},
        {"id": 3, "tokens": ["a", "b"], "tags": ["B-per", "O"]},
    ]
    assert [s["id"] for s in deduplicate(sentences)] == [1, 2]


def test_label_maps_are_inverse_and_start_with_o():
    sentences = [
        {"id": 1, "tokens": ["x", "y", "z"], "tags": ["B-per", "I-per", "O"]},
        {"id": 2, "tokens": ["w"], "tags": ["B-geo"]},
    ]
    label2id, id2label = build_label_maps(sentences)
    assert list(label2id) == ["O", "B-geo", "B-per", "I-per"]
    assert all(id2label[i] == label for label, i in label2id.items())


def test_split_sizes_disjoint_and_complete():
    sentences = make_sentences(100)
    splits = split_sentences(sentences, 0.8, 0.1, seed=42)
    assert [len(splits[k]) for k in ["train", "val", "test"]] == [80, 10, 10]
    ids = [{s["id"] for s in splits[k]} for k in ["train", "val", "test"]]
    assert not ids[0] & ids[1] and not ids[0] & ids[2] and not ids[1] & ids[2]
    assert ids[0] | ids[1] | ids[2] == set(range(100))


def test_split_is_deterministic_for_same_seed():
    sentences = make_sentences(100)
    first = split_sentences(sentences, seed=42)
    second = split_sentences(sentences, seed=42)
    other = split_sentences(sentences, seed=7)
    assert first == second
    assert first["test"] != other["test"]


def test_entity_counts_use_begin_tags():
    sentences = [{"id": 1, "tokens": ["a", "b", "c"], "tags": ["B-per", "I-per", "B-geo"]}]
    assert entity_counts(sentences) == {"per": 1, "geo": 1}


def test_extract_entities_groups_multiword_spans():
    tokens = ["John", "Smith", "flew", "to", "New", "York", "on", "Monday"]
    tags = ["B-per", "I-per", "O", "O", "B-geo", "I-geo", "O", "B-tim"]
    assert extract_entities(tokens, tags) == [("per", "John Smith"), ("geo", "New York"), ("tim", "Monday")]


def test_save_and_load_roundtrip(tmp_path):
    sentences = make_sentences(10)
    splits = split_sentences(sentences, seed=1)
    label2id, _ = build_label_maps(sentences)
    save_splits(splits, label2id, tmp_path, {"seed": 1})
    loaded, loaded_label2id, loaded_id2label = load_splits(tmp_path)
    assert loaded == splits
    assert loaded_label2id == label2id
    assert loaded_id2label == {0: "O"}


def test_split_fingerprint_depends_on_ids_and_order():
    sentences = make_sentences(5)
    assert split_fingerprint(sentences) == split_fingerprint(make_sentences(5))
    assert split_fingerprint(sentences) != split_fingerprint(sentences[::-1])
    assert len(split_fingerprint(sentences)) == 12
