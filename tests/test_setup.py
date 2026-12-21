import importlib


def test_package_imports():
    module = importlib.import_module("src.ner")
    assert module.__name__ == "src.ner"
