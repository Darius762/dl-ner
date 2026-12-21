# Named Entity Recognition with a Transformer and a CRF Layer

Deep Learning course project (Project 22, Section 5.4 of *30 Practical Deep Learning Projects*).

The task is to identify and classify named entities (persons, organizations, locations, time expressions, etc.) in English text.
The main model is a Transformer token classifier with a Conditional Random Field (CRF) layer on top,
compared against a BiLSTM baseline, a Transformer with a softmax head, and a zero-shot Large Language Model.

## Extensions

1. A CRF layer over the Transformer outputs, enforcing valid label sequences.
2. Zero-shot evaluation of a Large Language Model through an API, compared with the fine-tuned models.
3. Correct alignment of subword tokens with word-level labels, for accurate word-level evaluation.

## Dataset

Entity Annotated Corpus (Kaggle): https://www.kaggle.com/datasets/abhinavwalia95/entity-annotated-corpus

The file `ner_dataset.csv` must be placed in `data/`. It is not included in this repository.

## Repository structure

```
src/ner/        source code (one module per step, each runnable with python -m src.ner.<module>)
tests/          unit tests (pytest)
notebooks/      exploratory analysis, Colab training, results
app/            web dashboard
results/        result tables and run configurations
docs/figures/   figures used in the report and the presentation
data/           dataset (not tracked)
models/         local model checkpoints (not tracked)
```

## Installation

Requires Python 3.10 or newer.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pytest -v
```

On Linux or macOS, activate the environment with `source .venv/bin/activate`.

## Reproducing the experiments

1. Data preparation: loads the CSV, removes duplicate sentences and creates a fixed 80/10/10 sentence-level split in `data/splits/`.

   ```powershell
   python -m src.ner.data --csv data/ner_dataset.csv --seed 42
   ```

2. Exploratory analysis: run `notebooks/eda.ipynb`. Figures are saved to `docs/figures/`.

3. Subword alignment check: prints one aligned example and, for each split, the number of subtokens per word, the longest sequence and the number of truncated sentences.

   ```powershell
   python -m src.ner.align --model-name distilbert-base-cased --max-length 128
   ```

4. Metrics sanity check: entity-level scores (seqeval) of a most-frequent-tag-per-word baseline on the validation set.

   ```powershell
   python -m src.ner.metrics --split val
   ```

Further steps will be added as they are implemented.

## Results

To be completed.

## Dashboard

To be completed.

## References

- A. Walia. Entity Annotated Corpus. Kaggle, 2017. https://www.kaggle.com/datasets/abhinavwalia95/entity-annotated-corpus
- Hugging Face. Token Classification. https://huggingface.co/docs/transformers/tasks/token_classification
- J. Devlin, M.-W. Chang, K. Lee, K. Toutanova. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL, 2019.
- J. Lafferty, A. McCallum, F. Pereira. Conditional Random Fields: Probabilistic Models for Segmenting and Labeling Sequence Data. ICML, 2001.
- G. Lample, M. Ballesteros, S. Subramanian, K. Kawakami, C. Dyer. Neural Architectures for Named Entity Recognition. NAACL, 2016.
