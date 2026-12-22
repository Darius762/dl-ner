# Named Entity Recognition with a Transformer and a CRF Layer

Deep Learning course project (Project 22, Section 5.4 of *30 Practical Deep Learning Projects*).

The task is to identify and classify named entities (persons, organizations, locations, time expressions, etc.) in English text.
The main model is a Transformer token classifier with a Conditional Random Field (CRF) layer on top,
compared against a BiLSTM baseline, a Transformer with a softmax head, and a zero-shot Large Language Model.

## Documents and links

| | |
|---|---|
| Technical report | [`docs/report_DL_Diculescu_Darius.pdf`](docs/report_DL_Diculescu_Darius.pdf) (Word source: [`docs/report.docx`](docs/report.docx)) |
| Presentation (15 min) | [`docs/presentation_DL_Diculescu_Darius.pptx`](docs/presentation_DL_Diculescu_Darius.pptx) |
| Training notebook | [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb), [open in Colab](https://colab.research.google.com/github/Darius762/dl-ner/blob/main/notebooks/train_colab.ipynb) |
| Results notebook | [`notebooks/results.ipynb`](notebooks/results.ipynb), [open in Colab](https://colab.research.google.com/github/Darius762/dl-ner/blob/main/notebooks/results.ipynb) |
| Trained models | [huggingface.co/dariurs](https://huggingface.co/dariurs) |

Main findings on the test set (4,758 sentences, entity-level micro F1):

- Pre-training gives the largest gain: DistilBERT + softmax reaches 0.852, against 0.836 for a BiLSTM trained from scratch and 0.709 for a lookup baseline.
- The CRF layer improves every encoder (+1.4, +1.0 and +0.8 F1 points for BiLSTM, DistilBERT and BERT-base) and removes all invalid BIO sequences (188 to 262 with softmax, 0 with a CRF).
- BERT-base + CRF is the best model (0.863), only 0.1 points above DistilBERT + CRF (0.862), which trains in half the time.
- Scoring every subtoken instead of the first subtoken of each word would lower F1 from 0.852 to 0.713.
- Zero-shot Gemini models reach 0.676 and 0.721 F1 on a 300-sentence subset, far below the fine-tuned models (0.852 on the same sentences).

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
app/            web dashboard (Streamlit)
results/        result tables and run configurations
docs/           report and presentation
docs/figures/   figures used in the report, the presentation and the dashboard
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

The test suite (76 tests) covers data loading and splitting, subword alignment, the metrics (checked against seqeval),
the CRF (forward algorithm and Viterbi checked against exhaustive enumeration), the LLM answer parsing and the prediction helpers.
Training itself is not unit-tested; every module has a quick local check on a small subset instead (see below).

For the LLM experiment, copy `.env.example` to `.env` and set `GEMINI_API_KEY` (a free key from Google AI Studio is enough).

## Reproducing the experiments

All trained models can be reproduced on a free Google Colab GPU with
[`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb)
([open in Colab](https://colab.research.google.com/github/Darius762/dl-ner/blob/main/notebooks/train_colab.ipynb)).
The notebook clones this repository, downloads the dataset from Kaggle, recreates the split, runs the tests and trains every model.
The individual steps are listed below.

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

5. BiLSTM baselines (word-level, embeddings trained from scratch) with a softmax or a CRF output. The best epoch on the validation set is evaluated on the test set;
   models are saved to `models/bilstm_softmax/` and `models/bilstm_crf/`, scores and configuration to `results/`.

   ```powershell
   python -m src.ner.baseline --epochs 25 --patience 3 --seed 42
   python -m src.ner.baseline --crf --epochs 25 --patience 3 --seed 42
   ```

   For a quick local check on a small subset:

   ```powershell
   python -m src.ner.baseline --max-train-sentences 200 --max-eval-sentences 200 --epochs 1 --output-dir models/smoke/bilstm --results-dir models/smoke --run-name bilstm_smoke
   ```

6. Transformer + softmax: fine-tunes `distilbert-base-cased` with the Hugging Face `Trainer` (best epoch selected on validation micro F1).
   Requires a GPU for the full run (Google Colab T4); add `--hub-model-id <user>/<name>` to upload the model to the Hugging Face Hub.

   ```powershell
   python -m src.ner.train --model-name distilbert-base-cased --epochs 3 --batch-size 16 --lr 5e-5 --seed 42
   python -m src.ner.train --model-name bert-base-cased --epochs 3 --batch-size 16 --lr 5e-5 --seed 42
   ```

   Quick local check:

   ```powershell
   python -m src.ner.train --max-train-sentences 200 --max-eval-sentences 200 --epochs 1 --output-dir models/smoke/distilbert --results-dir models/smoke --run-name distilbert_smoke
   ```

7. Transformer + CRF: the same encoder with a linear-chain CRF layer (implemented in `src/ner/crf.py`) over the first subtoken of every word.
   The test set is decoded with plain Viterbi and with BIO-constrained Viterbi; the learned transition matrix is saved in the results file.

   ```powershell
   python -m src.ner.model_crf --model-name distilbert-base-cased --epochs 3 --batch-size 16 --lr 5e-5 --seed 42
   python -m src.ner.model_crf --model-name bert-base-cased --epochs 3 --batch-size 16 --lr 5e-5 --seed 42
   ```

   Quick local check:

   ```powershell
   python -m src.ner.model_crf --max-train-sentences 200 --max-eval-sentences 200 --epochs 1 --output-dir models/smoke/distilbert_crf --results-dir models/smoke --run-name distilbert_crf_smoke
   ```

8. Evaluation and error analysis: compares all models on the same test set using the saved predictions in `models/<run>/test_predictions.json`
   (download `colab_outputs.zip` from the Colab notebook and unzip it in the repository root). Writes the comparison tables to `results/`
   (`comparison.md`, `comparison.csv`, `per_class_f1.csv`, `error_breakdown.csv`, `error_examples.md`) and the figures to `docs/figures/`.
   When LLM results exist, it also compares them with the fine-tuned models on the same subset (`llm_comparison.csv`, `llm_vs_finetuned.png`)
   and writes the hyperparameters of every run to `hyperparameters.csv`.
   `--ablation` also reloads the two softmax Transformers from the Hugging Face Hub and scores them at word level (first subtoken)
   and at subtoken level (all subtokens), saved in `results/subtoken_ablation.json` (about 8 minutes on CPU).

   ```powershell
   python -m src.ner.evaluate
   python -m src.ner.evaluate --ablation
   ```

9. LLM zero-shot (extension 2): sends a fixed subset of 300 test sentences (seed 42), 20 sentences per request, to an LLM through an
   OpenAI-compatible API (Google Gemini by default), with a prompt that only defines the eight entity types (no solved examples).
   The JSON answer is mapped back to the exact words of each sentence and scored with the same metric; the fine-tuned models are scored
   on the same subset. Raw responses are cached in `models/llm/<run>/responses.jsonl`, so an interrupted run resumes where it stopped.
   The API key is read from `.env` (see `.env.example`), never from the code.

   ```powershell
   python -m src.ner.llm_zero_shot --dry-run
   python -m src.ner.llm_zero_shot --model gemini-3.5-flash-lite
   python -m src.ner.llm_zero_shot --model gemini-3.8-flash
   ```

10. Dashboard and command-line tagging: see [Dashboard](#dashboard).

Training times on a Colab T4: BiLSTM 7 min (softmax) and 26 min (CRF), DistilBERT 5 and 11 min, BERT-base 10 and 16 min.
The trained Transformer models are published on the Hugging Face Hub, so the ablation in step 8 and the dashboard use them without retraining:

| Model | Hugging Face Hub | Test F1 |
|---|---|---|
| DistilBERT + softmax | [dariurs/dl-ner-distilbert-softmax](https://huggingface.co/dariurs/dl-ner-distilbert-softmax) | 0.8516 |
| DistilBERT + CRF | [dariurs/dl-ner-distilbert-crf](https://huggingface.co/dariurs/dl-ner-distilbert-crf) | 0.8615 |
| BERT-base + softmax | [dariurs/dl-ner-bert-softmax](https://huggingface.co/dariurs/dl-ner-bert-softmax) | 0.8544 |
| BERT-base + CRF | [dariurs/dl-ner-bert-crf](https://huggingface.co/dariurs/dl-ner-bert-crf) | 0.8627 |

## Results

All results, figures and the error analysis are collected in [`notebooks/results.ipynb`](notebooks/results.ipynb)
([open in Colab](https://colab.research.google.com/github/Darius762/dl-ner/blob/main/notebooks/results.ipynb)); it only reads `results/` and `docs/figures/`, so it runs without the data or a GPU.

Test set (4,758 sentences), entity-level micro F1 (seqeval, conlleval mode), seed 42. Full tables in [`results/comparison.md`](results/comparison.md).

| Model | Precision | Recall | F1 | Macro F1 | Invalid BIO transitions |
|---|---|---|---|---|---|
| Lookup (most frequent tag) | 0.6891 | 0.7294 | 0.7087 | 0.5698 | 1257 |
| BiLSTM + softmax | 0.8360 | 0.8351 | 0.8356 | 0.6354 | 262 |
| BiLSTM + CRF | 0.8539 | 0.8449 | 0.8494 | 0.6519 | 0 |
| DistilBERT + softmax | 0.8463 | 0.8570 | 0.8516 | 0.6624 | 188 |
| DistilBERT + CRF | 0.8653 | 0.8577 | 0.8615 | 0.6783 | 0 |
| BERT-base + softmax | 0.8505 | 0.8584 | 0.8544 | 0.6586 | 197 |
| BERT-base + CRF | 0.8661 | 0.8592 | **0.8627** | **0.6894** | 0 |

![Softmax vs CRF](docs/figures/softmax_vs_crf_f1.png)

LLM zero-shot (extension 2), on a fixed subset of 300 test sentences (seed 42), compared with the fine-tuned models on the same sentences:

| Model | F1 | Macro F1 |
|---|---|---|
| Lookup (most frequent tag) | 0.7125 | 0.4976 |
| Gemini 3.5 Flash-Lite, zero-shot | 0.6759 | 0.5387 |
| Gemini 3.8 Flash, zero-shot | 0.7207 | 0.5672 |
| BiLSTM + CRF | 0.8447 | 0.5971 |
| DistilBERT + CRF | 0.8515 | 0.6010 |

![LLM zero-shot vs fine-tuned](docs/figures/llm_vs_finetuned.png)

## Dashboard

![Dashboard demo tab](docs/figures/dashboard_demo.png)

An interactive Streamlit dashboard (`app/dashboard.py`) with four tabs:

- **Demo**: type a sentence and compare the entities found by several models (colored by type; entities that start with an `I-` tag, i.e. invalid BIO sequences, are marked).
  The Transformer models are downloaded from the Hugging Face Hub the first time they are used.
- **Results**: the comparison tables and figures, including the LLM zero-shot comparison.
- **Error analysis**: error types, the type confusion matrix and a browser of test sentences (gold vs softmax vs CRF),
  e.g. the sentences where the softmax model produced an invalid sequence. The browser needs `data/splits/` and the saved test predictions.
- **CRF transitions**: the learned transition matrix of each CRF model.

```powershell
streamlit run app/dashboard.py
```

A single sentence can also be tagged from the command line:

```powershell
python -m src.ner.predict "Angela Merkel visited Paris on Monday." --model "DistilBERT + CRF"
```

## References

- A. Walia. Entity Annotated Corpus. Kaggle, 2017. https://www.kaggle.com/datasets/abhinavwalia95/entity-annotated-corpus
- Hugging Face. Token Classification. https://huggingface.co/docs/transformers/tasks/token_classification
- J. Devlin, M.-W. Chang, K. Lee, K. Toutanova. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL, 2019.
- J. Lafferty, A. McCallum, F. Pereira. Conditional Random Fields: Probabilistic Models for Segmenting and Labeling Sequence Data. ICML, 2001.
- G. Lample, M. Ballesteros, S. Subramanian, K. Kawakami, C. Dyer. Neural Architectures for Named Entity Recognition. NAACL, 2016.
- Z. Huang, W. Xu, K. Yu. Bidirectional LSTM-CRF Models for Sequence Tagging. arXiv:1508.01991, 2015.
- V. Sanh, L. Debut, J. Chaumond, T. Wolf. DistilBERT, a distilled version of BERT. arXiv:1910.01108, 2019.
- H. Nakayama. seqeval: A Python framework for sequence labeling evaluation. https://github.com/chakki-works/seqeval

The full list of references is in the report.
