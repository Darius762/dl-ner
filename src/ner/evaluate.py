import argparse
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import TwoSlopeNorm

from src.ner.align import word_predictions
from src.ner.data import load_splits
from src.ner.metrics import (
    count_invalid_transitions,
    entity_scores,
    evaluate_tags,
    extract_spans,
    most_frequent_tag_baseline,
    token_accuracy,
)
from src.ner.utils import get_device, load_json, save_json

RUNS = {
    "lookup_baseline": "Lookup (most frequent tag)",
    "bilstm_softmax": "BiLSTM + softmax",
    "bilstm_crf": "BiLSTM + CRF",
    "distilbert_softmax": "DistilBERT + softmax",
    "distilbert_crf": "DistilBERT + CRF",
    "bert_softmax": "BERT-base + softmax",
    "bert_crf": "BERT-base + CRF",
}
ENCODERS = [("BiLSTM", "bilstm"), ("DistilBERT", "distilbert"), ("BERT-base", "bert")]
ERROR_TYPES = ["type", "boundary", "type_boundary", "missed", "spurious"]
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"


def error_breakdown(true_tags, pred_tags):
    counts = Counter()
    for true, pred in zip(true_tags, pred_tags):
        gold, predicted = extract_spans(true), extract_spans(pred)
        overlaps = lambda a, b: a[1] < b[2] and b[1] < a[2]
        for g in gold:
            if g in predicted:
                counts["correct"] += 1
                continue
            touching = [p for p in predicted if overlaps(g, p)]
            if any(p[1:] == g[1:] for p in touching):
                counts["type"] += 1
            elif any(p[0] == g[0] for p in touching):
                counts["boundary"] += 1
            elif touching:
                counts["type_boundary"] += 1
            else:
                counts["missed"] += 1
        counts["spurious"] += sum(1 for p in predicted if not any(overlaps(p, g) for g in gold))
    return {key: counts[key] for key in ["correct"] + ERROR_TYPES}


def entity_type(tag):
    return "O" if tag == "O" else tag[2:]


def type_confusion(true_tags, pred_tags, types):
    matrix = pd.DataFrame(0, index=types, columns=types)
    for true, pred in zip(true_tags, pred_tags):
        for t, p in zip(true, pred):
            matrix.loc[entity_type(t), entity_type(p)] += 1
    return matrix


def invalid_fixed_examples(sentences, softmax_pred, crf_pred, limit):
    examples = []
    for sentence, soft, crf in zip(sentences, softmax_pred, crf_pred):
        if count_invalid_transitions(soft) and not count_invalid_transitions(crf):
            examples.append({"tokens": sentence["tokens"], "gold": sentence["tags"], "softmax": soft, "crf": crf})
        if len(examples) == limit:
            break
    return examples


def error_examples(sentences, pred_tags, limit):
    examples = []
    for sentence, pred in zip(sentences, pred_tags):
        if extract_spans(sentence["tags"]) != extract_spans(pred):
            examples.append({"tokens": sentence["tokens"], "gold": sentence["tags"], "pred": pred})
        if len(examples) == limit:
            break
    return examples


def format_example(tokens, rows):
    columns = [max(len(token), *(len(tags[i]) for _, tags in rows)) for i, token in enumerate(tokens)]
    width = max(len(name) for name, _ in rows + [("words", None)])
    lines = [f"{'words':<{width}}  " + " ".join(t.ljust(c) for t, c in zip(tokens, columns))]
    for name, tags in rows:
        lines.append(f"{name:<{width}}  " + " ".join(tag.ljust(c) for tag, c in zip(tags, columns)))
    return "\n".join(lines)


def markdown_table(df, float_format="{:.4f}"):
    header = "| " + " | ".join([df.index.name or ""] + list(df.columns)) + " |"
    lines = [header, "|" + "---|" * (len(df.columns) + 1)]
    for index, row in df.iterrows():
        cells = [float_format.format(v) if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join([str(index)] + cells) + " |")
    return "\n".join(lines)


def apply_style():
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
    })


def plot_crf_gain(comparison, lookup_f1, path):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    positions = np.arange(len(ENCODERS))
    for offset, (head, color, label) in [(-0.19, ("softmax", BLUE, "softmax")), (0.19, ("crf", ORANGE, "CRF"))]:
        values = [comparison.loc[RUNS[f"{key}_{head}"], "test F1"] for _, key in ENCODERS]
        bars = ax.bar(positions + offset, values, width=0.36, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in values], padding=3, fontsize=9)
    ax.axhline(lookup_f1, color=MUTED, linestyle="--", linewidth=1, label=f"lookup baseline ({lookup_f1:.3f})")
    ax.set_xticks(positions, [name for name, _ in ENCODERS])
    ax.set_ylim(0.65, 0.89)
    ax.set_ylabel("Test micro F1 (entity level)")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Softmax vs CRF output layer for each encoder")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=3)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_invalid(comparison, path):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    positions = np.arange(len(ENCODERS))
    for offset, head, color, label in [(-0.19, "softmax", BLUE, "softmax"), (0.19, "crf", ORANGE, "CRF")]:
        values = [int(comparison.loc[RUNS[f"{key}_{head}"], "invalid transitions"]) for _, key in ENCODERS]
        bars = ax.bar(positions + offset, values, width=0.36, color=color, label=label)
        ax.bar_label(bars, labels=[str(v) for v in values], padding=3, fontsize=9)
    ax.set_xticks(positions, [name for name, _ in ENCODERS])
    ax.set_ylabel("Invalid BIO transitions")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Invalid label transitions on the test set (e.g. O followed by I-per)")
    ax.legend(frameon=False, loc="upper right")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_per_class(per_class, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    image = ax.imshow(per_class.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(per_class.shape[1]), per_class.columns)
    ax.set_yticks(range(per_class.shape[0]), per_class.index)
    for i in range(per_class.shape[0]):
        for j in range(per_class.shape[1]):
            value = per_class.values[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8, color="white" if value > 0.6 else TEXT)
    ax.spines[:].set_visible(False)
    fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02, label="F1")
    ax.set_title("Test F1 per entity type (columns ordered by frequency)")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def transitions_figure(crf, title, figsize=(8, 7)):
    labels = crf["labels"]
    matrix = np.array(crf["transitions"])
    fig, ax = plt.subplots(figsize=figsize)
    image = ax.imshow(matrix, cmap="RdBu", norm=TwoSlopeNorm(vcenter=0, vmin=min(matrix.min(), -1e-6), vmax=max(matrix.max(), 1e-6)))
    ax.set_xticks(range(len(labels)), labels, rotation=90)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("to label")
    ax.set_ylabel("from label")
    ax.spines[:].set_visible(False)
    fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02, label="transition score")
    ax.set_title(title)
    return fig


def plot_transitions(crf, title, path):
    fig = transitions_figure(crf, title)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(matrix, title, path):
    normalized = matrix.div(matrix.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(normalized.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(matrix.columns)), matrix.columns)
    ax.set_yticks(range(len(matrix.index)), matrix.index)
    for i in range(len(matrix.index)):
        for j in range(len(matrix.columns)):
            value = normalized.values[i, j]
            if value >= 0.005:
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8, color="white" if value > 0.6 else TEXT)
    ax.set_xlabel("predicted type")
    ax.set_ylabel("gold type")
    ax.spines[:].set_visible(False)
    ax.set_title(title)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_errors(breakdown, path):
    colors = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA]
    names = {"type": "wrong type", "boundary": "wrong boundary", "type_boundary": "wrong type and boundary",
             "missed": "missed entity", "spurious": "spurious entity"}
    data = breakdown[ERROR_TYPES].iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4))
    left = np.zeros(len(data))
    for error, color in zip(ERROR_TYPES, colors):
        ax.barh(data.index, data[error], left=left, color=color, label=names[error], edgecolor="white", linewidth=1)
        left += data[error].values
    for i, total in enumerate(left):
        ax.text(total + 20, i, f"{int(total):,}", va="center", fontsize=9)
    ax.set_xlim(right=left.max() * 1.12)
    ax.set_xlabel("Number of entity errors on the test set")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Entity-level error types")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, -0.3), ncols=3, fontsize=9)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def config_table(results):
    rows = {}
    for run, result in results.items():
        config = result.get("config", {})
        if "epochs" not in config:
            continue
        is_crf = run.endswith("_crf")
        rows[RUNS[run]] = {
            "encoder": config.get("model_name", f"BiLSTM ({config.get('embedding_dim')}d emb, {config.get('hidden_dim')} hidden)"),
            "output": "CRF" if is_crf else "softmax",
            "max epochs": config["epochs"],
            "best epoch": result.get("best_epoch", config["epochs"]),
            "batch": config["batch_size"],
            "lr": config["lr"],
            "CRF lr": config.get("crf_lr") if is_crf else None,
            "weight decay": config.get("weight_decay", 0.0),
            "warmup": config.get("warmup_ratio", 0.0),
            "dropout": config.get("dropout", 0.1),
            "grad clip": config.get("clip", 1.0 if "model_name" in config else None),
            "max length": config.get("max_length"),
            "seed": config["seed"],
            "HF Hub": config.get("hub_model_id") or "-",
        }
    table = pd.DataFrame(rows).T
    table.index.name = "model"
    return table


def lenient_scores(true_tags, pred_tags):
    gold = [set(extract_spans(t)) for t in true_tags]
    pred = [set(extract_spans(p)) for p in pred_tags]
    n_gold, n_pred = sum(map(len, gold)), sum(map(len, pred))
    overlaps = lambda a, b: a[0] == b[0] and a[1] < b[2] and b[1] < a[2]
    matches = {
        "exact": sum(len(g & p) for g, p in zip(gold, pred)),
        "untyped": sum(len({s[1:] for s in g} & {s[1:] for s in p}) for g, p in zip(gold, pred)),
        "overlap": sum(sum(any(overlaps(a, b) for b in p) for a in g) for g, p in zip(gold, pred)),
    }
    f1 = lambda tp: 2 * tp / (n_gold + n_pred) if n_gold + n_pred else 0.0
    return {name: f1(tp) for name, tp in matches.items()}


def llm_comparison(test, lookup_pred, predictions, llm_results):
    indices = llm_results[0]["subset_indices"]
    assert all(r["subset_indices"] == indices for r in llm_results), "LLM runs use different subsets"
    gold = [test[i]["tags"] for i in indices]
    runs = {RUNS["lookup_baseline"]: ([lookup_pred[i] for i in indices], None)}
    for result in llm_results:
        rows = load_json(Path(result["config"]["output_dir"]) / "predictions.json")
        runs[f"{result['model']} (zero-shot)"] = ([row["pred"] for row in rows], result)
    for run in ["bilstm_crf", "distilbert_softmax", "distilbert_crf", "bert_crf"]:
        runs[RUNS[run]] = ([predictions[run][i] for i in indices], None)
    table = {}
    for name, (pred, result) in runs.items():
        scores = evaluate_tags(gold, pred)
        lenient = lenient_scores(gold, pred)
        table[name] = {
            "F1": scores["f1"], "macro F1": scores["macro_f1"],
            "F1 ignoring type": lenient["untyped"], "F1 overlapping span": lenient["overlap"],
            "tokens": result["usage"].get("total_tokens", 0) if result else float("nan"),
            "API min": result["api_seconds"] / 60 if result else float("nan"),
        }
    table = pd.DataFrame(table).T
    table.index.name = "model"
    return table, len(indices)


def plot_llm(table, n_sentences, path):
    data = table.iloc[::-1]
    colors = [ORANGE if "zero-shot" in name else MUTED if "Lookup" in name else BLUE for name in data.index]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    bars = ax.barh(data.index, data["F1"], color=colors, height=0.6)
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in data["F1"]], padding=3, fontsize=9)
    ax.set_xlim(0.5, 0.92)
    ax.set_xlabel(f"Entity-level micro F1 on the same {n_sentences} test sentences")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in [BLUE, ORANGE, MUTED]]
    ax.legend(handles, ["fine-tuned", "LLM zero-shot", "lookup baseline"], frameon=False, loc="upper center",
              bbox_to_anchor=(0.4, -0.2), ncols=3)
    ax.set_title("LLM zero-shot vs fine-tuned models")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def subtoken_ablation(model_id, sentences, max_length, batch_size, device):
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForTokenClassification.from_pretrained(model_id).to(device).eval()
    id2label = {int(i): label for i, label in model.config.id2label.items()}
    label2id = {label: i for i, label in id2label.items()}
    word_true, word_pred, sub_true, sub_pred = [], [], [], []
    for start in range(0, len(sentences), batch_size):
        chunk = sentences[start:start + batch_size]
        encoding = tokenizer([s["tokens"] for s in chunk], is_split_into_words=True, truncation=True,
                             max_length=max_length, padding=True, return_tensors="pt")
        predictions = model(**{k: v.to(device) for k, v in encoding.items()}).logits.argmax(dim=-1).tolist()
        for i, sentence in enumerate(chunk):
            word_ids = encoding.word_ids(i)
            ids = word_predictions(word_ids, predictions[i], len(sentence["tokens"]), fallback=label2id["O"])
            word_true.append(sentence["tags"])
            word_pred.append([id2label[j] for j in ids])
            gold, pred, previous = [], [], None
            for word_id, prediction in zip(word_ids, predictions[i]):
                if word_id is None:
                    continue
                tag = sentence["tags"][word_id]
                gold.append(tag if word_id != previous or tag == "O" else "I-" + tag[2:])
                pred.append(id2label[prediction])
                previous = word_id
            sub_true.append(gold)
            sub_pred.append(pred)
    word_scores = evaluate_tags(word_true, word_pred)
    sub_scores = entity_scores(sub_true, sub_pred)
    return {
        "model_id": model_id,
        "word_level_first_subtoken": {"f1": word_scores["f1"], "precision": word_scores["precision"],
                                      "recall": word_scores["recall"], "macro_f1": word_scores["macro_f1"],
                                      "token_accuracy": word_scores["token_accuracy"]},
        "subtoken_level_all_subtokens": {"f1": sub_scores["f1"], "precision": sub_scores["precision"],
                                         "recall": sub_scores["recall"], "macro_f1": sub_scores["macro_f1"],
                                         "token_accuracy": token_accuracy(sub_true, sub_pred),
                                         "units": sum(len(s) for s in sub_true)},
        "word_count": sum(len(s) for s in word_true),
    }


def main():
    parser = argparse.ArgumentParser(description="Compare all models on the same test set: tables, figures and error analysis.")
    parser.add_argument("--split-dir", default="data/splits")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--figures-dir", default="docs/figures")
    parser.add_argument("--examples", type=int, default=8)
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--ablation-models", default="dariurs/dl-ner-distilbert-softmax,dariurs/dl-ner-bert-softmax")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    results_dir, figures_dir = Path(args.results_dir), Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    splits, _, _ = load_splits(args.split_dir)
    test = splits["test"]
    gold = [s["tags"] for s in test]

    lookup_pred = most_frequent_tag_baseline(splits["train"], test)
    save_json({"model": "lookup-most-frequent-tag", "config": {"split_dir": args.split_dir}, "test": evaluate_tags(gold, lookup_pred)},
              results_dir / "lookup_baseline.json")

    results, predictions = {}, {"lookup_baseline": lookup_pred}
    for run in RUNS:
        results[run] = load_json(results_dir / f"{run}.json")
        if run != "lookup_baseline":
            predictions[run] = load_json(Path(results[run]["config"]["output_dir"]) / "test_predictions.json")
            recomputed = evaluate_tags(gold, predictions[run])["f1"]
            assert abs(recomputed - results[run]["test"]["f1"]) < 1e-9, f"{run}: predictions do not match the saved scores"

    rows, per_class, breakdown = {}, {}, {}
    for run, name in RUNS.items():
        test_scores = results[run]["test"]
        rows[name] = {
            "test P": test_scores["precision"],
            "test R": test_scores["recall"],
            "test F1": test_scores["f1"],
            "macro F1": test_scores["macro_f1"],
            "strict F1": test_scores["strict_f1"],
            "invalid transitions": test_scores["invalid"]["invalid_transitions"],
            "sentences with invalid": test_scores["invalid"]["sentences_with_invalid"],
            "constrained F1": results[run].get("test_constrained", {}).get("f1", float("nan")),
            "parameters (M)": results[run].get("parameters", 0) / 1e6,
            "train min": results[run].get("train_seconds", 0) / 60,
        }
        per_class[name] = {cls: values["f1"] for cls, values in test_scores["per_class"].items()}
        breakdown[name] = error_breakdown(gold, predictions[run])

    comparison = pd.DataFrame(rows).T
    comparison.index.name = "model"
    class_order = [c for c, _ in Counter(tag[2:] for tags in gold for tag in tags if tag.startswith("B-")).most_common()]
    per_class = pd.DataFrame(per_class).T[class_order]
    per_class.index.name = "model"
    breakdown = pd.DataFrame(breakdown).T
    breakdown.index.name = "model"
    breakdown["errors"] = breakdown[ERROR_TYPES].sum(axis=1)

    comparison.to_csv(results_dir / "comparison.csv", float_format="%.4f")
    config_table(results).to_csv(results_dir / "hyperparameters.csv")
    per_class.to_csv(results_dir / "per_class_f1.csv", float_format="%.4f")
    breakdown.to_csv(results_dir / "error_breakdown.csv")
    report_table = comparison[["test P", "test R", "test F1", "macro F1", "strict F1", "invalid transitions", "parameters (M)", "train min"]].copy()
    report_table["invalid transitions"] = report_table["invalid transitions"].astype(int)
    (results_dir / "comparison.md").write_text(
        "## Test set comparison\n\n" + markdown_table(report_table) + "\n\n## Test F1 per entity type\n\n" + markdown_table(per_class)
        + "\n\n## Entity-level error types\n\n" + markdown_table(breakdown, "{}") + "\n", encoding="utf-8")

    types = ["O"] + class_order
    confusion = type_confusion(gold, predictions["distilbert_crf"], types)
    confusion.to_csv(results_dir / "confusion_distilbert_crf.csv")

    apply_style()
    plot_crf_gain(comparison, comparison.loc[RUNS["lookup_baseline"], "test F1"], figures_dir / "softmax_vs_crf_f1.png")
    plot_invalid(comparison, figures_dir / "invalid_transitions.png")
    plot_per_class(per_class, figures_dir / "per_class_f1.png")
    plot_transitions(results["distilbert_crf"]["crf"], "Learned CRF transition scores (DistilBERT + CRF)", figures_dir / "crf_transitions_distilbert.png")
    plot_confusion(confusion, "Word-level entity type confusion (DistilBERT + CRF, row-normalized)", figures_dir / "confusion_distilbert_crf.png")
    plot_errors(breakdown.drop(index=RUNS["lookup_baseline"]), figures_dir / "error_types.png")

    lines = ["# Error examples (test set)", "",
             "## Invalid sequences of DistilBERT + softmax fixed by DistilBERT + CRF", ""]
    for example in invalid_fixed_examples(test, predictions["distilbert_softmax"], predictions["distilbert_crf"], args.examples):
        lines += ["```", format_example(example["tokens"], [("gold", example["gold"]), ("softmax", example["softmax"]), ("crf", example["crf"])]), "```", ""]
    lines += ["## Errors of the best DistilBERT model (DistilBERT + CRF)", ""]
    for example in error_examples(test, predictions["distilbert_crf"], args.examples):
        lines += ["```", format_example(example["tokens"], [("gold", example["gold"]), ("pred", example["pred"])]), "```", ""]
    (results_dir / "error_examples.md").write_text("\n".join(lines), encoding="utf-8")

    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.4f}".format):
        print(comparison)
        print(per_class)
        print(breakdown)

    llm_results = [load_json(p) for p in sorted(results_dir.glob("llm_*.json"))]
    if llm_results:
        llm_table, n_sentences = llm_comparison(test, lookup_pred, predictions, llm_results)
        llm_table.to_csv(results_dir / "llm_comparison.csv", float_format="%.4f")
        with (results_dir / "comparison.md").open("a", encoding="utf-8") as f:
            f.write(f"\n## LLM zero-shot vs fine-tuned models ({n_sentences} test sentences)\n\n" + markdown_table(llm_table) + "\n")
        plot_llm(llm_table, n_sentences, figures_dir / "llm_vs_finetuned.png")
        with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
            print(llm_table)

    if args.ablation:
        device = get_device(args.device)
        ablation = [subtoken_ablation(m, test, args.max_length, args.batch_size, device) for m in args.ablation_models.split(",")]
        save_json(ablation, results_dir / "subtoken_ablation.json")
        for entry in ablation:
            print(entry["model_id"], entry["word_level_first_subtoken"], entry["subtoken_level_all_subtokens"])
    print(f"tables in {results_dir}, figures in {figures_dir}")


if __name__ == "__main__":
    main()
