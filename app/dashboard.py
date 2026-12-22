import html
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import pandas as pd
import streamlit as st

from src.ner.evaluate import RUNS, apply_style, transitions_figure
from src.ner.metrics import count_invalid_transitions
from src.ner.predict import available_models, load_tagger, segments, tokenize
from src.ner.utils import load_json

TYPES = {
    "per": ("person", "#257de0"),
    "org": ("organization", "#f47230"),
    "geo": ("geographical entity", "#00b894"),
    "gpe": ("geopolitical entity", "#f2a600"),
    "tim": ("time", "#ee7fac"),
    "art": ("artifact", "#8e6bd1"),
    "eve": ("event", "#7a8b99"),
    "nat": ("natural phenomenon", "#3c9d9b"),
}
EXAMPLES = [
    "Angela Merkel met Mr. Obama at the U.N. headquarters in New York on Monday, Germany's officials said.",
    "Thousands of Iraqi protesters marched in Baghdad on Friday against the U.S. military presence.",
    "Hurricane Katrina hit New Orleans in August 2005, shortly before the Olympic Games in Turin were announced.",
    "Microsoft and Google signed the agreement in Brussels with the European Commission last week.",
]
CRF_RUNS = ["distilbert_crf", "bert_crf", "bilstm_crf"]

st.set_page_config(page_title="NER: Transformer + CRF", layout="wide")


@st.cache_resource(show_spinner="Loading model (downloaded from the Hugging Face Hub the first time)...")
def get_tagger(name):
    return load_tagger(name)


@st.cache_data
def read_csv(name):
    return pd.read_csv(Path("results", name), index_col=0)


@st.cache_data
def read_results(run):
    return load_json(Path("results", f"{run}.json"))


@st.cache_data
def test_set():
    path = Path("data/splits/test.json")
    return load_json(path) if path.exists() else None


@st.cache_data
def saved_predictions(run):
    path = Path("models", run, "test_predictions.json")
    return load_json(path) if path.exists() else None


def highlight(tokens, tags):
    parts = []
    for segment in segments(tokens, tags):
        text = html.escape(segment["text"])
        if segment["type"] is None:
            parts.append(text)
            continue
        color = TYPES.get(segment["type"], ("", "#999999"))[1]
        border = "2px dashed #c0392b" if segment["invalid"] else f"1px solid {color}"
        warning = " &#9888;" if segment["invalid"] else ""
        parts.append(
            f'<span style="background:{color}33;border:{border};border-radius:4px;padding:1px 4px;margin:0 1px;">'
            f'{text} <span style="font-size:0.7em;font-weight:600;color:#191919;">{segment["type"].upper()}{warning}</span></span>'
        )
    return f'<div style="line-height:2.2;font-size:1.05em;">{" ".join(parts)}</div>'


def legend():
    chips = [
        f'<span style="background:{color}33;border:1px solid {color};border-radius:4px;padding:1px 6px;margin-right:6px;">'
        f'<b>{name.upper()}</b> {description}</span>'
        for name, (description, color) in TYPES.items()
    ]
    chips.append('<span style="border:2px dashed #c0392b;border-radius:4px;padding:1px 6px;">&#9888; entity starting with I- (invalid BIO)</span>')
    st.markdown(f'<div style="line-height:2.2;font-size:0.85em;">{"".join(chips)}</div>', unsafe_allow_html=True)


def show_figure(name, caption=None):
    path = Path("docs/figures", name)
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")


def demo_tab():
    st.subheader("Try the models on your own sentence")
    example = st.selectbox("Example sentence", ["(write your own)"] + EXAMPLES)
    text = st.text_area("Sentence", value="" if example == "(write your own)" else example, height=80)
    models = available_models()
    defaults = [m for m in ["DistilBERT + softmax", "DistilBERT + CRF"] if m in models]
    chosen = st.multiselect("Models to compare", models, default=defaults,
                            help="BERT-base models are larger (about 430 MB each). BiLSTM models appear only if trained locally.")
    legend()
    tokens = tokenize(text)
    if not tokens or not chosen:
        st.info("Write a sentence and choose at least one model.")
        return
    table = {"word": tokens}
    for name in chosen:
        tagger = get_tagger(name)
        start = time.perf_counter()
        tags = tagger(tokens)
        elapsed = (time.perf_counter() - start) * 1000
        table[name] = tags
        invalid = count_invalid_transitions(tags)
        st.markdown(f"**{name}** &nbsp; <span style='color:#666666;font-size:0.85em;'>{elapsed:.0f} ms on CPU, "
                    f"{invalid} invalid transition{'s' if invalid != 1 else ''}</span>", unsafe_allow_html=True)
        st.markdown(highlight(tokens, tags), unsafe_allow_html=True)
    with st.expander("BIO tags per word"):
        st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")


def results_tab():
    st.subheader("All models on the same test set (4,758 sentences)")
    comparison = read_csv("comparison.csv")
    columns = ["test P", "test R", "test F1", "macro F1", "strict F1", "invalid transitions", "parameters (M)", "train min"]
    st.dataframe(comparison[columns].style.format(precision=4).format({"invalid transitions": "{:.0f}", "parameters (M)": "{:.1f}", "train min": "{:.1f}"}),
                 width="stretch")
    left, right = st.columns(2)
    with left:
        show_figure("softmax_vs_crf_f1.png")
    with right:
        show_figure("invalid_transitions.png")
    st.markdown("#### F1 per entity type")
    st.dataframe(read_csv("per_class_f1.csv").style.format(precision=3).background_gradient(cmap="Blues", vmin=0, vmax=1),
                 width="stretch")
    st.markdown("#### LLM zero-shot vs fine-tuned models (same 300 test sentences)")
    st.dataframe(read_csv("llm_comparison.csv").style.format(precision=4, na_rep="-"), width="stretch")
    show_figure("llm_vs_finetuned.png")
    with st.expander("Hyperparameters of every run"):
        st.dataframe(read_csv("hyperparameters.csv"), width="stretch")


def error_tab():
    st.subheader("Error analysis")
    left, right = st.columns(2)
    with left:
        st.dataframe(read_csv("error_breakdown.csv"), width="stretch")
        show_figure("error_types.png")
    with right:
        show_figure("confusion_distilbert_crf.png")

    st.markdown("#### Browse test sentences")
    test = test_set()
    pairs = {f"{RUNS[s]} vs {RUNS[c]}": (s, c) for s, c in
             [("distilbert_softmax", "distilbert_crf"), ("bert_softmax", "bert_crf"), ("bilstm_softmax", "bilstm_crf")]}
    pair = st.selectbox("Models", list(pairs))
    softmax_run, crf_run = pairs[pair]
    softmax_pred, crf_pred = saved_predictions(softmax_run), saved_predictions(crf_run)
    if test is None or softmax_pred is None or crf_pred is None:
        st.info("The sentence browser needs data/splits/ and models/<run>/test_predictions.json (from colab_outputs.zip). "
                "Showing the saved examples instead.")
        st.markdown(Path("results/error_examples.md").read_text(encoding="utf-8"))
        return
    filters = {
        "softmax produced an invalid sequence": lambda i: count_invalid_transitions(softmax_pred[i]) > 0,
        "softmax and CRF disagree": lambda i: softmax_pred[i] != crf_pred[i],
        "CRF model makes an error": lambda i: crf_pred[i] != test[i]["tags"],
        "all sentences": lambda i: True,
    }
    choice = st.radio("Show", list(filters), horizontal=True)
    indices = [i for i in range(len(test)) if filters[choice](i)]
    st.caption(f"{len(indices)} sentences")
    if not indices:
        return
    position = st.number_input("Sentence", min_value=1, max_value=len(indices), value=1, step=1)
    i = indices[position - 1]
    tokens = test[i]["tokens"]
    legend()
    for name, tags in [("gold", test[i]["tags"]), (RUNS[softmax_run], softmax_pred[i]), (RUNS[crf_run], crf_pred[i])]:
        st.markdown(f"**{name}**", unsafe_allow_html=True)
        st.markdown(highlight(tokens, tags), unsafe_allow_html=True)
    st.dataframe(pd.DataFrame({"word": tokens, "gold": test[i]["tags"], RUNS[softmax_run]: softmax_pred[i], RUNS[crf_run]: crf_pred[i]}),
                 hide_index=True, width="stretch")


def crf_tab():
    st.subheader("Learned CRF transition matrix")
    st.markdown("Each cell is the score the CRF adds when label *from* is followed by label *to*. "
                "Blue transitions are favoured, red ones are penalised; invalid BIO transitions such as `O → I-per` end up strongly negative.")
    run = st.selectbox("Model", CRF_RUNS, format_func=lambda r: RUNS[r])
    crf = read_results(run)["crf"]
    apply_style()
    left, right = st.columns([3, 2])
    with left:
        st.pyplot(transitions_figure(crf, f"Learned CRF transition scores ({RUNS[run]})"))
    with right:
        labels = crf["labels"]
        pairs = pd.DataFrame([(a, b, crf["transitions"][i][j]) for i, a in enumerate(labels) for j, b in enumerate(labels)],
                             columns=["from", "to", "score"])
        st.markdown("**Most favoured transitions**")
        st.dataframe(pairs.nlargest(8, "score"), hide_index=True, width="stretch")
        st.markdown("**Most penalised transitions**")
        st.dataframe(pairs.nsmallest(8, "score"), hide_index=True, width="stretch")
        starts = pd.DataFrame({"label": labels, "start score": crf["start_transitions"]}).sort_values("start score")
        st.markdown("**Start scores (first word of a sentence)**")
        st.dataframe(starts, hide_index=True, width="stretch")


st.title("Named Entity Recognition: Transformer + CRF")
st.caption("Entity Annotated Corpus, 8 entity types, BIO labels. Models: BiLSTM, DistilBERT and BERT-base, each with a softmax or a CRF output layer.")
demo, results, errors, transitions = st.tabs(["Demo", "Results", "Error analysis", "CRF transitions"])
with demo:
    demo_tab()
with results:
    results_tab()
with errors:
    error_tab()
with transitions:
    crf_tab()
