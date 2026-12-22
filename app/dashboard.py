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
from src.ner.predict import MODELS, available_models, load_tagger, segments, tokenize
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
SCORE = st.column_config.NumberColumn(format="%.3f")
COUNT = st.column_config.NumberColumn(format="%d")
CSS = """
<style>
.block-container {max-width: 1180px; padding-top: 2.5rem;}
h1 {font-size: 2.1rem !important;}
.subtitle {color: #666666; margin-top: -0.6rem; margin-bottom: 1.2rem;}
.sentence {line-height: 2.4; font-size: 1.02rem; color: #191919;}
.ent {border-radius: 6px; padding: 3px 6px; margin: 0 1px; white-space: nowrap;}
.ent .lbl {font-size: 0.66rem; font-weight: 700; letter-spacing: 0.05em; margin-left: 5px; color: #191919; opacity: 0.75;}
.ent.invalid {outline: 2px dashed #c0392b; outline-offset: 1px;}
.legend {display: flex; flex-wrap: wrap; gap: 6px; font-size: 0.8rem; margin: 0.2rem 0 0.8rem 0;}
.legend span {border-radius: 6px; padding: 2px 8px;}
.card-title {font-weight: 600; font-size: 1rem;}
.badge {display: inline-block; padding: 1px 9px; border-radius: 999px; font-size: 0.75rem; margin-left: 6px;
        background: #f4f6f9; color: #666666;}
.badge.bad {background: #fdecea; color: #b03a2e;}
.badge.good {background: #e3f6f0; color: #00785c;}
.row-label {font-weight: 600; font-size: 0.85rem; color: #666666; padding-top: 0.55rem;}
</style>
"""

st.set_page_config(page_title="NER: Transformer + CRF", page_icon=":material/label:", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)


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
        invalid = " invalid" if segment["invalid"] else ""
        mark = " &#9888;" if segment["invalid"] else ""
        parts.append(f'<span class="ent{invalid}" style="background:{color}2b;border-bottom:2px solid {color};">'
                     f'{text}<span class="lbl">{segment["type"].upper()}{mark}</span></span>')
    return f'<div class="sentence">{" ".join(parts)}</div>'


def legend():
    chips = [f'<span style="background:{color}2b;border-bottom:2px solid {color};"><b>{name.upper()}</b> {description}</span>'
             for name, (description, color) in TYPES.items()]
    chips.append('<span style="outline:2px dashed #c0392b;">&#9888; starts with I- (invalid BIO)</span>')
    st.markdown(f'<div class="legend">{"".join(chips)}</div>', unsafe_allow_html=True)


def badge(text, kind=""):
    return f'<span class="badge {kind}">{text}</span>'


def figure(name, caption=None):
    path = Path("docs/figures", name)
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")


def header():
    comparison = read_csv("comparison.csv")
    llm = read_csv("llm_comparison.csv")
    best = comparison["test F1"].idxmax()
    gain = comparison.loc[RUNS["distilbert_crf"], "test F1"] - comparison.loc[RUNS["distilbert_softmax"], "test F1"]
    invalid = int(comparison.loc[RUNS["distilbert_softmax"], "invalid transitions"])
    llm_rows = llm[llm.index.str.contains("zero-shot")]
    llm_best = llm_rows["F1"].idxmax()
    st.title("Named Entity Recognition: Transformer + CRF")
    st.markdown('<div class="subtitle">Entity Annotated Corpus &middot; 8 entity types, BIO labels &middot; '
                'BiLSTM, DistilBERT and BERT-base with a softmax or a CRF output layer &middot; LLM zero-shot baseline</div>',
                unsafe_allow_html=True)
    columns = st.columns(4)
    columns[0].metric("Best test F1", f"{comparison.loc[best, 'test F1']:.3f}", best, delta_color="off", border=True)
    columns[1].metric("CRF gain, DistilBERT", f"+{gain * 100:.1f} pts",
                      f"{comparison.loc[RUNS['distilbert_crf'], 'test F1']:.3f} vs {comparison.loc[RUNS['distilbert_softmax'], 'test F1']:.3f}",
                      delta_color="off", border=True)
    columns[2].metric("Invalid BIO transitions", f"{invalid} → 0", "softmax → CRF (DistilBERT)", delta_color="off", border=True)
    columns[3].metric("LLM zero-shot F1", f"{llm_rows.loc[llm_best, 'F1']:.3f}",
                      f"{llm_best.replace(' (zero-shot)', '')}, 300 sentences", delta_color="off", border=True)


def sidebar():
    with st.sidebar:
        st.markdown("### About")
        st.markdown(
            "- **Data**: 47,575 news sentences, sentence-level split 80/10/10 (seed 42)\n"
            "- **Metric**: entity-level micro F1 (seqeval), at word level\n"
            "- **Extensions**: hand-written CRF layer, LLM zero-shot (Gemini), subword-to-word alignment"
        )
        st.markdown("### Models")
        for name in available_models():
            source = MODELS[name]["source"]
            link = f"[{source}](https://huggingface.co/{source})" if "/" in source and not source.startswith("models") else "local files"
            st.markdown(f"- {name}: {link}")
        st.markdown("### Code")
        st.markdown("[github.com/Darius762/dl-ner](https://github.com/Darius762/dl-ner)")


def demo_tab():
    left, right = st.columns([3, 2])
    with left:
        example = st.selectbox("Example sentence", ["(write your own)"] + EXAMPLES, index=1)
    with right:
        models = available_models()
        defaults = [m for m in ["DistilBERT + softmax", "DistilBERT + CRF"] if m in models]
        chosen = st.multiselect("Models to compare", models, default=defaults,
                                help="BERT-base models are larger (about 430 MB each). BiLSTM models appear only if trained locally.")
    text = st.text_area("Sentence", value="" if example == "(write your own)" else example, height=80,
                        placeholder="Type an English sentence, e.g. a news headline")
    legend()
    tokens = tokenize(text)
    if not tokens or not chosen:
        st.info("Write a sentence and choose at least one model.")
        return
    table = {"word": tokens}
    grid = st.columns(2)
    for k, name in enumerate(chosen):
        tagger = get_tagger(name)
        start = time.perf_counter()
        tags = tagger(tokens)
        elapsed = (time.perf_counter() - start) * 1000
        table[name] = tags
        invalid = count_invalid_transitions(tags)
        status = badge(f"{invalid} invalid transition{'s' if invalid != 1 else ''}", "bad" if invalid else "good")
        with grid[k % 2].container(border=True):
            st.markdown(f'<span class="card-title">{name}</span>{badge(f"{elapsed:.0f} ms on CPU")}{status}', unsafe_allow_html=True)
            st.markdown(highlight(tokens, tags), unsafe_allow_html=True)
    frame = pd.DataFrame(table)
    disagree = frame.drop(columns="word").nunique(axis=1) > 1
    label = f"BIO tags per word ({int(disagree.sum())} word{'s' if disagree.sum() != 1 else ''} where the models disagree)"
    with st.expander(label):
        styled = frame.style.apply(lambda row: ["background-color: #fff4d6" if disagree[row.name] else "" for _ in row], axis=1)
        st.dataframe(styled, hide_index=True, width="stretch")


def results_tab():
    comparison = read_csv("comparison.csv")
    st.markdown("#### All models on the same test set")
    st.caption("4,758 test sentences, one run per model (seed 42). Strict F1 uses the IOB2 scheme; constrained F1 uses Viterbi with hard BIO constraints.")
    columns = ["test P", "test R", "test F1", "macro F1", "strict F1", "invalid transitions", "parameters (M)", "train min"]
    st.dataframe(comparison[columns], width="stretch", column_config={
        **{c: SCORE for c in ["test P", "test R", "test F1", "macro F1", "strict F1"]},
        "invalid transitions": COUNT,
        "parameters (M)": st.column_config.NumberColumn(format="%.1f"),
        "train min": st.column_config.NumberColumn("train (min, T4)", format="%.1f"),
    })
    left, right = st.columns(2)
    with left:
        figure("softmax_vs_crf_f1.png")
    with right:
        figure("invalid_transitions.png")

    st.markdown("#### F1 per entity type")
    st.caption("Columns ordered by frequency in the test set; art, eve and nat have only 35, 23 and 19 test entities.")
    st.dataframe(read_csv("per_class_f1.csv").style.format(precision=3).background_gradient(cmap="Blues", vmin=0, vmax=1), width="stretch")

    st.markdown("#### LLM zero-shot vs fine-tuned models")
    st.caption("Same 300 test sentences (seed 42). The relaxed scores ignore the type or accept overlapping boundaries.")
    llm = read_csv("llm_comparison.csv")
    left, right = st.columns([5, 4])
    with left:
        st.dataframe(llm[["F1", "macro F1", "F1 ignoring type", "F1 overlapping span"]], width="stretch",
                     column_config={c: SCORE for c in llm.columns})
        cost = llm[llm.index.str.contains("zero-shot")][["tokens", "API min"]]
        st.dataframe(cost, width="stretch", column_config={
            "tokens": st.column_config.NumberColumn("total tokens", format="%d"),
            "API min": st.column_config.NumberColumn("API time (min)", format="%.1f"),
        })
    with right:
        figure("llm_vs_finetuned.png")

    with st.expander("Hyperparameters of every run"):
        st.dataframe(read_csv("hyperparameters.csv").astype(object).where(lambda df: df.notna(), "–").astype(str), width="stretch")


def error_tab():
    breakdown = read_csv("error_breakdown.csv")
    st.markdown("#### Entity-level error types")
    st.caption("Every gold entity not predicted exactly is counted once: wrong type, wrong boundary, both, or missed; "
               "predicted entities that overlap no gold entity are spurious.")
    st.dataframe(breakdown, width="stretch", column_config={c: COUNT for c in breakdown.columns})
    left, right = st.columns(2)
    with left:
        figure("error_types.png")
    with right:
        figure("confusion_distilbert_crf.png")

    st.markdown("#### Browse test sentences")
    test = test_set()
    pairs = {f"{RUNS[s]} vs {RUNS[c]}": (s, c) for s, c in
             [("distilbert_softmax", "distilbert_crf"), ("bert_softmax", "bert_crf"), ("bilstm_softmax", "bilstm_crf")]}
    with st.container(border=True):
        top = st.columns([2, 3])
        pair = top[0].selectbox("Models", list(pairs))
        softmax_run, crf_run = pairs[pair]
        softmax_pred, crf_pred = saved_predictions(softmax_run), saved_predictions(crf_run)
        if test is None or softmax_pred is None or crf_pred is None:
            st.info("The sentence browser needs data/splits/ and models/<run>/test_predictions.json (from colab_outputs.zip). "
                    "Showing the saved examples instead.")
            st.markdown(Path("results/error_examples.md").read_text(encoding="utf-8"))
            return
        filters = {
            "softmax invalid": lambda i: count_invalid_transitions(softmax_pred[i]) > 0,
            "softmax ≠ CRF": lambda i: softmax_pred[i] != crf_pred[i],
            "CRF error": lambda i: crf_pred[i] != test[i]["tags"],
            "all": lambda i: True,
        }
        choice = top[1].segmented_control("Show sentences where", list(filters), default="softmax invalid")
        indices = [i for i in range(len(test)) if filters[choice or "all"](i)]
        if not indices:
            st.info("No sentences for this filter.")
            return
        nav = st.columns([1, 3])
        position = nav[0].number_input(f"Sentence (of {len(indices)})", min_value=1, max_value=len(indices), value=1, step=1)
        i = indices[position - 1]
        tokens = test[i]["tokens"]
        legend()
        for name, tags in [("gold", test[i]["tags"]), (RUNS[softmax_run], softmax_pred[i]), (RUNS[crf_run], crf_pred[i])]:
            label, sentence = st.columns([1, 5])
            label.markdown(f'<div class="row-label">{name}</div>', unsafe_allow_html=True)
            sentence.markdown(highlight(tokens, tags), unsafe_allow_html=True)
        with st.expander("BIO tags per word"):
            st.dataframe(pd.DataFrame({"word": tokens, "gold": test[i]["tags"], RUNS[softmax_run]: softmax_pred[i], RUNS[crf_run]: crf_pred[i]}),
                         hide_index=True, width="stretch")


def crf_tab():
    st.markdown("#### Learned CRF transition matrix")
    st.caption("Each cell is the score the CRF adds when label *from* is followed by label *to*: blue is favoured, red is penalised. "
               "Invalid BIO transitions such as O → I-per end up strongly negative.")
    run = st.segmented_control("Model", CRF_RUNS, default="distilbert_crf", format_func=lambda r: RUNS[r]) or "distilbert_crf"
    crf = read_results(run)["crf"]
    apply_style()
    left, right = st.columns([3, 2])
    with left:
        st.pyplot(transitions_figure(crf, RUNS[run], figsize=(6.4, 5.6)), width="stretch")
    with right:
        labels = crf["labels"]
        pairs = pd.DataFrame([(a, b, crf["transitions"][i][j]) for i, a in enumerate(labels) for j, b in enumerate(labels)],
                             columns=["from", "to", "score"])
        score = {"score": st.column_config.NumberColumn(format="%.2f")}
        st.markdown("**Most favoured transitions**")
        st.dataframe(pairs.nlargest(6, "score"), hide_index=True, width="stretch", column_config=score)
        st.markdown("**Most penalised transitions**")
        st.dataframe(pairs.nsmallest(6, "score"), hide_index=True, width="stretch", column_config=score)
        with st.expander("Start scores (first word of a sentence)"):
            starts = pd.DataFrame({"label": labels, "score": crf["start_transitions"]}).sort_values("score", ascending=False)
            st.dataframe(starts, hide_index=True, width="stretch", column_config=score)


sidebar()
header()
demo, results, errors, transitions = st.tabs([":material/edit_note: Demo", ":material/leaderboard: Results",
                                              ":material/troubleshoot: Error analysis", ":material/grid_on: CRF transitions"])
with demo:
    demo_tab()
with results:
    results_tab()
with errors:
    error_tab()
with transitions:
    crf_tab()
