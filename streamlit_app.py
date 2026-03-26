import streamlit as st
import pandas as pd
import re
from pathlib import Path
from hmm_pos_hinglish.preprocessing.build_sentences import load_dataset, build_sentences
from hmm_pos_hinglish.model.hmm_train import HMMTrainer
from hmm_pos_hinglish.model.viterbi import ViterbiDecoder
from hmm_pos_hinglish.preprocessing.noise_normalizer import normalize_tokens
from hmm_pos_hinglish.model.forward_backward import ForwardBackwardDecoder
from hmm_pos_hinglish.preprocessing.lang_id import language_id, script_id, language_id_contextual
from hmm_pos_hinglish.evaluation.detailed_metrics import per_tag_metrics, confusion_matrix, sentence_level_accuracy
from hmm_pos_hinglish.model.language_decoder import LanguageAwareDecoder

@st.cache_resource
def get_decoder(smoothing="laplace", k=1.0, decoder_type="viterbi"):
    csv_path = Path(__file__).parent / "hmm_pos_hinglish" / "data" / "pos_dataset.csv"
    df = load_dataset(str(csv_path))
    sentences = build_sentences(df)
    trainer = HMMTrainer(smoothing=smoothing, k=k)
    trainer.train(sentences)
    start_prob, transition_prob, emission_prob, tag_counts = trainer.get_model()
    if decoder_type == "forward_backward":
        return ForwardBackwardDecoder(start_prob, transition_prob, emission_prob, tag_counts)
    return ViterbiDecoder(start_prob, transition_prob, emission_prob, tag_counts)

def tokenize(text):
    return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)

@st.cache_resource
def get_sentences_data():
    csv_path = Path(__file__).parent / "hmm_pos_hinglish" / "data" / "pos_dataset.csv"
    df = load_dataset(str(csv_path))
    return build_sentences(df)

st.set_page_config(page_title="Hinglish POS Tagger", layout="centered")
st.title("Hinglish POS Tagger")

smoothing = st.selectbox("Smoothing", ["laplace", "add_k", "good_turing"], index=0)
k_val = 1.0
if smoothing == "add_k":
    k_val = st.number_input("Add-k value", min_value=0.0, value=1.0, step=0.1)
decoder_sel = st.selectbox("Decoder", ["viterbi", "forward_backward"], index=0)
normalize = st.checkbox("Normalize noise", value=True)
use_lang_aware = st.checkbox("Use language-aware decoding", value=True)
use_context_lang = st.checkbox("Use contextual language-ID", value=True)
use_meaning_aware = st.checkbox("Use meaning-aware boosts", value=True)

decoder = get_decoder(smoothing, k_val, decoder_sel)

tab1, tab2, tab3 = st.tabs(["Tagging", "Probabilities", "Dataset Eval"])

with tab1:
    text = st.text_area("Enter Hinglish sentence", "CM yogii bole , to bhai bhi kya hi karega ?")
    if st.button("Tag POS", key="tag_btn"):
        tokens_raw = tokenize(text)
        tokens = tokens_raw[:]
        if normalize:
            tokens = normalize_tokens(tokens)
        if len(tokens) == 0:
            st.warning("Please enter a non-empty sentence.")
        else:
            if use_context_lang:
                langs = language_id_contextual(tokens)
            else:
                langs = language_id(tokens)
            if use_lang_aware and decoder_sel == "viterbi":
                tags = LanguageAwareDecoder(
                    decoder.start_prob,
                    decoder.transition_prob,
                    decoder.emission_prob,
                    decoder.tag_counts,
                ).decode(tokens, langs)
            else:
                tags = decoder.decode(tokens)
            scripts = script_id(tokens)
            st.session_state["last_tokens"] = tokens
            st.session_state["last_tags"] = tags
            st.session_state["last_langs"] = langs
            st.session_state["last_scripts"] = scripts
            if decoder_sel == "forward_backward":
                try:
                    st.session_state["last_marginals"] = decoder.marginals(tokens)
                except Exception:
                    st.session_state["last_marginals"] = None
            df_out = pd.DataFrame({"token": tokens, "lang": langs, "script": scripts, "pos": tags})
            st.dataframe(df_out, use_container_width=True)
            tag_counts_df = pd.Series(tags).value_counts().rename_axis("tag").reset_index(name="count")
            st.subheader("Tag Distribution")
            st.bar_chart(tag_counts_df.set_index("tag"))
            lang_counts_df = pd.Series(langs).value_counts().rename_axis("lang").reset_index(name="count")
            st.subheader("Language Distribution")
            st.bar_chart(lang_counts_df.set_index("lang"))
            sentences = get_sentences_data()
            matched = None
            for s in sentences:
                s_tokens = [t for t, _, _ in s]
                if s_tokens == tokens_raw:
                    matched = s
                    break
            if matched:
                true_tags = [p for _, p, _ in matched]
                pred_tags = decoder.decode(tokens_raw if not normalize else normalize_tokens(tokens_raw))
                acc = sum(1 for a, b in zip(true_tags, pred_tags) if a == b) / len(true_tags) if true_tags else 0.0
                m = per_tag_metrics(true_tags, pred_tags)
                tags_list = list(m.keys())
                macro_p = sum(m[t]["precision"] for t in tags_list) / len(tags_list) if tags_list else 0.0
                macro_r = sum(m[t]["recall"] for t in tags_list) / len(tags_list) if tags_list else 0.0
                macro_f1 = sum(m[t]["f1"] for t in tags_list) / len(tags_list) if tags_list else 0.0
                cols = st.columns(4)
                cols[0].metric("Sentence Acc", f"{acc:.4f}")
                cols[1].metric("Precision", f"{macro_p:.4f}")
                cols[2].metric("Recall", f"{macro_r:.4f}")
                cols[3].metric("F1", f"{macro_f1:.4f}")
            trainer_eval = HMMTrainer(smoothing=smoothing, k=k_val)
            split = int(0.8 * len(sentences))
            train_sentences = sentences[:split]
            test_sentences = sentences[split:]
            trainer_eval.train(train_sentences)
            s_prob, t_prob, e_prob, tags_counts = trainer_eval.get_model()
            if use_lang_aware and decoder_sel == "viterbi":
                dec_eval = LanguageAwareDecoder(s_prob, t_prob, e_prob, tags_counts)
            else:
                dec_eval = ForwardBackwardDecoder(s_prob, t_prob, e_prob, tags_counts) if decoder_sel == "forward_backward" else ViterbiDecoder(s_prob, t_prob, e_prob, tags_counts)
            all_true = []
            all_pred = []
            for s in test_sentences:
                toks = [t for t, _, _ in s]
                if normalize:
                    toks = normalize_tokens(toks)
                trues = [p for _, p, _ in s]
                if use_lang_aware and decoder_sel == "viterbi":
                    langs_eval = language_id_contextual(toks) if use_context_lang else language_id(toks)
                    preds = dec_eval.decode(toks, langs_eval)
                else:
                    preds = dec_eval.decode(toks)
                all_true.extend(trues)
                all_pred.extend(preds)
            overall_metrics = per_tag_metrics(all_true, all_pred)
            macro_p_o = sum(v["precision"] for v in overall_metrics.values()) / len(overall_metrics) if overall_metrics else 0.0
            macro_r_o = sum(v["recall"] for v in overall_metrics.values()) / len(overall_metrics) if overall_metrics else 0.0
            macro_f1_o = sum(v["f1"] for v in overall_metrics.values()) / len(overall_metrics) if overall_metrics else 0.0
            s_acc = sentence_level_accuracy(test_sentences, dec_eval)
            token_acc = sum(1 for a, b in zip(all_true, all_pred) if a == b) / len(all_true) if all_true else 0.0
            st.subheader("Model Metrics")
            cols2 = st.columns(4)
            cols2[0].metric("Token Acc", f"{token_acc:.4f}")
            cols2[1].metric("Macro P", f"{macro_p_o:.4f}")
            cols2[2].metric("Macro R", f"{macro_r_o:.4f}")
            cols2[3].metric("Macro F1", f"{macro_f1_o:.4f}")
            st.metric("Sentence Acc", f"{s_acc:.4f}")

with tab2:
    if "last_tokens" in st.session_state and "last_tags" in st.session_state:
        tokens = st.session_state["last_tokens"]
        if decoder_sel == "forward_backward" and st.session_state.get("last_marginals") is not None:
            m = st.session_state["last_marginals"]
            rows = []
            for i, token in enumerate(tokens):
                for tag, prob in m[i].items():
                    rows.append({"token": f"{i}:{token}", "tag": tag, "prob": prob})
            df_heat = pd.DataFrame(rows)
            st.subheader("Tag Probability Heatmap")
            st.vega_lite_chart(
                df_heat,
                {
                    "mark": "rect",
                    "encoding": {
                        "x": {"field": "token", "type": "nominal"},
                        "y": {"field": "tag", "type": "nominal"},
                        "color": {"field": "prob", "type": "quantitative"},
                    },
                },
                use_container_width=True,
            )
            token_options = [f"{i}:{t}" for i, t in enumerate(tokens)]
            sel = st.selectbox("Select token", token_options)
            idx = int(sel.split(":")[0])
            df_bar = pd.DataFrame({"tag": list(m[idx].keys()), "prob": list(m[idx].values())}).sort_values("prob", ascending=False)
            st.subheader("Selected Token Tag Probabilities")
            st.bar_chart(df_bar.set_index("tag"))
        else:
            st.info("Switch decoder to forward_backward to view probability charts.")
    else:
        st.info("Tag a sentence first in the Tagging tab.")

with tab3:
    eval_norm = st.checkbox("Normalize noise during evaluation", value=True, key="eval_norm")
    if st.button("Run Evaluation", key="eval_btn"):
        csv_path = Path(__file__).parent / "hmm_pos_hinglish" / "data" / "pos_dataset.csv"
        df = load_dataset(str(csv_path))
        sentences = build_sentences(df)
        split = int(len(sentences) * 0.8)
        train_sentences = sentences[:split]
        test_sentences = sentences[split:]
        trainer = HMMTrainer(smoothing=smoothing, k=k_val)
        trainer.train(train_sentences)
        start_prob, transition_prob, emission_prob, tag_counts = trainer.get_model()
        dec_eval = ForwardBackwardDecoder(start_prob, transition_prob, emission_prob, tag_counts) if decoder_sel == "forward_backward" else ViterbiDecoder(start_prob, transition_prob, emission_prob, tag_counts)
        all_true = []
        all_pred = []
        for sentence in test_sentences:
            toks = [t for t, _, _ in sentence]
            if eval_norm and normalize:
                toks = normalize_tokens(toks)
            trues = [p for _, p, _ in sentence]
            preds = dec_eval.decode(toks)
            all_true.extend(trues)
            all_pred.extend(preds)
        s_acc = sentence_level_accuracy(test_sentences, dec_eval)
        st.subheader("Sentence-level Accuracy")
        st.metric("Accuracy", f"{s_acc:.4f}")
        metrics = per_tag_metrics(all_true, all_pred)
        df_f1 = pd.DataFrame({"tag": list(metrics.keys()), "F1": [v["f1"] for v in metrics.values()]}).sort_values("F1", ascending=False)
        st.subheader("Per-tag F1 Scores")
        st.bar_chart(df_f1.set_index("tag"))
        cm = confusion_matrix(all_true, all_pred)
        pairs = []
        total = len(all_true)
        for t in cm:
            for p in cm[t]:
                if t != p:
                    pairs.append({"true": t, "pred": p, "rate": cm[t][p] / total})
        df_conf = pd.DataFrame(pairs).sort_values("rate", ascending=False).head(10)
        st.subheader("Top Confusions")
        st.dataframe(df_conf, use_container_width=True)
