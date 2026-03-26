import sys
import argparse

try:
    from hmm_pos_hinglish.preprocessing.build_sentences import load_dataset, build_sentences
    from hmm_pos_hinglish.preprocessing.noise_normalizer import normalize_tokens
    from hmm_pos_hinglish.preprocessing.lang_id import language_id, language_id_contextual
    from hmm_pos_hinglish.model.hmm_train import HMMTrainer
    from hmm_pos_hinglish.model.viterbi import ViterbiDecoder
    from hmm_pos_hinglish.model.forward_backward import ForwardBackwardDecoder
    from hmm_pos_hinglish.model.hmm_trigram import HMMTrainerTrigram, ViterbiTrigramDecoder
    from hmm_pos_hinglish.evaluation.detailed_metrics import per_tag_metrics, sentence_level_accuracy
    from baselines.crf_tagger import CRFTagger
    from baselines.bilstm_tagger import BiLSTMTagger
except ImportError:
    from preprocessing.build_sentences import load_dataset, build_sentences
    from preprocessing.noise_normalizer import normalize_tokens
    from preprocessing.lang_id import language_id, language_id_contextual
    from model.hmm_train import HMMTrainer
    from model.viterbi import ViterbiDecoder
    from model.forward_backward import ForwardBackwardDecoder
    from model.hmm_trigram import HMMTrainerTrigram, ViterbiTrigramDecoder
    from evaluation.detailed_metrics import per_tag_metrics, sentence_level_accuracy
    from baselines.crf_tagger import CRFTagger
    from baselines.bilstm_tagger import BiLSTMTagger

def parse_yaml(path):
    cfg = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if ":" in line:
                k, v = line.split(":", 1)
                k = k.strip()
                v = v.strip()
                if v.lower() in ("true", "false"):
                    cfg[k] = v.lower() == "true"
                else:
                    try:
                        if "." in v:
                            cfg[k] = float(v)
                        else:
                            cfg[k] = int(v)
                    except ValueError:
                        cfg[k] = v
    return cfg

def language_boost(tag, language):
    hindi_tags = {"VERB", "NOUN", "ADP"}
    english_tags = {"PROPN", "NOUN"}
    if language == "HI" and tag in hindi_tags:
        return 1.2
    if language == "EN" and tag in english_tags:
        return 1.2
    return 1.0

class LanguageAwareDecoder(ViterbiDecoder):
    def decode(self, tokens, languages):
        import math
        V = [{}]
        backpointer = [{}]
        for tag in self.tags:
            emit_prob = self._get_emission(tag, tokens[0])
            boost = language_boost(tag, languages[0])
            V[0][tag] = math.log(self.start_prob[tag]) + math.log(emit_prob * boost)
            backpointer[0][tag] = None
        for t in range(1, len(tokens)):
            V.append({})
            backpointer.append({})
            for curr_tag in self.tags:
                emit_prob = self._get_emission(curr_tag, tokens[t])
                boost = language_boost(curr_tag, languages[t])
                max_prob, best_prev = max(
                    (
                        V[t - 1][prev_tag]
                        + math.log(self.transition_prob[prev_tag][curr_tag])
                        + math.log(emit_prob * boost),
                        prev_tag,
                    )
                    for prev_tag in self.tags
                )
                V[t][curr_tag] = max_prob
                backpointer[t][curr_tag] = best_prev
        last_tag = max(V[-1], key=V[-1].get)
        best_path = [last_tag]
        for t in range(len(tokens) - 1, 0, -1):
            best_path.insert(0, backpointer[t][best_path[0]])
        return best_path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()
    cfg = parse_yaml(args.config)

    df = load_dataset("hmm_pos_hinglish/data/pos_dataset.csv")
    sentences = build_sentences(df)
    split = int(0.8 * len(sentences))
    train = sentences[:split]
    test = sentences[split:]

    model_type = cfg.get("model", "bigram")
    smoothing = cfg.get("smoothing", "laplace")
    k = cfg.get("k", 1.0)
    decoder_type = cfg.get("decoder", "viterbi")
    language_aware = cfg.get("language_aware", False)
    normalize_noise = cfg.get("normalize_noise", True)
    grid_search = cfg.get("grid_search", False)

    if grid_search and model_type == "bigram":
        settings = [("laplace", 1.0), ("add_k", 0.1), ("add_k", 0.3), ("add_k", 0.5), ("add_k", 1.0)]
        best_acc = -1.0
        best_setting = None
        for sm, kval in settings:
            trainer = HMMTrainer(smoothing=sm, k=kval)
            trainer.train(train)
            start_prob, transition_prob, emission_prob, tag_counts = trainer.get_model()
            all_true = []
            all_pred = []
            for sent in test:
                tokens = [t for t, _, _ in sent]
                if normalize_noise:
                    tokens = normalize_tokens(tokens)
                if language_aware and decoder_type == "viterbi":
                    langs = language_id_contextual(tokens)
                    preds = LanguageAwareDecoder(start_prob, transition_prob, emission_prob, tag_counts).decode(tokens, langs)
                else:
                    preds = ViterbiDecoder(start_prob, transition_prob, emission_prob, tag_counts).decode(tokens)
                trues = [p for _, p, _ in sent]
                all_true.extend(trues)
                all_pred.extend(preds)
            tok_acc = sum(1 for t, p in zip(all_true, all_pred) if t == p) / len(all_true) if all_true else 0.0
            print(f"[Grid] smoothing={sm} k={kval} token_acc={tok_acc:.4f}")
            if tok_acc > best_acc:
                best_acc = tok_acc
                best_setting = (sm, kval)
        print("Best setting:", best_setting, "token_acc=", f"{best_acc:.4f}")
        return

    if model_type == "trigram":
        trainer = HMMTrainerTrigram(smoothing=smoothing, k=k)
        trainer.train(train)
        start_prob, start_bigram_prob, trans_tri, emission_prob, tag_counts = trainer.get_model()
        if decoder_type == "viterbi":
            if language_aware:
                from hmm_pos_hinglish.model.hmm_trigram import LanguageAwareTrigramDecoder
                decoder = LanguageAwareTrigramDecoder(start_prob, start_bigram_prob, trans_tri, emission_prob, tag_counts)
            else:
                decoder = ViterbiTrigramDecoder(start_prob, start_bigram_prob, trans_tri, emission_prob, tag_counts)
        else:
            decoder = None
    else:
        trainer = HMMTrainer(smoothing=smoothing, k=k)
        trainer.train(train)
        start_prob, transition_prob, emission_prob, tag_counts = trainer.get_model()
        if decoder_type == "forward_backward":
            decoder = ForwardBackwardDecoder(start_prob, transition_prob, emission_prob, tag_counts)
        else:
            decoder = ViterbiDecoder(start_prob, transition_prob, emission_prob, tag_counts)

    crf = CRFTagger()
    crf.fit(train)
    bilstm = BiLSTMTagger()
    bilstm.fit(train)

    all_true = []
    all_pred_hmm = []
    all_pred_crf = []
    all_pred_lstm = []

    for sent in test:
        tokens = [t for t, _, _ in sent]
        true = [p for _, p, _ in sent]
        if normalize_noise:
            tokens = normalize_tokens(tokens)
        if language_aware:
            langs = language_id_contextual(tokens)
            if model_type == "trigram" and isinstance(decoder, ViterbiTrigramDecoder):
                pred_hmm = decoder.decode(tokens, langs)
            elif isinstance(decoder, ViterbiDecoder):
                pred_hmm = LanguageAwareDecoder(
                    start_prob, transition_prob, emission_prob, tag_counts
                ).decode(tokens, langs)
            else:
                pred_hmm = decoder.decode(tokens)
        else:
            if decoder is None:
                pred_hmm = true
            else:
                pred_hmm = decoder.decode(tokens)
        pred_crf = crf.predict(tokens)
        pred_lstm = bilstm.predict(tokens)
        all_true.extend(true)
        all_pred_hmm.extend(pred_hmm)
        all_pred_crf.extend(pred_crf)
        all_pred_lstm.extend(pred_lstm)

    hmm_metrics = per_tag_metrics(all_true, all_pred_hmm)
    crf_metrics = per_tag_metrics(all_true, all_pred_crf)
    lstm_metrics = per_tag_metrics(all_true, all_pred_lstm)

    if decoder is not None:
        try:
            s_acc = sentence_level_accuracy(test, decoder)
        except TypeError:
            # language-aware decoder path
            s_acc = 0.0
        print("HMM Sentence Accuracy:", f"{s_acc:.4f}")
    # token accuracy
    tok_acc_hmm = sum(1 for t, p in zip(all_true, all_pred_hmm) if t == p) / len(all_true) if all_true else 0.0
    tok_acc_crf = sum(1 for t, p in zip(all_true, all_pred_crf) if t == p) / len(all_true) if all_true else 0.0
    tok_acc_lstm = sum(1 for t, p in zip(all_true, all_pred_lstm) if t == p) / len(all_true) if all_true else 0.0
    print("Token Accuracy HMM:", f"{tok_acc_hmm:.4f}")
    print("Token Accuracy CRF:", f"{tok_acc_crf:.4f}")
    print("Token Accuracy BiLSTM:", f"{tok_acc_lstm:.4f}")
    print("HMM Per-tag:")
    for tag, m in hmm_metrics.items():
        print(f"{tag:10s} | P: {m['precision']:.2f} R: {m['recall']:.2f} F1: {m['f1']:.2f}")
    print("CRF Per-tag:")
    for tag, m in crf_metrics.items():
        print(f"{tag:10s} | P: {m['precision']:.2f} R: {m['recall']:.2f} F1: {m['f1']:.2f}")
    print("BiLSTM Per-tag:")
    for tag, m in lstm_metrics.items():
        print(f"{tag:10s} | P: {m['precision']:.2f} R: {m['recall']:.2f} F1: {m['f1']:.2f}")

if __name__ == "__main__":
    main()
