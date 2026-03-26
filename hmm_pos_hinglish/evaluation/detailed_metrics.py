from collections import defaultdict
try:
    from hmm_pos_hinglish.preprocessing.build_sentences import load_dataset, build_sentences
    from hmm_pos_hinglish.preprocessing.lang_id import language_id, language_id_contextual
    from hmm_pos_hinglish.model.hmm_train import HMMTrainer
    from hmm_pos_hinglish.model.viterbi import ViterbiDecoder
except ImportError:
    from preprocessing.build_sentences import load_dataset, build_sentences
    from preprocessing.lang_id import language_id, language_id_contextual
    from model.hmm_train import HMMTrainer
    from model.viterbi import ViterbiDecoder

def per_tag_metrics(true_tags, pred_tags):
    tag_tp = defaultdict(int)
    tag_fp = defaultdict(int)
    tag_fn = defaultdict(int)
    for t, p in zip(true_tags, pred_tags):
        if t == p:
            tag_tp[t] += 1
        else:
            tag_fp[p] += 1
            tag_fn[t] += 1
    metrics = {}
    tags = set(list(tag_tp.keys()) + list(tag_fp.keys()) + list(tag_fn.keys()))
    for tag in tags:
        tp = tag_tp[tag]
        fp = tag_fp[tag]
        fn = tag_fn[tag]
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        metrics[tag] = {"precision": precision, "recall": recall, "f1": f1}
    return metrics

def confusion_matrix(true_tags, pred_tags):
    cm = defaultdict(lambda: defaultdict(int))
    for t, p in zip(true_tags, pred_tags):
        cm[t][p] += 1
    return cm

def sentence_level_accuracy(sentences, decoder):
    correct = 0
    total = 0
    for sent in sentences:
        tokens = [t for t, _, _ in sent]
        true = [p for _, p, _ in sent]
        try:
            pred = decoder.decode(tokens)
        except TypeError:
            try:
                langs = language_id_contextual(tokens)
            except Exception:
                langs = language_id(tokens)
            pred = decoder.decode(tokens, langs)
        total += 1
        if pred == true:
            correct += 1
    return correct / total if total > 0 else 0.0

def run():
    df = load_dataset("hmm_pos_hinglish/data/pos_dataset.csv")
    sentences = build_sentences(df)
    split = int(0.8 * len(sentences))
    train = sentences[:split]
    test = sentences[split:]

    trainer = HMMTrainer()
    trainer.train(train)

    start_prob, transition_prob, emission_prob, tag_counts = trainer.get_model()
    decoder = ViterbiDecoder(start_prob, transition_prob, emission_prob, tag_counts)

    all_true = []
    all_pred = []
    for sent in test:
        tokens = [t for t, _, _ in sent]
        true = [p for _, p, _ in sent]
        pred = decoder.decode(tokens)
        all_true.extend(true)
        all_pred.extend(pred)

    metrics = per_tag_metrics(all_true, all_pred)
    cm = confusion_matrix(all_true, all_pred)
    s_acc = sentence_level_accuracy(test, decoder)

    print("Sentence-level Accuracy:", f"{s_acc:.4f}")
    print("Per-tag Metrics:")
    for tag, m in metrics.items():
        print(f"{tag:10s} | P: {m['precision']:.2f} R: {m['recall']:.2f} F1: {m['f1']:.2f}")
    print("Top Confusions:")
    pairs = []
    total = len(all_true)
    for t in cm:
        for p in cm[t]:
            if t != p:
                pairs.append((t, p, cm[t][p] / total))
    for t, p, r in sorted(pairs, key=lambda x: x[2], reverse=True)[:10]:
        print(f"{t} → {p} ({r:.2%})")

if __name__ == "__main__":
    run()
