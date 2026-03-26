from collections import defaultdict, Counter
try:
    from hmm_pos_hinglish.preprocessing.build_sentences import load_dataset, build_sentences
    from hmm_pos_hinglish.model.hmm_train import HMMTrainer
    from hmm_pos_hinglish.model.viterbi import ViterbiDecoder
except ImportError:
    from preprocessing.build_sentences import load_dataset, build_sentences
    from model.hmm_train import HMMTrainer
    from model.viterbi import ViterbiDecoder

def most_confusions(true_tags, pred_tags):
    pair_counts = Counter()
    total = 0
    for t, p in zip(true_tags, pred_tags):
        if t != p:
            pair_counts[(t, p)] += 1
        total += 1
    conf_list = []
    for (t, p), c in pair_counts.most_common():
        conf_list.append((t, p, c / total))
    return conf_list

def confusion_matrix(true_tags, pred_tags):
    cm = defaultdict(lambda: defaultdict(int))
    for t, p in zip(true_tags, pred_tags):
        cm[t][p] += 1
    return cm

def run():
    df = load_dataset("hmm_pos_hinglish/data/pos_dataset.csv")
    sentences = build_sentences(df)
    split = int(0.8 * len(sentences))
    train, test = sentences[:split], sentences[split:]

    trainer = HMMTrainer()
    trainer.train(train)
    start_prob, transition_prob, emission_prob, tag_counts = trainer.get_model()

    decoder = ViterbiDecoder(start_prob, transition_prob, emission_prob, tag_counts)

    all_true = []
    all_pred = []
    for sent in test:
        tokens = [t for t, _, _ in sent]
        gt = [p for _, p, _ in sent]
        pr = decoder.decode(tokens)
        all_true.extend(gt)
        all_pred.extend(pr)

    confs = most_confusions(all_true, all_pred)
    for t, p, r in confs[:10]:
        print(f"{t} → {p} ({r:.2%})")

if __name__ == "__main__":
    run()

