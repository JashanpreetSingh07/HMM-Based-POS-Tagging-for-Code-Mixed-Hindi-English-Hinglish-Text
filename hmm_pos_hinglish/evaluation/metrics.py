from collections import defaultdict
try:
    from preprocessing.build_sentences import load_dataset, build_sentences
    from model.hmm_train import HMMTrainer
    from model.viterbi import ViterbiDecoder
except ImportError:
    from hmm_pos_hinglish.preprocessing.build_sentences import load_dataset, build_sentences
    from hmm_pos_hinglish.model.hmm_train import HMMTrainer
    from hmm_pos_hinglish.model.viterbi import ViterbiDecoder


def train_test_split(sentences, split_ratio=0.8):
    split_idx = int(len(sentences) * split_ratio)
    return sentences[:split_idx], sentences[split_idx:]


def evaluate(true_tags, pred_tags):
    correct = 0
    total = 0

    tag_tp = defaultdict(int)
    tag_fp = defaultdict(int)
    tag_fn = defaultdict(int)

    for t, p in zip(true_tags, pred_tags):
        total += 1
        if t == p:
            correct += 1
            tag_tp[t] += 1
        else:
            tag_fp[p] += 1
            tag_fn[t] += 1

    accuracy = correct / total if total > 0 else 0.0

    metrics = {}
    for tag in set(list(tag_tp.keys()) + list(tag_fp.keys()) + list(tag_fn.keys())):
        tp = tag_tp[tag]
        fp = tag_fp[tag]
        fn = tag_fn[tag]

        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )

        metrics[tag] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    return accuracy, metrics


if __name__ == "__main__":
    # Load dataset
    csv_path = "data/pos_dataset.csv"
    df = load_dataset(csv_path)
    sentences = build_sentences(df)

    # Train-test split
    train_sentences, test_sentences = train_test_split(sentences)

    # Train HMM
    trainer = HMMTrainer()
    trainer.train(train_sentences)

    start_prob, transition_prob, emission_prob, tag_counts = trainer.get_model()

    decoder = ViterbiDecoder(
        start_prob, transition_prob, emission_prob, tag_counts
    )

    # Evaluation
    all_true_tags = []
    all_pred_tags = []

    for sentence in test_sentences:
        tokens = [token for token, _, _ in sentence]
        true_tags = [tag for _, tag, _ in sentence]

        pred_tags = decoder.decode(tokens)

        all_true_tags.extend(true_tags)
        all_pred_tags.extend(pred_tags)

    accuracy, tag_metrics = evaluate(all_true_tags, all_pred_tags)

    print(f"\nToken-level Accuracy: {accuracy:.4f}\n")

    print("Per-tag Metrics:")
    for tag, scores in tag_metrics.items():
        print(
            f"{tag:10s} | "
            f"P: {scores['precision']:.2f} "
            f"R: {scores['recall']:.2f} "
            f"F1: {scores['f1']:.2f}"
        )
