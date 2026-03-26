try:
    from preprocessing.build_sentences import load_dataset, build_sentences
    from model.hmm_train import HMMTrainer
    from model.viterbi import ViterbiDecoder
except ImportError:
    from hmm_pos_hinglish.preprocessing.build_sentences import load_dataset, build_sentences
    from hmm_pos_hinglish.model.hmm_train import HMMTrainer
    from hmm_pos_hinglish.model.viterbi import ViterbiDecoder


def language_boost(tag, language):
    """
    Heuristic language-aware boost
    """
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
            emit_prob = self.emission_prob[tag].get(tokens[0], self.epsilon)
            boost = language_boost(tag, languages[0])
            V[0][tag] = math.log(self.start_prob[tag]) + math.log(emit_prob * boost)
            backpointer[0][tag] = None

        for t in range(1, len(tokens)):
            V.append({})
            backpointer.append({})

            for curr_tag in self.tags:
                emit_prob = self.emission_prob[curr_tag].get(tokens[t], self.epsilon)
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


if __name__ == "__main__":
    # Load data
    csv_path = "data/pos_dataset.csv"
    df = load_dataset(csv_path)
    sentences = build_sentences(df)

    # Train-test split
    split = int(len(sentences) * 0.8)
    train_sentences = sentences[:split]
    test_sentences = sentences[split:]

    # Train model
    trainer = HMMTrainer()
    trainer.train(train_sentences)
    start_prob, transition_prob, emission_prob, tag_counts = trainer.get_model()

    baseline_decoder = ViterbiDecoder(
        start_prob, transition_prob, emission_prob, tag_counts
    )

    language_decoder = LanguageAwareDecoder(
        start_prob, transition_prob, emission_prob, tag_counts
    )

    baseline_correct = 0
    language_correct = 0
    total = 0

    for sentence in test_sentences:
        tokens = [t for t, _, _ in sentence]
        languages = [l for _, _, l in sentence]
        true_tags = [p for _, p, _ in sentence]

        pred_base = baseline_decoder.decode(tokens)
        pred_lang = language_decoder.decode(tokens, languages)

        for tb, tl, gt in zip(pred_base, pred_lang, true_tags):
            total += 1
            if tb == gt:
                baseline_correct += 1
            if tl == gt:
                language_correct += 1

    print(f"Baseline Accuracy: {baseline_correct / total:.4f}")
    print(f"Language-Aware Accuracy: {language_correct / total:.4f}")
