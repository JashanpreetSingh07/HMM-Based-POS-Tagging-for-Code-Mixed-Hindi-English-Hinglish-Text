import math
try:
    from preprocessing.build_sentences import load_dataset, build_sentences
    from model.hmm_train import HMMTrainer
except ImportError:
    from hmm_pos_hinglish.preprocessing.build_sentences import load_dataset, build_sentences
    from hmm_pos_hinglish.model.hmm_train import HMMTrainer


class ViterbiDecoder:
    def __init__(self, start_prob, transition_prob, emission_prob, tag_counts):
        self.start_prob = start_prob
        self.transition_prob = transition_prob
        self.emission_prob = emission_prob
        self.tag_counts = tag_counts
        self.tags = list(tag_counts.keys())

        # small probability for unseen emissions
        self.epsilon = 1e-8
        total_tags = sum(self.tag_counts.values()) if self.tag_counts else 1
        self.tag_prior = {
            t: (self.tag_counts[t] / total_tags) for t in self.tags
        }

    def _is_numeric(self, token):
        import re
        return bool(re.fullmatch(r"\d+(\.\d+)?", token))

    def _is_punct(self, token):
        import re
        return bool(re.fullmatch(r"[^\w\s]", token, flags=re.UNICODE))

    def _oov_emit(self, tag, token):
        w = token.lower()
        base = self.epsilon
        prior = self.tag_prior.get(tag, 1e-3)
        score = base
        if self._is_punct(token):
            if tag == "PUNCT":
                score = 1e-2
        elif self._is_numeric(token):
            if tag in ("NUM", "SYM"):
                score = 1e-2
        elif w in ("ko","me","mein","se","par","ka","ki","ke"):
            if tag == "ADP":
                score = 6e-3
        elif w in ("tu","tum","aap","ap","mai","main","me","mein","hum","ham"):
            if tag == "PRON":
                score = 8e-3
        elif token[:1].isupper():
            if tag in ("PROPN", "NOUN"):
                score = 5e-3
        elif w.endswith("ing"):
            if tag in ("VERB", "NOUN"):
                score = 5e-3
        elif w.endswith("ed"):
            if tag == "VERB":
                score = 4e-3
        elif w.endswith("ly"):
            if tag == "ADV":
                score = 4e-3
        elif w.endswith("wala") or w.endswith("waala"):
            if tag in ("NOUN", "ADJ"):
                score = 4e-3
        elif w in ("hai","h","ho","hona","thi","tha"):
            if tag in ("AUX","VERB"):
                score = 5e-3
        elif w == "nahi":
            if tag in ("PART_NEG","PART"):
                score = 5e-3
        return max(base, score * prior)

    def _get_emission(self, tag, token):
        try:
            from resources.tag_lexicon import LEXICON
        except ImportError:
            LEXICON = {}
        w = token.lower()
        if w in LEXICON:
            return 1e-1 if LEXICON[w] == tag else max(self.epsilon * 0.1, self.epsilon)
        return self.emission_prob[tag].get(token, self._oov_emit(tag, token))

    def decode(self, tokens):
        """
        Viterbi decoding for a single sentence
        """
        V = [{}]
        backpointer = [{}]

        # Initialization
        for tag in self.tags:
            emit_prob = self._get_emission(tag, tokens[0])
            V[0][tag] = math.log(self.start_prob[tag]) + math.log(emit_prob)
            backpointer[0][tag] = None

        # Recursion
        for t in range(1, len(tokens)):
            V.append({})
            backpointer.append({})

            for curr_tag in self.tags:
                emit_prob = self._get_emission(curr_tag, tokens[t])
                max_prob, best_prev = max(
                    (
                        V[t - 1][prev_tag]
                        + math.log(self.transition_prob[prev_tag][curr_tag])
                        + math.log(emit_prob),
                        prev_tag,
                    )
                    for prev_tag in self.tags
                )

                V[t][curr_tag] = max_prob
                backpointer[t][curr_tag] = best_prev

        # Termination
        last_tag = max(V[-1], key=V[-1].get)

        # Backtracking
        best_path = [last_tag]
        for t in range(len(tokens) - 1, 0, -1):
            best_path.insert(0, backpointer[t][best_path[0]])

        return best_path


if __name__ == "__main__":
    # Train HMM first
    csv_path = "data/pos_dataset.csv"
    df = load_dataset(csv_path)
    sentences = build_sentences(df)

    trainer = HMMTrainer()
    trainer.train(sentences)

    start_prob, transition_prob, emission_prob, tag_counts = trainer.get_model()

    decoder = ViterbiDecoder(
        start_prob, transition_prob, emission_prob, tag_counts
    )

    # Test sentence (token only)
    test_sentence = ["CM", "yogii", "bole", ",", "to", "bhai", "bhi", "kya", "hi", "karega", "?"]
    Mayank = ["main", "hero", "hoon", "."]
    predicted_tags = decoder.decode(test_sentence)
    predicted_Mayank = decoder.decode(Mayank)

    print("Sentence:", test_sentence)
    print("Predicted POS:", predicted_tags)
    print("Sentence:", Mayank)
    print("Predicted POS:", predicted_Mayank)
