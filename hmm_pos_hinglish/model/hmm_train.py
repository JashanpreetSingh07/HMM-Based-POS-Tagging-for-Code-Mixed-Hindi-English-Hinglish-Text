from collections import defaultdict
try:
    from preprocessing.build_sentences import load_dataset, build_sentences
except ImportError:
    from hmm_pos_hinglish.preprocessing.build_sentences import load_dataset, build_sentences


class HMMTrainer:
    def __init__(self, smoothing="laplace", k=1.0):
        self.start_counts = defaultdict(int)
        self.transition_counts = defaultdict(lambda: defaultdict(int))
        self.emission_counts = defaultdict(lambda: defaultdict(int))
        self.tag_counts = defaultdict(int)

        self.start_prob = {}
        self.transition_prob = {}
        self.emission_prob = {}
        self.smoothing = smoothing
        self.k = k

    def train(self, sentences):
        """
        Estimate HMM parameters from training sentences
        """
        for sentence in sentences:
            if not sentence:
                continue

            # Start probability
            first_tag = sentence[0][1]
            self.start_counts[first_tag] += 1

            prev_tag = None

            for token, tag, lang in sentence:
                self.tag_counts[tag] += 1
                self.emission_counts[tag][token] += 1

                if prev_tag is not None:
                    self.transition_counts[prev_tag][tag] += 1

                prev_tag = tag

        self._compute_probabilities()

    def _compute_probabilities(self):
        tags = list(self.tag_counts.keys())
        num_tags = len(tags)

        total_starts = sum(self.start_counts.values())
        if self.smoothing == "add_k":
            for tag in tags:
                self.start_prob[tag] = (self.start_counts[tag] + float(self.k)) / (
                    total_starts + float(self.k) * num_tags
                )
        elif self.smoothing == "good_turing":
            from .smoothing import good_turing_adjustments
            adjusted, total_adj = good_turing_adjustments(self.start_counts)
            for tag in tags:
                self.start_prob[tag] = adjusted[tag] / total_adj if total_adj > 0 else 0.0
        else:
            for tag in tags:
                self.start_prob[tag] = (self.start_counts[tag] + 1.0) / (
                    total_starts + float(num_tags)
                )

        # TRANSITION probabilities
        for prev_tag in tags:
            self.transition_prob[prev_tag] = {}
            total_transitions = sum(self.transition_counts[prev_tag].values())

            if self.smoothing == "add_k":
                for curr_tag in tags:
                    self.transition_prob[prev_tag][curr_tag] = (
                        self.transition_counts[prev_tag][curr_tag] + float(self.k)
                    ) / (total_transitions + float(self.k) * num_tags)
            elif self.smoothing == "good_turing":
                from .smoothing import good_turing_adjustments
                adjusted, total_adj = good_turing_adjustments(self.transition_counts[prev_tag])
                for curr_tag in tags:
                    denom = total_adj if total_adj > 0 else 1.0
                    self.transition_prob[prev_tag][curr_tag] = adjusted.get(curr_tag, 0.0) / denom
            else:
                for curr_tag in tags:
                    self.transition_prob[prev_tag][curr_tag] = (
                        self.transition_counts[prev_tag][curr_tag] + 1.0
                    ) / (total_transitions + float(num_tags))

        # EMISSION probabilities
        for tag in tags:
            self.emission_prob[tag] = {}
            total_emissions = sum(self.emission_counts[tag].values())
            vocab_size = len(self.emission_counts[tag])

            if self.smoothing == "add_k":
                for word in self.emission_counts[tag]:
                    self.emission_prob[tag][word] = (
                        self.emission_counts[tag][word] + float(self.k)
                    ) / (total_emissions + float(self.k) * max(vocab_size, 1))
            elif self.smoothing == "good_turing":
                from .smoothing import good_turing_adjustments
                adjusted, total_adj = good_turing_adjustments(self.emission_counts[tag])
                denom = total_adj if total_adj > 0 else 1.0
                for word in self.emission_counts[tag]:
                    self.emission_prob[tag][word] = adjusted.get(word, 0.0) / denom
            else:
                for word in self.emission_counts[tag]:
                    self.emission_prob[tag][word] = (
                        self.emission_counts[tag][word] + 1.0
                    ) / (total_emissions + float(vocab_size))

    def get_model(self):
        return (
            self.start_prob,
            self.transition_prob,
            self.emission_prob,
            self.tag_counts,
        )


if __name__ == "__main__":
    csv_path = "data/pos_dataset.csv"

    df = load_dataset(csv_path)
    sentences = build_sentences(df)

    trainer = HMMTrainer()
    trainer.train(sentences)

    print("HMM Training Complete")
    print("Sample Start Probabilities:")
    for k in list(trainer.start_prob.keys())[:5]:
        print(k, "->", round(trainer.start_prob[k], 4))
