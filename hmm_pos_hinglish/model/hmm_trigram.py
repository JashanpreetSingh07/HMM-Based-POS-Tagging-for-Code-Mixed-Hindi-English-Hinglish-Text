import math
from collections import defaultdict

class HMMTrainerTrigram:
    def __init__(self, smoothing="laplace", k=1.0):
        self.start_counts = defaultdict(int)
        self.start_bigram_counts = defaultdict(lambda: defaultdict(int))
        self.trigram_counts = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        self.emission_counts = defaultdict(lambda: defaultdict(int))
        self.tag_counts = defaultdict(int)

        self.start_prob = {}
        self.start_bigram_prob = defaultdict(dict)
        self.transition_trigram_prob = defaultdict(lambda: defaultdict(dict))
        self.emission_prob = defaultdict(dict)

        self.smoothing = smoothing
        self.k = k

    def train(self, sentences):
        for sentence in sentences:
            if not sentence:
                continue
            tags = [tag for _, tag, _ in sentence]
            tokens = [tok for tok, _, _ in sentence]

            self.start_counts[tags[0]] += 1
            if len(tags) > 1:
                self.start_bigram_counts[tags[0]][tags[1]] += 1

            for tag in tags:
                self.tag_counts[tag] += 1

            for tag, tok in zip(tags, tokens):
                self.emission_counts[tag][tok] += 1

            for i in range(2, len(tags)):
                a = tags[i - 2]
                b = tags[i - 1]
                c = tags[i]
                self.trigram_counts[a][b][c] += 1

        self._compute_probabilities()

    def _smooth(self, count, total, classes):
        if self.smoothing == "add_k":
            return (count + float(self.k)) / (total + float(self.k) * classes)
        return (count + 1.0) / (total + float(classes))

    def _compute_probabilities(self):
        tags = list(self.tag_counts.keys())
        num_tags = len(tags)

        total_starts = sum(self.start_counts.values())
        for t in tags:
            self.start_prob[t] = self._smooth(self.start_counts[t], total_starts, num_tags)

        for t1 in tags:
            total = sum(self.start_bigram_counts[t1].values())
            for t2 in tags:
                self.start_bigram_prob[t1][t2] = self._smooth(
                    self.start_bigram_counts[t1][t2], total, num_tags
                )

        for a in tags:
            for b in tags:
                total = sum(self.trigram_counts[a][b].values())
                self.transition_trigram_prob[a][b] = {}
                for c in tags:
                    self.transition_trigram_prob[a][b][c] = self._smooth(
                        self.trigram_counts[a][b][c], total, num_tags
                    )

        for tag in tags:
            total = sum(self.emission_counts[tag].values())
            vocab = max(len(self.emission_counts[tag]), 1)
            for word in self.emission_counts[tag]:
                self.emission_prob[tag][word] = self._smooth(
                    self.emission_counts[tag][word], total, vocab
                )

    def get_model(self):
        return (
            self.start_prob,
            self.start_bigram_prob,
            self.transition_trigram_prob,
            self.emission_prob,
            self.tag_counts,
        )

class ViterbiTrigramDecoder:
    def __init__(self, start_prob, start_bigram_prob, transition_trigram_prob, emission_prob, tag_counts):
        self.start_prob = start_prob
        self.start_bigram_prob = start_bigram_prob
        self.transition_trigram_prob = transition_trigram_prob
        self.emission_prob = emission_prob
        self.tag_counts = tag_counts
        self.tags = list(tag_counts.keys())
        total_tags = sum(self.tag_counts.values()) if self.tag_counts else 1
        self.tag_prior = {t: (self.tag_counts[t] / total_tags) for t in self.tags}
        self.epsilon = 1e-8

    def _get_emission(self, tag, token):
        if token in self.emission_prob[tag]:
            return self.emission_prob[tag][token]
        prior = self.tag_prior.get(tag, 1e-3)
        return max(self.epsilon, self.epsilon * prior)

    def decode(self, tokens):
        if not tokens:
            return []
        T = len(tokens)

        V0 = {t: math.log(self.start_prob[t]) + math.log(self._get_emission(t, tokens[0])) for t in self.tags}
        if T == 1:
            best = max(V0, key=V0.get)
            return [best]

        V = [{a: {b: -math.inf for b in self.tags} for a in self.tags} for _ in range(T)]
        back = [{a: {b: None for b in self.tags} for a in self.tags} for _ in range(T)]

        for a in self.tags:
            for b in self.tags:
                V[1][a][b] = V0[a] + math.log(self.start_bigram_prob[a][b]) + math.log(self._get_emission(b, tokens[1]))

        if T == 2:
            best_pair = None
            best_val = -math.inf
            for a in self.tags:
                for b in self.tags:
                    val = V[1][a][b]
                    if val > best_val:
                        best_val = val
                        best_pair = (a, b)
            return [best_pair[0], best_pair[1]]

        for t in range(2, T):
            token = tokens[t]
            for b in self.tags:
                for c in self.tags:
                    best_val = -math.inf
                    best_a = None
                    for a in self.tags:
                        prev_val = V[t - 1][a][b]
                        val = prev_val + math.log(self.transition_trigram_prob[a][b][c]) + math.log(self._get_emission(c, token))
                        if val > best_val:
                            best_val = val
                            best_a = a
                    V[t][b][c] = best_val
                    back[t][b][c] = best_a

        last_t = T - 1
        best_b = None
        best_c = None
        best_val = -math.inf
        for b in self.tags:
            for c in self.tags:
                val = V[last_t][b][c]
                if val > best_val:
                    best_val = val
                    best_b = b
                    best_c = c

        path = [None] * T
        b = best_b
        c = best_c
        path[last_t] = c
        path[last_t - 1] = b
        for t in range(last_t, 1, -1):
            a = back[t][b][c]
            path[t - 2] = a
            c, b = b, a
        return path

class LanguageAwareTrigramDecoder(ViterbiTrigramDecoder):
    def __init__(self, start_prob, start_bigram_prob, transition_trigram_prob, emission_prob, tag_counts):
        super().__init__(start_prob, start_bigram_prob, transition_trigram_prob, emission_prob, tag_counts)

    def _grammar_boost(self, a, b, c, lang_prev2, lang_prev1, lang_curr, token):
        bst = 1.0
        lt = token.lower()
        if lang_prev1 == "HI" and lang_curr == "HI":
            if b in ("PRON","NOUN") and c == "ADP":
                bst *= 1.12
            if b in ("AUX","VERB") and c in ("VERB","AUX"):
                bst *= 1.08
            if b == "PART_NEG" and c in ("VERB","AUX"):
                bst *= 1.08
            if lt in ("ko","me","mein","se","par","ka","ki","ke") and c == "ADP":
                bst *= 1.15
        if lang_prev1 == "EN" and lang_curr == "EN":
            if b == "DET" and c in ("NOUN","PROPN"):
                bst *= 1.12
            if b == "ADJ" and c in ("NOUN","PROPN"):
                bst *= 1.1
            if b == "PRON" and c in ("VERB","AUX"):
                bst *= 1.08
        if lang_prev1 != lang_curr:
            if c in ("PUNCT","SYM") or b in ("PUNCT","SYM"):
                bst *= 1.05
        return bst

    def _language_boost(self, tag, language):
        hindi_tags = {"VERB","NOUN","ADP","AUX","PRON","PART","PART_NEG"}
        english_tags = {"PROPN","NOUN","ADP","DET","PRON","ADV","VERB"}
        if language == "HI" and tag in hindi_tags:
            return 1.2
        if language == "EN" and tag in english_tags:
            return 1.2
        return 1.0

    def decode(self, tokens, languages):
        if not tokens:
            return []
        T = len(tokens)
        V = [{a: {b: -math.inf for b in self.tags} for a in self.tags} for _ in range(T)]
        back = [{a: {b: None for b in self.tags} for a in self.tags} for _ in range(T)]

        for a in self.tags:
            for b in self.tags:
                emit_b = self._get_emission(b, tokens[1] if T > 1 else tokens[0])
                lb = self._language_boost(b, languages[1] if T > 1 else languages[0])
                V[1][a][b] = math.log(self.start_prob[a]) + math.log(self.start_bigram_prob[a][b]) + math.log(emit_b * lb)

        for t in range(2, T):
            tok = tokens[t]
            lang = languages[t]
            for b in self.tags:
                for c in self.tags:
                    best_val = -math.inf
                    best_a = None
                    emit_c = self._get_emission(c, tok)
                    lc = self._language_boost(c, lang)
                    for a in self.tags:
                        gb = self._grammar_boost(a, b, c, languages[t-2], languages[t-1], lang, tok)
                        val = V[t-1][a][b] + math.log(self.transition_trigram_prob[a][b][c] * gb) + math.log(emit_c * lc)
                        if val > best_val:
                            best_val = val
                            best_a = a
                    V[t][b][c] = best_val
                    back[t][b][c] = best_a

        last_t = T - 1
        best_b = None
        best_c = None
        best_val = -math.inf
        for b in self.tags:
            for c in self.tags:
                val = V[last_t][b][c]
                if val > best_val:
                    best_val = val
                    best_b = b
                    best_c = c

        path = [None] * T
        path[last_t] = best_c
        path[last_t - 1] = best_b
        for t in range(last_t, 1, -1):
            a = back[t][path[t - 1]][path[t]]
            path[t - 2] = a
        if T == 1:
            best = max({t: math.log(self.start_prob[t]) + math.log(self._get_emission(t, tokens[0]) * self._language_boost(t, languages[0])) for t in self.tags}, key=lambda k: math.log(self.start_prob[k]) + math.log(self._get_emission(k, tokens[0]) * self._language_boost(k, languages[0])))
            return [best]
        return path
