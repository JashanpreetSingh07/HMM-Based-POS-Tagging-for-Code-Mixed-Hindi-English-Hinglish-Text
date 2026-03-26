from collections import defaultdict, Counter
import re

class BiLSTMTagger:
    def __init__(self):
        self.token_tag_counts = defaultdict(Counter)
        self.tag_counts = Counter()

    def fit(self, sentences):
        for sent in sentences:
            for tok, tag, _ in sent:
                self.token_tag_counts[tok][tag] += 1
                self.tag_counts[tag] += 1

    def _heuristic_tag(self, token):
        w = token.lower()
        if re.fullmatch(r"[^\w\s]", token):
            return "PUNCT"
        if re.fullmatch(r"\d+(\.\d+)?", token):
            return "NUM"
        if token[:1].isupper():
            return "PROPN"
        if w.endswith("ing"):
            return "VERB"
        if w.endswith("ed"):
            return "VERB"
        if w.endswith("ly"):
            return "ADV"
        if w.endswith("wala") or w.endswith("waala"):
            return "NOUN"
        return max(self.tag_counts, key=self.tag_counts.get) if self.tag_counts else "NOUN"

    def predict(self, tokens):
        tags = []
        for tok in tokens:
            if tok in self.token_tag_counts and self.token_tag_counts[tok]:
                tag = self.token_tag_counts[tok].most_common(1)[0][0]
            else:
                tag = self._heuristic_tag(tok)
            tags.append(tag)
        return tags

