import math

class ForwardBackwardDecoder:
    def __init__(self, start_prob, transition_prob, emission_prob, tag_counts):
        self.start_prob = start_prob
        self.transition_prob = transition_prob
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

    def _logsumexp(self, values):
        m = max(values)
        s = sum(math.exp(v - m) for v in values)
        return m + math.log(s)

    def marginals(self, tokens):
        T = len(tokens)
        f = [{t: -math.inf for t in self.tags} for _ in range(T)]
        b = [{t: -math.inf for t in self.tags} for _ in range(T)]

        for tag in self.tags:
            emit = self._get_emission(tag, tokens[0])
            f[0][tag] = math.log(self.start_prob[tag]) + math.log(emit)

        for t in range(1, T):
            for curr in self.tags:
                emit = self._get_emission(curr, tokens[t])
                vals = [
                    f[t - 1][prev] + math.log(self.transition_prob[prev][curr])
                    for prev in self.tags
                ]
                f[t][curr] = self._logsumexp(vals) + math.log(emit)

        for tag in self.tags:
            b[T - 1][tag] = 0.0

        for t in range(T - 2, -1, -1):
            for prev in self.tags:
                vals = [
                    math.log(self.transition_prob[prev][curr])
                    + math.log(self._get_emission(curr, tokens[t + 1]))
                    + b[t + 1][curr]
                    for curr in self.tags
                ]
                b[t][prev] = self._logsumexp(vals)

        marginals = []
        for t in range(T):
            logs = {tag: f[t][tag] + b[t][tag] for tag in self.tags}
            norm = self._logsumexp(list(logs.values()))
            probs = {tag: math.exp(logs[tag] - norm) for tag in self.tags}
            marginals.append(probs)
        return marginals

    def decode(self, tokens):
        m = self.marginals(tokens)
        return [max(d, key=d.get) for d in m]

