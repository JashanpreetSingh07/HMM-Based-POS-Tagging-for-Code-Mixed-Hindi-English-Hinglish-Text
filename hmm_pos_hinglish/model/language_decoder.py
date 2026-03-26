import math
from hmm_pos_hinglish.model.viterbi import ViterbiDecoder
from hmm_pos_hinglish.model.meaning_profile import compute_meaning, meaning_boost

def language_boost(tag, language):
    hindi_tags = {"VERB", "NOUN", "ADP", "AUX", "PRON", "PART", "PART_NEG"}
    english_tags = {"PROPN", "NOUN", "ADP", "DET", "PRON", "ADV", "VERB"}
    if language == "HI" and tag in hindi_tags:
        return 1.2
    if language == "EN" and tag in english_tags:
        return 1.2
    return 1.0

class LanguageAwareDecoder(ViterbiDecoder):
    def _is_question(self, tokens, languages):
        q_words_en = {"what","why","how","who","when","where"}
        q_words_hi = {"kya","kyun","kaun","kab","kahan"}
        if any(t == "?" for t in tokens):
            return True
        for t, l in zip(tokens, languages):
            lt = t.lower()
            if (l == "EN" and lt in q_words_en) or (l == "HI" and lt in q_words_hi):
                return True
        return False

    def _grammar_boost(self, prev_tag, curr_tag, prev_lang, curr_lang, token):
        b = 1.0
        lt = token.lower()
        if prev_lang == "HI" and curr_lang == "HI":
            if prev_tag in ("PRON","NOUN") and curr_tag == "ADP":
                b *= 1.12
            if prev_tag == "ADP" and curr_tag in ("NOUN","PRON"):
                b *= 1.05
            if prev_tag in ("AUX","VERB") and curr_tag in ("VERB","AUX"):
                b *= 1.08
            if prev_tag == "PART_NEG" and curr_tag in ("VERB","AUX"):
                b *= 1.08
            if lt in ("ko","me","mein","se","par","ka","ki","ke") and curr_tag == "ADP":
                b *= 1.15
        if prev_lang == "EN" and curr_lang == "EN":
            if prev_tag == "DET" and curr_tag in ("NOUN","PROPN"):
                b *= 1.12
            if prev_tag == "ADJ" and curr_tag in ("NOUN","PROPN"):
                b *= 1.1
            if prev_tag == "PRON" and curr_tag in ("VERB","AUX"):
                b *= 1.08
        if prev_lang != curr_lang:
            if prev_tag in ("PUNCT","SYM") or curr_tag in ("PUNCT","SYM"):
                b *= 1.05
        return b

    def decode(self, tokens, languages):
        V = [{}]
        backpointer = [{}]
        is_q = self._is_question(tokens, languages)
        meaning = compute_meaning(tokens, languages)
        for tag in self.tags:
            emit_prob = self._get_emission(tag, tokens[0])
            boost = language_boost(tag, languages[0])
            if is_q and tag in ("PRON_WH","AUX","VERB"):
                boost *= 1.1
            boost *= meaning_boost(tag, meaning)
            V[0][tag] = math.log(self.start_prob[tag]) + math.log(emit_prob * boost)
            backpointer[0][tag] = None
        for t in range(1, len(tokens)):
            V.append({})
            backpointer.append({})
            for curr_tag in self.tags:
                emit_prob = self._get_emission(curr_tag, tokens[t])
                boost = language_boost(curr_tag, languages[t])
                if is_q and curr_tag in ("PRON_WH","AUX","VERB"):
                    boost *= 1.1
                boost *= meaning_boost(curr_tag, meaning)
                max_prob = -math.inf
                best_prev = None
                for prev_tag in self.tags:
                    tb = self._grammar_boost(prev_tag, curr_tag, languages[t-1], languages[t], tokens[t])
                    val = (
                        V[t - 1][prev_tag]
                        + math.log(self.transition_prob[prev_tag][curr_tag] * tb)
                        + math.log(emit_prob * boost)
                    )
                    if val > max_prob:
                        max_prob = val
                        best_prev = prev_tag
                V[t][curr_tag] = max_prob
                backpointer[t][curr_tag] = best_prev
        last_tag = max(V[-1], key=V[-1].get)
        best_path = [last_tag]
        for t in range(len(tokens) - 1, 0, -1):
            best_path.insert(0, backpointer[t][best_path[0]])
        return best_path
