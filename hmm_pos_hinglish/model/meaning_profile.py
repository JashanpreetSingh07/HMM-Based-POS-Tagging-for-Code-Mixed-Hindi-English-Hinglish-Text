def compute_meaning(tokens, languages):
    tks = [t.lower() for t in tokens]
    langs = languages
    is_question = any(t == "?" for t in tokens) or any(x in tks for x in ("what","why","how","who","when","where","kya","kyun","kaun","kab","kahan"))
    has_negation = any(x in tks for x in ("not","n't","nahi"))
    progressive = any(t.endswith("ing") for t in tks) or any(x in tks for x in ("raha","rahe","rahi","hora"))
    future = any(tok.endswith(s) for tok in tks for s in ("ega","enge","ga")) or any(x in tks for x in ("will","shall"))
    imperative = bool(tks) and tks[0] in ("do","please","chalo","bolo","karo")
    return {
        "question": is_question,
        "negation": has_negation,
        "progressive": progressive,
        "future": future,
        "imperative": imperative,
    }

def meaning_boost(tag, meaning):
    b = 1.0
    if meaning.get("question"):
        if tag in ("PRON_WH","AUX","VERB"):
            b *= 1.15
    if meaning.get("negation"):
        if tag in ("PART_NEG","PART","AUX","VERB"):
            b *= 1.1
    if meaning.get("progressive"):
        if tag in ("AUX","VERB","ADV"):
            b *= 1.1
    if meaning.get("future"):
        if tag in ("AUX","VERB"):
            b *= 1.1
    if meaning.get("imperative"):
        if tag in ("VERB","PRON","AUX"):
            b *= 1.08
    return b
