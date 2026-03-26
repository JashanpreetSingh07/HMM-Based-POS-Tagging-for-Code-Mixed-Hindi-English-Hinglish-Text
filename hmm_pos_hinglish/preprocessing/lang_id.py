import re

DEVANAGARI_PATTERN = re.compile(r"[\u0900-\u097F]")

EN_COMMON = {
    "the","a","an","is","are","was","were","in","on","at","and","or",
    "of","to","for","with","this","that","it","you","i","we","they",
    "party","awesome","good","bad","very","not","do","did","done",
    "what","are","mean","doing",
}

HI_ROMAN_HINTS = (
    "aa","ii","ee","ai","au","kh","gh","bh","ph","sh","ch","dj","jh","rr",
    "wala","waala","kya","kyu","kyun","hai","hain","nahi","naahi","acha",
    "accha","bahut","mera","meri","mere","tum","bhai","kal","aaj","thi","tha",
)

HI_VERB_SUFFIXES = (
    "ega","egi","enge","ga","gi","ge","ta","ti","te","tha","thi","the",
    "oon","un","hun","hoon","hain","raha","rahe","rahi","rha","rhe","rhi",
)

HI_VERB_ROOTS = (
    "kar","bol","hona","hai","tha","thi","the","kya","bhi","raha","kare","karo","karta","karti","karte",
)

HI_ROMAN_WORDS = {
    "mujhe","tumhe","tere","tera","meri","mere","mera","dard","hora","ho","h","hai","tha","thi","to","hi",
    "ko","mein","me","se","par","ka","ki","ke","nahi","raha","rahe","rahi",
    "tu","tum","aap","ap","mai","main","hum","ham",
}

def is_punct(token):
    return bool(re.fullmatch(r"[^\w\s]", token, flags=re.UNICODE))

def is_number(token):
    return bool(re.fullmatch(r"\d+([.,]\d+)?", token))

def is_devanagari(token):
    return bool(DEVANAGARI_PATTERN.search(token))

def is_ascii_alpha(token):
    return bool(re.fullmatch(r"[A-Za-z]+", token))

def language_id_token(token):
    if is_punct(token):
        return "SYM"
    if is_number(token):
        return "NUM"
    if is_devanagari(token):
        return "HI"
    t = token.lower()
    if t in HI_ROMAN_WORDS:
        return "HI"
    if t in EN_COMMON:
        return "EN"
    for h in HI_ROMAN_HINTS:
        if h in t:
            return "HI"
    for s in HI_VERB_SUFFIXES:
        if t.endswith(s):
            return "HI"
    for r in HI_VERB_ROOTS:
        if t.startswith(r):
            return "HI"
    if t.startswith("bol") and (t.endswith("e") or t.endswith("a") or t.endswith("i") or t.endswith("ta") or t.endswith("ti") or t.endswith("te")):
        return "HI"
    if t.startswith("ho") and (t.endswith("ra") or t.endswith("rah") or t.endswith("raha") or t.endswith("rahe") or t.endswith("rahi") or t.endswith("ra")):
        return "HI"
    if is_ascii_alpha(token):
        return "EN"
    return "UNK"

def language_id(tokens):
    return [language_id_token(t) for t in tokens]

def script_id_token(token):
    if is_devanagari(token):
        return "DEVANAGARI"
    t = token.lower()
    for h in HI_ROMAN_HINTS:
        if h in t:
            return "ROMAN"
    if is_ascii_alpha(token):
        return "ENGLISH"
    return "UNKNOWN"

def script_id(tokens):
    return [script_id_token(t) for t in tokens]

def language_id_contextual(tokens):
    base = language_id(tokens)
    hi_count = sum(1 for l in base if l == "HI")
    en_count = sum(1 for l in base if l == "EN")
    dominant = "HI" if hi_count >= en_count else "EN"
    out = base[:]
    for i, t in enumerate(tokens):
        low = t.lower()
        if out[i] == "EN":
            for h in HI_ROMAN_HINTS:
                if h in low:
                    out[i] = "HI"
                    break
        if out[i] == "UNK" and dominant == "HI":
            out[i] = "HI"
        if out[i] == "EN" and dominant == "HI":
            for s in ("ega","egi","enge","ga","gi","ge","ta","ti","te","tha","thi","the","raha","rahe","rahi"):
                if low.endswith(s):
                    out[i] = "HI"
                    break
            if low.startswith("bol") or low.startswith("kar"):
                out[i] = "HI"
        if low in ("h","ho","hora") and (i > 0 and out[i-1] == "HI"):
            out[i] = "HI"
        if low == "dard":
            out[i] = "HI"
        if low == "hora" and (i+1 < len(tokens) and tokens[i+1].lower() in ("h","hai")):
            out[i] = "HI"
    return out
