import re

EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FA6F"
    "\U0001FA70-\U0001FAFF"
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "]"
)

ROMAN_HINDI_MAP = {
    "meraa": "mera",
    "mera": "mera",
    "meri": "mera",
    "mere": "mera",
    "tum": "tum",
    "tumhara": "tumhara",
    "tumhaara": "tumhara",
    "hai": "hai",
    "hain": "hai",
    "tha": "tha",
    "thi": "thi",
    "thaai": "thai",
    "acha": "accha",
    "achha": "accha",
    "bahut": "bahut",
    "nahi": "nahi",
    "nai": "nahi",
    "pyaar": "pyaar",
    "pyar": "pyaar",
    "koi": "koi",
    "kya": "kya",
    "bhai": "bhai",
    "wala": "wala",
    "waala": "wala",
}

def is_emoji_token(token):
    return bool(EMOJI_PATTERN.search(token))

def normalize_elongated(word):
    return re.sub(r"(.)\1{2,}", r"\1\1", word)

def normalize_roman_hindi(word):
    w = word.lower()
    return ROMAN_HINDI_MAP.get(w, w)

def normalize_token(token):
    if is_emoji_token(token):
        return "<EMOJI>"
    t = normalize_elongated(token)
    t = normalize_roman_hindi(t)
    return t

def normalize_tokens(tokens):
    return [normalize_token(t) for t in tokens]

