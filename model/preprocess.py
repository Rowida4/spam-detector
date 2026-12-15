import re
import string

_URL = re.compile(r"http\S+|www\.\S+")
_NUM = re.compile(r"\d+")
_PUNCT = str.maketrans("", "", string.punctuation)


def clean_text(text: str) -> str:
    """Lowercase, replace URLs/numbers with tokens, strip punctuation."""
    text = str(text).lower()
    text = _URL.sub(" urltoken ", text)
    text = _NUM.sub(" numtoken ", text)
    text = text.translate(_PUNCT)
    return re.sub(r"\s+", " ", text).strip()
