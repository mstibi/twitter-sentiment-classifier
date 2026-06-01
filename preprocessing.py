import html
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Preserve negation words — removing them flips sentiment
# e.g. "not good" → "good" without this
NEGATION_WORDS = {"not", "no", "never", "nor", "neither", "without", "hardly", "barely", "scarcely"}
STOP_WORDS = ENGLISH_STOP_WORDS - NEGATION_WORDS

# Common emoji → text mappings for sentiment-relevant emojis
EMOJI_MAP = {
    "😊": " happy ",
    "😀": " happy ",
    "😁": " happy ",
    "😃": " happy ",
    "😄": " happy ",
    "🙂": " happy ",
    "😍": " love ",
    "🥰": " love ",
    "❤️": " love ",
    "♥": " love ",
    "💕": " love ",
    "😢": " sad ",
    "😭": " sad ",
    "😔": " sad ",
    "😞": " sad ",
    "😠": " angry ",
    "😡": " angry ",
    "🤬": " angry ",
    "👍": " good ",
    "✅": " good ",
    "👎": " bad ",
    "❌": " bad ",
    "😂": " funny ",
    "🤣": " funny ",
    "🔥": " great ",
    "💯": " great ",
    "⭐": " great ",
    "🌟": " great ",
    "💔": " heartbreak ",
    "😱": " shocked ",
    "🤮": " disgusting ",
    "🤢": " disgusting ",
}


def replace_emojis(text):
    """Replace sentiment-carrying emojis with text equivalents."""
    for emoji, replacement in EMOJI_MAP.items():
        text = text.replace(emoji, replacement)
    return text


def handle_negations(text):
    """
    Turn 'not good' → 'not_good' so bigrams capture negation properly.
    This prevents 'not' being treated as a standalone meaningless token.
    """
    return re.sub(r"\b(not|never|no|nor|neither|hardly|barely|scarcely)\s+(\w+)", r"\1_\2", text)


def normalize_negations(text):
    """
    Expand common negation contractions so 'not' survives stopword filtering.
    Example: "don't" -> "do not", "can't" -> "can not".
    """
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"n't\b", " not", text)
    return text


def normalize_repeated_chars(text):
    """Collapse repeated characters: 'soooo' -> 'soo'."""
    return re.sub(r"(.)\1{2,}", r"\1\1", text)


def clean_text(text):
    if not isinstance(text, str):
        return ""

    # Replace emojis before stripping non-ASCII
    text = replace_emojis(text)

    # Decode HTML entities like &amp; or &quot;
    text = html.unescape(text)

    text = text.lower()

    # Normalize negation contractions early
    text = normalize_negations(text)

    # Normalize repeated characters
    text = normalize_repeated_chars(text)

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove @mentions
    text = re.sub(r"@\w+", "", text)

    # Remove hashtag symbol but keep the word
    text = re.sub(r"#", "", text)

    # Handle negations before removing punctuation
    text = handle_negations(text)

    # Remove non-alphanumeric characters (keep underscores for not_good style tokens)
    text = re.sub(r"[^a-zA-Z0-9\s_]", "", text)

    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Remove stopwords but preserve negations and tokens longer than 1 char
    tokens = [
        token
        for token in text.split()
        if token not in STOP_WORDS and len(token) > 1
    ]

    return " ".join(tokens)