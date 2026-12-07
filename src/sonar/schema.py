THEMES = ["onboarding", "pricing", "performance", "recipes_content", "shopping_list",
          "notifications", "integrations", "accessibility"]
SENTIMENTS = ["positive", "neutral", "negative", "mixed"]
SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["theme", "sentiment", "severity", "feature_request", "quote", "summary"],
    "properties": {
        "theme": {"enum": THEMES},
        "sentiment": {"enum": SENTIMENTS},
        "severity": {"type": "integer", "minimum": 1, "maximum": 5},
        "feature_request": {"type": "boolean"},
        "quote": {"type": "string", "minLength": 3},
        "summary": {"type": "string", "maxLength": 240},
    },
}
import re
_NUM = {str(i): w for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
def norm(s):
    """Lowercase, drop punctuation and hyphens, spell small digits (ASR writes '12', speaker said 'twelve')."""
    t = re.sub(r"[^a-z0-9 ]", " ", s.lower().replace("'", "")).split()
    return [_NUM.get(w, w) for w in t]
def quote_grounded(quote, transcript):
    """Quote must appear verbatim (ignoring case/punctuation) in the user's speech."""
    q, t = norm(quote), norm(transcript)
    return bool(q) and any(t[i:i + len(q)] == q for i in range(len(t) - len(q) + 1))
