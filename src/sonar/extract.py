"""Extraction providers. 'rules' is a no-API keyword baseline. 'mistral' and 'openai' use
chat-completions style HTTPS APIs with JSON output. Keys come from environment variables."""
import json, os, urllib.request
from .schema import SCHEMA, THEMES, quote_grounded
from jsonschema import validate

PROMPT = """You analyse one customer interview about a fictional meal-planning app called Tidepool.
Return ONE JSON object with keys: theme (one of {themes}), sentiment (positive|neutral|negative|mixed),
severity (1 to 5, 1 = delight or trivial, 5 = blocks usage), feature_request (true if the user asks for something that does not exist),
quote (an exact, verbatim sentence fragment from the USER lines, not the interviewer), summary (max 240 chars).
Use the prosody hints only as weak evidence. Do not invent facts.
Transcript:
{transcript}
Prosody hints (user): {prosody}"""

KW = {
 "onboarding": ["setup", "set up", "second screen", "skip", "import", "allergy", "diet"],
 "pricing": ["price", "euros", "subscription", "pay", "cancel", "family plan", "month"],
 "performance": ["freeze", "slow", "loading", "smooth", "instant", "force quit"],
 "recipes_content": ["recipe", "recipes", "vegetarian", "regional", "quantities", "chicken"],
 "shopping_list": ["shopping list", "list", "aisle", "ingredients", "tick"],
 "notifications": ["notification", "reminder", "reminders", "timing"],
 "integrations": ["sync", "calendar", "connect", "delivery", "speaker", "integration"],
 "accessibility": ["text is small", "contrast", "font", "eyesight", "hands free", "voice reading"],
}
NEG = ["lost", "too much", "freezes", "frustrat", "cannot", "can't", "drives me crazy", "too many", "boring", "bored", "not sync", "does not", "small", "wrong"]
POS = ["love", "favourite", "great", "clever", "smooth", "instant", "quick", "natural", "paid for itself", "surprised", "exactly"]

def rules(transcript_user, **_):
    t = transcript_user.lower()
    th = max(THEMES, key=lambda k: sum(t.count(w) for w in KW[k]))
    n = sum(w in t for w in NEG); p = sum(w in t for w in POS)
    s = "mixed" if n and p and abs(n - p) <= 1 and "but" in t else "negative" if n > p else "positive" if p > n else "neutral"
    sents = [x.strip() for x in transcript_user.replace("?", ".").split(".") if x.strip()]
    q = sents[0] if sents else transcript_user
    fr = any(w in t for w in ["wish", "would like", "would love", "expected", "i would pay", "even a simple", "can we", "cannot"])
    return dict(theme=th, sentiment=s, severity={"negative": 3, "mixed": 2, "neutral": 2, "positive": 1}[s],
                feature_request=bool(fr), quote=q, summary=q[:200])

def _post(url, key, body):
    req = urllib.request.Request(url, json.dumps(body).encode(),
        {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=60) as r: return json.load(r)

def llm(provider, model):
    cfg = {"mistral": ("https://api.mistral.ai/v1/chat/completions", "MISTRAL_API_KEY"),
           "openai": ("https://api.openai.com/v1/chat/completions", "OPENAI_API_KEY")}[provider]
    def run(transcript, user_text, prosody, **_):
        key = os.environ[cfg[1]]
        p = PROMPT.format(themes=THEMES, transcript=transcript, prosody=json.dumps(prosody))
        out = _post(cfg[0], key, {"model": model, "temperature": 0, "response_format": {"type": "json_object"},
                                  "messages": [{"role": "user", "content": p}]})
        return json.loads(out["choices"][0]["message"]["content"])
    return run

def extract(provider, model, transcript, user_text, prosody, retries=1):
    """Validate against the schema; reject ungrounded quotes (guardrail), retry once, else flag."""
    fn = (lambda **k: rules(k["user_text"])) if provider == "rules" else llm(provider, model)
    last = None
    for _ in range(retries + 1):
        try:
            r = fn(transcript=transcript, user_text=user_text, prosody=prosody)
            validate(r, SCHEMA)
            r["quote_grounded"] = quote_grounded(r["quote"], user_text)
            if r["quote_grounded"]: return r
            last = r
        except Exception as e:
            last = {"error": str(e)[:200]}
    if last and "error" not in last: last["needs_review"] = True
    return last or {"error": "no result"}
