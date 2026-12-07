import json, argparse, numpy as np, itertools
from . import audio
from .schema import quote_grounded

def wer(ref, hyp):
    r, h = ref.lower().split(), hyp.lower().split()
    d = np.zeros((len(r) + 1, len(h) + 1), int); d[:, 0] = range(len(r) + 1); d[0] = range(len(h) + 1)
    for i, j in itertools.product(range(1, len(r) + 1), range(1, len(h) + 1)):
        d[i, j] = min(d[i-1, j] + 1, d[i, j-1] + 1, d[i-1, j-1] + (r[i-1] != h[j-1]))
    return d[-1, -1] / max(len(r), 1)
import re
def clean(s): return " ".join(re.sub(r"[^a-z0-9' ]", " ", s.lower()).split())

def der(ref_turns, hyp, dur, step=0.05):
    """Frame-based diarization error with the best 2-speaker permutation (no collar)."""
    ts = np.arange(0, dur, step)
    def lab(turns, key):
        return [next((t[key] for t in turns if t["start"] <= x < t["end"]), None) for x in ts]
    R = lab(ref_turns, "speaker"); H = lab([dict(start=a, end=b, s=s) for a, b, s in hyp], "s")
    best = 1.0
    hs = sorted({h for h in H if h}) or ["S0"]
    for perm in itertools.permutations(["A", "B"], len(hs)) if len(hs) <= 2 else [()]:
        m = dict(zip(hs, perm)); err = tot = 0
        for r, h in zip(R, H):
            if r is None: continue
            tot += 1; err += (m.get(h) != r)
        best = min(best, err / max(tot, 1))
    return best

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", default="out/results.json")
    ap.add_argument("--truth", default="data/truth.json"); ap.add_argument("--audio", default="data/audio")
    ap.add_argument("--whisper", default="base.en"); ap.add_argument("--report", default="out/report.json")
    a = ap.parse_args()
    res = {r["clip"]: r for r in json.load(open(a.results))}; truth = json.load(open(a.truth))
    m = dict(n=0, theme=0, sentiment=0, feature_request=0, sev_abs=0, grounded=0, errors=0, review=0); wers = []; ders = []
    for t in truth:
        r = res[t["id"]]; s = r["signal"]; m["n"] += 1
        if "theme" not in s: m["errors"] += 1; continue
        m["theme"] += s["theme"] == t["theme"]; m["sentiment"] += s["sentiment"] == t["sentiment"]
        m["feature_request"] += s["feature_request"] == t["feature_request"]; m["sev_abs"] += abs(s["severity"] - t["severity"])
        m["grounded"] += bool(s.get("quote_grounded")); m["review"] += bool(s.get("needs_review"))
        ref = " ".join(x["text"] for x in t["turns"]); hyp = " ".join(x["text"] for x in r["turns"])
        wers.append(wer(clean(ref), clean(hyp)))
        x, sr = audio.load(f"{a.audio}/{t['id']}.wav")
        ders.append(der(t["turns"], audio.diarize(x, sr), t["duration"]))
    n = m["n"]
    rep = dict(clips=n, theme_acc=m["theme"] / n, sentiment_acc=m["sentiment"] / n, feature_request_acc=m["feature_request"] / n,
               severity_mae=m["sev_abs"] / n, quote_grounded_rate=m["grounded"] / n, flagged_for_review=m["review"], errors=m["errors"],
               wer_mean=float(np.mean(wers)), diarization_error_mean=float(np.mean(ders)))
    json.dump(rep, open(a.report, "w"), indent=1); print(json.dumps(rep, indent=1))
if __name__ == "__main__": main()
