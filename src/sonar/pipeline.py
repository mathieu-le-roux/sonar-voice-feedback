import json, pathlib, argparse
from . import audio, extract

def process(path, provider="rules", model="mistral-small-latest", whisper="base.en"):
    x, sr = audio.load(path)
    words = audio.transcribe(path, whisper)
    turns = audio.assign(words, audio.diarize(x, sr))
    # Convention: the interviewer opens the call, so the first diarized speaker is the interviewer.
    interviewer = turns[0]["speaker"] if turns else None
    for t in turns: t["role"] = "interviewer" if t["speaker"] == interviewer else "user"
    user = [t for t in turns if t["role"] == "user"]
    user_text = " ".join(t["text"] for t in user)
    transcript = "\n".join(f"[{t['role']}] {t['text']}" for t in turns)
    pro = [audio.prosody(x, sr, t, words) for t in user]
    sig = extract.extract(provider, model, transcript, user_text, pro[0] if len(pro) == 1 else pro)
    return dict(clip=pathlib.Path(path).stem, turns=turns, prosody=pro, signal=sig)

def main():
    ap = argparse.ArgumentParser(description="Voice feedback -> structured product signal")
    ap.add_argument("audio", nargs="+"); ap.add_argument("--provider", default="rules", choices=["rules", "mistral", "openai"])
    ap.add_argument("--model", default="mistral-small-latest"); ap.add_argument("--whisper", default="base.en")
    ap.add_argument("--out", default="out/results.json")
    a = ap.parse_args()
    res = []
    for p in a.audio:
        r = process(p, a.provider, a.model, a.whisper); res.append(r); print(r["clip"], r["signal"].get("theme"), flush=True)
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
if __name__ == "__main__": main()
