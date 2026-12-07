"""Generate synthetic two-speaker clips with a local open TTS (Piper).
Speaker A = interviewer, speaker B = user. Writes data/audio/*.wav and
data/truth.json (hand-written labels + exact turn timestamps)."""
import json, wave, sys, pathlib
import numpy as np
from piper import PiperVoice
ROOT = pathlib.Path(__file__).resolve().parents[1]
VOICES = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "voices")
scen = json.load(open(ROOT / "data/scenarios.json"))
cache = {}
def voice(n):
    if n not in cache: cache[n] = PiperVoice.load(str(VOICES / f"en_US-{n}-medium.onnx"))
    return cache[n]
def tts(v, text):
    chunks, sr = [], v.config.sample_rate
    for c in v.synthesize(text):
        chunks.append(c.audio_int16_array)
    return np.concatenate(chunks), sr
out = ROOT / "data/audio"; out.mkdir(exist_ok=True, parents=True)
truth = []
for i, s in enumerate(scen):
    ub = "ryan" if i % 2 == 0 else "lessac"
    sr = None; audio = []; t = 0.0; turns = []
    for sp, text in s["turns"]:
        a, sr = tts(voice("amy" if sp == "A" else ub), text)
        d = len(a) / sr
        turns.append(dict(speaker=sp, start=round(t, 2), end=round(t + d, 2), text=text))
        audio += [a, np.zeros(int(0.45 * sr), dtype=np.int16)]
        t += d + 0.45
    wav = np.concatenate(audio)
    with wave.open(str(out / f"{s['id']}.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(wav.tobytes())
    truth.append({k: s[k] for k in ("id", "theme", "sentiment", "severity", "feature_request", "key_quote")} | {"turns": turns, "duration": round(t, 2)})
    print(s["id"], round(t, 1), "s", flush=True)
json.dump(truth, open(ROOT / "data/truth.json", "w"), indent=1, ensure_ascii=False)
