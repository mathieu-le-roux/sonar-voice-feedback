"""Local transcription + lightweight diarization + prosody features.
Diarization here is a transparent baseline (energy segmentation + spectral features +
2-cluster agglomerative clustering). It is evaluated against known turn boundaries, see eval."""
import numpy as np, soundfile as sf
from scipy.signal import stft
from sklearn.cluster import AgglomerativeClustering

def load(path):
    x, sr = sf.read(path, dtype="float32")
    return (x.mean(1) if x.ndim > 1 else x), sr

def speech_regions(x, sr, min_sil=0.3, frame=0.02, thr_db=-38):
    n = int(sr * frame); k = len(x) // n
    rms = np.sqrt((x[: k * n].reshape(k, n) ** 2).mean(1) + 1e-12)
    db = 20 * np.log10(rms / (rms.max() + 1e-12) + 1e-12)
    on = db > thr_db
    regs, s, sil = [], None, 0
    for i, v in enumerate(on):
        if v:
            if s is None: s = i
            sil = 0
        elif s is not None:
            sil += 1
            if sil * frame >= min_sil:
                regs.append((s * frame, (i - sil + 1) * frame)); s = None; sil = 0
    if s is not None: regs.append((s * frame, k * frame))
    return [r for r in regs if r[1] - r[0] > 0.25]

def f0(seg, sr, lo=70, hi=300):
    out = []
    w = int(0.04 * sr); h = int(0.02 * sr)
    for i in range(0, len(seg) - 2 * w, h):
        f = seg[i:i + w] - seg[i:i + w].mean()
        if np.abs(f).max() < 0.02: continue
        ac = np.correlate(f, f, "full")[w - 1:]
        a, b = int(sr / hi), int(sr / lo)
        p = a + int(np.argmax(ac[a:b]))
        if ac[p] > 0.3 * ac[0]: out.append(sr / p)
    return np.array(out)

def feats(seg, sr):
    _, _, Z = stft(seg, sr, nperseg=512)
    P = np.log(np.abs(Z) ** 2 + 1e-10)
    bands = np.array_split(P, 20, axis=0)
    spec = np.array([b.mean() for b in bands])
    ff = f0(seg, sr)
    pitch = np.median(ff) if len(ff) else 0.0
    return np.concatenate([spec - spec.mean(), [pitch / 50.0 * 3]])

def diarize(x, sr, n_speakers=2):
    regs = speech_regions(x, sr)
    if len(regs) < 2: return [(a, b, "S0") for a, b in regs]
    F = np.array([feats(x[int(a * sr):int(b * sr)], sr) for a, b in regs])
    lab = AgglomerativeClustering(n_clusters=min(n_speakers, len(regs)), linkage="ward").fit_predict(F)
    return [(a, b, f"S{l}") for (a, b), l in zip(regs, lab)]

_MODELS = {}
def transcribe(path, model="base.en"):
    from faster_whisper import WhisperModel
    if model not in _MODELS: _MODELS[model] = WhisperModel(model, device="cpu", compute_type="int8", cpu_threads=2)
    m = _MODELS[model]
    segs, _ = m.transcribe(path, word_timestamps=True, language="en", beam_size=5, condition_on_previous_text=False)
    words = []
    for s in segs:
        for w in s.words: words.append((w.start, w.end, w.word.strip()))
    return words

def assign(words, turns):
    """Group words into speaker turns using diarization regions (by word midpoint)."""
    out = []
    for a, b, spk in turns:
        ws = [w for w in words if a - 0.1 <= (w[0] + w[1]) / 2 <= b + 0.1]
        if ws: out.append(dict(speaker=spk, start=round(a, 2), end=round(b, 2), text=" ".join(w[2] for w in ws)))
    return out

FILLERS = {"um", "uh", "erm", "hmm", "like", "honestly", "basically", "maybe"}
def prosody(x, sr, turn, words):
    seg = x[int(turn["start"] * sr):int(turn["end"] * sr)]
    ff = f0(seg, sr)
    ws = [w for w in words if turn["start"] - 0.1 <= (w[0] + w[1]) / 2 <= turn["end"] + 0.1]
    dur = max(turn["end"] - turn["start"], 1e-3)
    gaps = [b[0] - a[1] for a, b in zip(ws, ws[1:]) if b[0] - a[1] > 0.25]
    return dict(words_per_sec=round(len(ws) / dur, 2), pause_count=len(gaps),
                mean_pause_s=round(float(np.mean(gaps)), 2) if gaps else 0.0,
                pitch_std_hz=round(float(ff.std()), 1) if len(ff) else 0.0,
                hedge_words=sum(w[2].lower().strip(".,") in FILLERS for w in ws))
