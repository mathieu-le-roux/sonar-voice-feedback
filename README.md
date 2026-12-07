# sonar-voice-feedback

> DRAFT, to be rewritten by the repo owner. Private until reviewed.

A small, provider-neutral pipeline that turns a spoken customer interview into a structured product signal:

audio -> transcript with speaker turns -> prosody hints -> JSON signal (theme, sentiment, severity, feature request, supporting quote) -> digest and ticket payloads.

**All data is synthetic.** The product ("Tidepool", a meal-planning app) and the 24 interviews are fictional, written for this repo and voiced with an open-source local TTS (Piper). No real customer, employer or person appears here.

## Why

Survey scores and dashboards say what customers rated. A short voice conversation tells you where they hesitated and what they asked for. The hard part is not recording it, it is getting a trustworthy, structured signal out of it. This repo focuses on the trust part: a fixed schema, a closed theme taxonomy, a quote that must appear word for word in the user's speech, and an evaluation you can rerun.

## Architecture

```
clip.wav
  |-- faster-whisper (local)            -> words with timestamps
  |-- energy segmentation + clustering  -> speaker turns (baseline diarization)
  |-- per-turn prosody                  -> words/sec, pauses, hedge words, pitch variability
  v
extract (provider adapter: rules | mistral | openai)
  |-- JSON schema validation (closed theme list, severity 1-5)
  |-- quote guardrail: the quote must exist verbatim in the user's turns, else retry once, else flag needs_review
  v
sinks: markdown digest, Linear issue payloads (dry run by default)
```

Providers are plugged in with `--provider` and environment variables (`MISTRAL_API_KEY`, `OPENAI_API_KEY`). Keys are never stored in the repo.

## Run it

```bash
pip install -r requirements.txt
export PYTHONPATH=src
python -m sonar.pipeline data/audio/*.wav --provider rules --out out/results.json
python -m sonar.evaluate --results out/results.json
python -m pytest tests
# with an LLM:
MISTRAL_API_KEY=... python -m sonar.pipeline data/audio/*.wav --provider mistral --model mistral-small-latest --out out/results_mistral.json
```

Regenerate the clips: download three Piper voices (en_US lessac, ryan, amy, medium) into `voices/`, then `python scripts/synthesize.py voices`.

## Results so far (synthetic data, 24 clips)

Rule-based baseline (no API), whisper `base.en`, CPU only. Whisper decoding on CPU is not bit-for-bit repeatable, so this is the mean of 3 runs (`scripts/run_eval.sh rules 3`, min-max in brackets):

| metric | value |
|---|---|
| theme accuracy | 75% (71-79) |
| sentiment accuracy | 79% (75-83) |
| feature-request accuracy | 85% (83-88) |
| severity, mean absolute error | 0.35 (0.29-0.38) |
| quotes grounded in the transcript | 97% (96-100) |
| clips with no valid signal (schema/empty quote) | 0.7 of 24 on average |
| word error rate (clean TTS audio) | 5.8% (4.3-7.1) |
| diarization error (frame-based, 2 speakers) | 11.5% |

LLM results: to be added after a run with a model provider (see "Run it"). Numbers in this table come only from the commands above.

## Limits, said plainly

- The audio is clean synthetic speech with two distinct voices. Real calls (noise, overlap, accents) will score worse.
- The rule-based baseline's keywords were written while looking at this same data, so its scores are not a fair held-out estimate. It is a floor to beat, nothing more.
- "Prosody" here means simple, explainable measurements. It is not an emotion detector, and the LLM is told to treat it as weak evidence.
- Diarization is a transparent baseline, not a production model. It assumes the interviewer speaks first.
- Labels were written by hand by one person. A second annotator is needed for any real claim.
- Linear/Notion output is a dry run. Nothing is sent anywhere.

## Layout

`data/scenarios.json` scripts and labels, `data/audio/` clips, `data/truth.json` labels plus exact turn times, `src/sonar/` code, `tests/` guardrail tests, `out/` sample outputs.
