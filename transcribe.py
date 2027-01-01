#!/usr/bin/env python3
"""Best GTA transcription: WhisperX + large-v3-turbo (faster-whisper engine).

- Word-level millisecond timestamps via wav2vec2 forced alignment.
- Outputs: output/transcript.srt, output/words.json, output/transcript.txt
Usage: python transcribe.py <audio-file> [language]
"""
import json
import os
import sys
import time

MODEL = os.environ.get("WHISPER_MODEL", "large-v3-turbo")
DEVICE = "cpu"
COMPUTE = os.environ.get("COMPUTE_TYPE", "int8")


def fmt_srt(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def main() -> None:
    if len(sys.argv) < 2:
        print("usage: transcribe.py <audio-file> [language]", file=sys.stderr)
        sys.exit(2)
    audio_path = sys.argv[1]
    language = sys.argv[2] if len(sys.argv) > 2 else "en"
    t0 = time.time()

    import whisperx

    print(f"Loading model {MODEL} ({COMPUTE}) on {DEVICE}...", flush=True)
    prompt = os.environ.get("INITIAL_PROMPT", "GTA San Andreas dialogue. Carl, CJ, Sweet, Kendl, Big Smoke, Ryder, Tenpenny, Pulaski, Hernandez, Officer Pendelbury, Ballas, Balla country, Grove Street, Rollin Heights, Los Santos, Cesar, eses, moms.")
    model = whisperx.load_model(MODEL, DEVICE, compute_type=COMPUTE, language=language,
                                asr_options={"initial_prompt": prompt, "beam_size": 5})
    audio = whisperx.load_audio(audio_path)
    print(f"Audio loaded: {len(audio)/16000:.1f}s. Transcribing...", flush=True)
    result = model.transcribe(audio, batch_size=4, language=language)
    print(f"Transcribed in {time.time()-t0:.0f}s, aligning words...", flush=True)

    model_a, metadata = whisperx.load_align_model(language_code=language, device=DEVICE)
    result = whisperx.align(
        result["segments"], model_a, metadata, audio, DEVICE,
        return_char_alignments=False,
    )
    print(f"Aligned. Total {time.time()-t0:.0f}s", flush=True)

    os.makedirs("output", exist_ok=True)
    segments = result["segments"]

    with open("output/transcript.srt", "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):
            text = seg["text"].strip()
            if not text:
                continue
            f.write(f"{i}\n{fmt_srt(seg['start'])} --> {fmt_srt(seg['end'])}\n{text}\n\n")

    words = []
    for seg in segments:
        for w in seg.get("words", []):
            if "start" in w and "end" in w:
                words.append({
                    "word": w["word"],
                    "start": round(w["start"], 3),
                    "end": round(w["end"], 3),
                    "score": round(w.get("score", 0), 3),
                })
    with open("output/words.json", "w", encoding="utf-8") as f:
        json.dump({"model": MODEL, "language": language, "words": words,
                   "segments": [{"start": s["start"], "end": s["end"],
                                 "text": s["text"].strip()} for s in segments]},
                  f, ensure_ascii=False, indent=1)

    with open("output/transcript.txt", "w", encoding="utf-8") as f:
        for seg in segments:
            f.write(seg["text"].strip() + "\n")

    print(f"Done: {len(segments)} segments, {len(words)} words with ms timing.")


if __name__ == "__main__":
    main()
