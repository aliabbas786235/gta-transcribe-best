# GTA Transcribe Best

GTA San Andreas Hindi Dub ki har episode ki transcription isi repo se hogi.
Ek baar best code bana liya hai, har baar yahi use hoga.

## Method
- **WhisperX** with **large-v3-turbo** model (faster-whisper engine, CPU int8)
- **Word-level millisecond timestamps** (wav2vec2 forced alignment)
- Output: `transcript.srt`, `words.json` (har lafz ki ms timing), `transcript.txt`
- GitHub Actions CPUs par chalta hai, laptop par bojh nahi

## Har episode ke liye tareeqa
1. Episode ki enhanced audio ko parts mein kaat kar `input/` folder mein rakho:
   `audio.mp3.part00`, `audio.mp3.part01`, ... (har part ~1 MB)
2. GitHub par **Actions → Transcribe (WhisperX large-v3-turbo) → Run workflow**
3. `audio_parts` waisa hi rakho (`input/audio.mp3.part*`), language `en`
   (Hindi voices ke liye language `hi`)
4. Run mukammal honay par **transcription-output** artifact download karo
5. SRT ko official dialogues se mila kar ghaltiyan theek karo, phir Hindi
   translation aur Roman Urdu captions banao

## Notes
- Koi secret/token is repo mein nahi hai. Repo public hai taake Actions
  minutes free milen.
- Model badalna ho to `WHISPER_MODEL` env set karo (maslan `large-v3`
  zyada sahi lekin sust, `large-v3-turbo` tez aur takreeban utna hi sahi).
