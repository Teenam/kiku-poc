"""Transcribe audio sections with Whisper (mlx, on the Mac), keeping word timings.
Usage: .venv-whisper/bin/python transcribe.py  (Python 3.10, scipy==1.13.1: newer SciPy wheels fail to load on this macOS) <audio_dir> <offset_seconds>
Writes <id>.whisper.json next to each <id>.wav; times are shifted by the section offset."""
import json, os, sys, mlx_whisper
d, off = sys.argv[1], float(sys.argv[2])
for f in sorted(os.listdir(d)):
    if not f.endswith('.wav'): continue
    out = os.path.join(d, f[:-4] + '.whisper.json')
    if os.path.exists(out): continue
    r = mlx_whisper.transcribe(os.path.join(d, f), path_or_hf_repo='mlx-community/whisper-large-v3-turbo',
                               language='ja', word_timestamps=True, condition_on_previous_text=False)
    segs = [{'s': round(s['start'] + off, 2), 'e': round(s['end'] + off, 2), 'text': s['text'].strip(),
             'words': [{'w': w['word'], 's': round(w['start'] + off, 2), 'e': round(w['end'] + off, 2), 'p': round(w.get('probability', 0), 2)} for w in s.get('words', [])]}
            for s in r['segments']]
    json.dump(segs, open(out, 'w', encoding='utf-8'), ensure_ascii=False)
    print(f, len(segs), 'segments', flush=True)
