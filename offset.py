"""Find where each Whisper section really starts in the video: cross-correlate the section audio with
the full audio, and write <section_dir>/offsets.json for build2.py.
Usage: .venv-whisper/bin/python offset.py <full_audio_dir with <id>.m4a> <section_dir with <id>.wav> [assumed_start=45]
Full audio: yt-dlp -f ba --download-sections "*0-480" (a cut at 0 is exact)."""
import json, subprocess, sys, numpy as np, os
full_dir, sec_dir = sys.argv[1:3]
ASSUMED = float(sys.argv[3]) if len(sys.argv) > 3 else 45.0
out = {}
SR = 8000
def load(path, ss, t):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', str(ss), '-t', str(t), '-i', path, '-ac', '1', '-ar', str(SR), '-f', 's16le', '-'], capture_output=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32)
for f in sorted(os.listdir(full_dir)):
    if not f.endswith('.m4a'): continue
    v = f[:-4]
    full = load(os.path.join(full_dir, f), 20, 60)        # 20..80 s of the video
    sec = load(os.path.join(sec_dir, v + '.wav'), 10, 15)  # 15 s from 10 s into the section
    n = len(full) + len(sec)
    c = np.fft.irfft(np.fft.rfft(full, n) * np.conj(np.fft.rfft(sec, n)), n)
    lag = int(np.argmax(c[:len(full)]))
    peak = c[lag] / (np.linalg.norm(sec) * np.linalg.norm(full[lag:lag + len(sec)]) + 1e-9)
    start = 20 + lag / SR - 10
    print(f'{v} section starts at {start:.3f} s (assumed {ASSUMED:g}; error {start - ASSUMED:+.3f} s), match {peak:.2f}')
    if peak > 0.8: out[v] = round(start - ASSUMED, 3)
json.dump(out, open(os.path.join(sec_dir, 'offsets.json'), 'w'), indent=1)
