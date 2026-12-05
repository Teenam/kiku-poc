"""Make word and example audio on the Mac with its built-in Japanese voice (say -v Kyoko), as small mp3s.
The iPhone's own speech in web pages is unreliable (drops after cancel, silent when soft-muted, iOS 26
Home Screen audio bugs), while an <audio> file plays reliably.
Usage: /usr/bin/python3 tts.py data.json audio/   → audio/<hash>.mp3, and data.json gets "au" fields.
"""
import hashlib, json, os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

path, out_dir = sys.argv[1:3]
os.makedirs(out_dir, exist_ok=True)
D = json.load(open(path, encoding='utf-8'))
PUNCT = re.compile(r'^[\s、。！？!?「」『』（）()…・ー〜~,.\-]+$')
jobs = {}

def name(text):
    return hashlib.sha1(('Kyoko|' + text).encode()).hexdigest()[:12] + '.mp3'

for c in D['clips']:
    for l in c['lines']:
        for w in l['w']:
            t = ''.join(p[0] for p in w['p'])
            if PUNCT.match(t): continue
            say = w.get('b') or t  # dictionary form reads with the right accent, e.g. 澄む not 澄ん
            w['au'] = name(say); jobs[w['au']] = say
for k, exs in (D.get('ex') or {}).items():
    for e in exs:
        e['au'] = name(e['ja']); jobs[e['au']] = e['ja']

def make(item):
    fn, text = item
    dst = os.path.join(out_dir, fn)
    if os.path.exists(dst): return 0
    with tempfile.NamedTemporaryFile(suffix='.aiff', delete=False) as tf: tmp = tf.name
    subprocess.run(['say', '-v', 'Kyoko', '-o', tmp, text], check=True)
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', tmp, '-ac', '1', '-ar', '22050', '-b:a', '40k', dst], check=True)
    os.unlink(tmp); return 1

with ThreadPoolExecutor(6) as ex:
    made = sum(ex.map(make, jobs.items()))
json.dump(D, open(path, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
keep = set(jobs)
for f in os.listdir(out_dir):
    if f.endswith('.mp3') and f not in keep: os.unlink(os.path.join(out_dir, f))
size = sum(os.path.getsize(os.path.join(out_dir, f)) for f in os.listdir(out_dir))
print(f'audio files {len(jobs)} (new {made}), {size // 1024} KB')
