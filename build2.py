"""Build data.json for Nghe from Whisper transcripts (word timings) + KANJIDIC2 + Unihan + look-alikes.
Usage: .venv-whisper/bin/python build2.py <audio_dir> <dl_dir> <meta.txt> <out.json>
  audio_dir: <id>.whisper.json files from transcribe.py, plus optional offsets.json (see offset.py)
  dl_dir:    kanjidic2.xml.gz, Unihan_Readings.txt, Unihan_Variants.txt, jyouyou__strokeEditDistance.csv
  meta.txt:  id|channel|title per line
Clips start and end on sentence boundaries, so no clip opens mid-sentence.
"""
import gzip, json, os, re, sys
import xml.etree.ElementTree as ET
import fugashi

audio_dir, dl_dir, meta_path, out = sys.argv[1:5]
KANJI = re.compile(r'[一-鿿㐀-䶿々]')
END = '。！？!?'
tagger = fugashi.Tagger()

def hira(s):
    return ''.join(chr(ord(c) - 0x60) if 'ァ' <= c <= 'ヶ' else c for c in s)

def furi(surface, kana):
    r = hira(kana or '')
    if not KANJI.search(surface) or not r:
        return [[surface, '']]
    s, pre, suf = surface, '', ''
    while s and r and not KANJI.match(s[-1]) and hira(s[-1]) == r[-1]:
        suf = s[-1] + suf; s = s[:-1]; r = r[:-1]
    while s and r and not KANJI.match(s[0]) and hira(s[0]) == r[0]:
        pre += s[0]; s = s[1:]; r = r[1:]
    parts = ([[pre, '']] if pre else []) + [[s, r]] + ([[suf, '']] if suf else [])
    return parts

def sentences(segs):
    """Char stream with a time per char, split at sentence ends and at Whisper segment ends."""
    out = []
    for seg in segs:
        chars = []
        for w in seg['words']:
            t = w['w'].strip()
            if not t: continue
            n = len(t); d = max(w['e'] - w['s'], 0.01)
            for k, c in enumerate(t):
                chars.append((c, w['s'] + d * k / n, w['s'] + d * (k + 1) / n, w.get('p', 1)))
        cur = []
        for c in chars:
            cur.append(c)
            if c[0] in END:
                out.append(cur); cur = []
        if cur: out.append(cur)
    res = []
    for ch in out:
        text = ''.join(c[0] for c in ch).strip()
        if len(text) < 2: continue
        prob = sum(c[3] for c in ch) / len(ch)
        res.append({'text': text, 'chars': ch, 's': ch[0][1], 'e': ch[-1][2], 'prob': prob})
    # drop Whisper's repeat hallucinations (the same sentence many times in a row)
    clean = []
    for r in res:
        if len(clean) >= 2 and clean[-1]['text'] == r['text'] == clean[-2]['text']: continue
        clean.append(r)
    return clean

def to_line(sn):
    text, ch = sn['text'], sn['chars']
    words, pos = [], 0
    for w in tagger(text):
        surf = w.surface
        i = text.find(surf, pos)
        if i < 0: i = pos
        a, b = i, min(i + len(surf), len(ch)) - 1
        pos = i + len(surf)
        words.append({'p': furi(surf, w.feature.kana), 'b': w.feature.lemma or surf,
                      's': round(ch[min(a, len(ch) - 1)][1], 2), 'e': round(ch[max(b, 0)][2], 2)})
    return {'s': round(sn['s'], 2), 'e': round(sn['e'], 2), 'text': text, 'w': words}

meta = {}
for ln in open(meta_path, encoding='utf-8'):
    vid, ch, title = ln.rstrip('\n').split('|', 2)
    meta[vid] = (ch, title)

clips, used = [], set()
# offsets.json in audio_dir: {video id: seconds to add}, from tools/offset.py (true start minus assumed start)
sp = os.path.join(audio_dir, 'offsets.json')
shift = json.load(open(sp)) if os.path.exists(sp) else {}
for vid, (chan, title) in meta.items():
    p = os.path.join(audio_dir, vid + '.whisper.json')
    if not os.path.exists(p): continue
    segs = json.load(open(p, encoding='utf-8'))
    d = shift.get(vid, 0.0)  # measured section-start error: yt-dlp cuts at a keyframe, not at the asked second
    for seg in segs:
        seg['s'] += d; seg['e'] += d
        for w in seg['words']: w['s'] += d; w['e'] += d
    sents = [s for s in sentences(segs) if s['prob'] > 0.45]
    # windows of whole sentences, 22-40 s, no gap over 4 s inside; score = speech density + kanji
    cands = []
    for i in range(len(sents)):
        if sents[i]['s'] < 60: continue  # skip the first ~15 s of the section (intros)
        # Whisper writes no 。 for casual speech, so lines split at pauses: start only after a real pause
        if i and sents[i]['s'] - sents[i - 1]['e'] < 0.5: continue
        j, ok = i, True
        while j + 1 < len(sents) and sents[j + 1]['e'] - sents[i]['s'] <= 40:
            if sents[j + 1]['s'] - sents[j]['e'] > 4: break
            j += 1
        dur = sents[j]['e'] - sents[i]['s']
        if dur < 22: continue
        txt = ''.join(s['text'] for s in sents[i:j + 1])
        score = len(txt) / dur + 0.6 * len(KANJI.findall(txt)) / dur * 10
        cands.append((score, i, j))
    picked = []
    for score, i, j in sorted(cands, reverse=True):
        if all(j < a or i > b for _, a, b in picked):
            picked.append((score, i, j))
        if len(picked) == 2: break
    for _, i, j in sorted(picked, key=lambda x: x[1]):
        lines = [to_line(s) for s in sents[i:j + 1]]
        clips.append({'id': f'{vid}-{int(lines[0]["s"])}', 'vid': vid, 'channel': chan, 'title': title,
                      'start': max(0, round(lines[0]['s'] - 0.25, 2)), 'end': lines[-1]['e'], 'lines': lines})
        for l in lines: used.update(KANJI.findall(l['text']))

# ---- kanji data (same sources as build.py)
sims = {}
for ln in open(os.path.join(dl_dir, 'jyouyou__strokeEditDistance.csv'), encoding='utf-8'):
    p = ln.split()
    if p and p[0] in used:
        pairs = [(p[i], float(p[i + 1])) for i in range(1, len(p) - 1, 2)]
        sims[p[0]] = [k for k, sc in pairs if sc >= 0.5][:4]
want = used | {k for v in sims.values() for k in v}
kd = {}
root = ET.parse(gzip.open(os.path.join(dl_dir, 'kanjidic2.xml.gz'))).getroot()
for ch in root.iter('character'):
    lit = ch.findtext('literal')
    if lit not in want: continue
    on, kun, vi = [], [], []
    rm = ch.find('reading_meaning')
    if rm is not None:
        for g in rm.iter('rmgroup'):
            for r in g.iter('reading'):
                t = r.get('r_type')
                if t == 'ja_on': on.append(r.text)
                elif t == 'ja_kun': kun.append(r.text)
                elif t == 'vietnam': vi.append(r.text)
    misc = ch.find('misc')
    kd[lit] = {'on': on[:3], 'kun': kun[:3], 'hv': vi[:2], 'jlpt': int(misc.findtext('jlpt') or 0),
               'strokes': int(misc.findtext('stroke_count') or 0)}
    if lit not in used: kd[lit]['x'] = 1
for k, v in sims.items():
    if k in kd: kd[k]['sim'] = [x for x in v if x in kd]
uni_vi, variants = {}, {}
for ln in open(os.path.join(dl_dir, 'Unihan_Readings.txt'), encoding='utf-8'):
    p = ln.rstrip('\n').split('\t')
    if len(p) == 3 and p[1] == 'kVietnamese':
        uni_vi[chr(int(p[0][2:], 16))] = p[2].split()
for ln in open(os.path.join(dl_dir, 'Unihan_Variants.txt'), encoding='utf-8'):
    p = ln.rstrip('\n').split('\t')
    if len(p) == 3 and p[1] in ('kTraditionalVariant', 'kSemanticVariant', 'kZVariant'):
        variants.setdefault(chr(int(p[0][2:], 16)), []).extend(chr(int(x.split('<')[0][2:], 16)) for x in p[2].split())
for k in used | set(kd):
    d = kd.setdefault(k, {'on': [], 'kun': [], 'hv': [], 'jlpt': 0, 'strokes': 0})
    if not d['hv']:
        d['hv'] = (uni_vi.get(k) or next((uni_vi[v] for v in variants.get(k, []) if v in uni_vi), []))[:2]

json.dump({'clips': clips, 'kanji': kd}, open(out, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
print('clips', len(clips), 'lines', sum(len(c['lines']) for c in clips), 'kanji', len(used), 'bytes', os.path.getsize(out))
for c in clips:
    print(' ', c['id'], round(c['end'] - c['start'], 1), 's |', c['lines'][0]['text'][:40])
