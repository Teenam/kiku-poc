"""Build data.json for the Kiku-style proof of concept.
Usage: python -I build.py <subs_dir> <dl_dir> <out.json>
"""
import gzip, json, re, sys, os
import xml.etree.ElementTree as ET
import fugashi

subs_dir, dl_dir, out = sys.argv[1:4]
KANJI = re.compile(r'[一-鿿㐀-䶿々]')

def hira(s):
    return ''.join(chr(ord(c) - 0x60) if 'ァ' <= c <= 'ヶ' else c for c in s)

def furi(surface, kana):
    """Split a token into [text, reading] parts, reading only over the kanji run."""
    r = hira(kana or '')
    if not KANJI.search(surface) or not r:
        return [[surface, '']]
    # strip shared kana suffix / prefix (okurigana)
    s, pre, suf = surface, '', ''
    while s and r and not KANJI.match(s[-1]) and hira(s[-1]) == r[-1]:
        suf = s[-1] + suf; s = s[:-1]; r = r[:-1]
    while s and r and not KANJI.match(s[0]) and hira(s[0]) == r[0]:
        pre += s[0]; s = s[1:]; r = r[1:]
    parts = []
    if pre: parts.append([pre, ''])
    parts.append([s, r])
    if suf: parts.append([suf, ''])
    return parts

tagger = fugashi.Tagger()
meta = {}
for line in open(os.path.join(subs_dir, 'meta.txt'), encoding='utf-8'):
    vid, ch, title = line.rstrip('\n').split('|', 2)
    meta[vid] = (ch, title)

clips, used = [], set()
for vid, (ch, title) in meta.items():
    ev = json.load(open(os.path.join(subs_dir, f'{vid}.ja.json3'), encoding='utf-8'))['events']
    lines = []
    for e in ev:
        t = ''.join(s.get('utf8', '') for s in e.get('segs', [])).replace('\n', '').strip()
        if not t or 'tStartMs' not in e:
            continue
        s = e['tStartMs'] / 1000; d = e.get('dDurationMs', 3000) / 1000
        words = [{'p': furi(w.surface, w.feature.kana), 'b': w.feature.lemma or w.surface} for w in tagger(t)]
        lines.append({'s': round(s, 2), 'e': round(s + d, 2), 'text': t, 'w': words})
    # chunk into clips of up to ~40 s, skipping the intro
    chunks, cur = [], []
    for ln in lines:
        if ln['s'] < 20: continue
        if cur and ln['e'] - cur[0]['s'] > 40:
            chunks.append(cur); cur = []
        cur.append(ln)
    if cur: chunks.append(cur)
    ranked = sorted(chunks[:8], key=lambda c: -sum(len(KANJI.findall(l['text'])) for l in c))[:2]
    for c in sorted(ranked, key=lambda c: c[0]['s']):
        clips.append({'id': f'{vid}-{int(c[0]["s"])}', 'vid': vid, 'channel': ch, 'title': title,
                      'start': c[0]['s'], 'end': c[-1]['e'], 'lines': c})
        for l in c: used.update(KANJI.findall(l['text']))

# Look-alike kanji: Yencken & Baldwin stroke edit distance over the jouyou set (CC BY 3.0)
sims = {}
sim_path = os.path.join(dl_dir, 'jyouyou__strokeEditDistance.csv')
if os.path.exists(sim_path):
    for ln in open(sim_path, encoding='utf-8'):
        p = ln.split()
        if p and p[0] in used:
            pairs = [(p[i], float(p[i + 1])) for i in range(1, len(p) - 1, 2)]
            sims[p[0]] = [k for k, sc in pairs if sc >= 0.5][:4]
want = used | {k for v in sims.values() for k in v}

# Kanji data: KANJIDIC2 (meanings, readings, JLPT, Vietnamese) + Unihan fallback for Hán Việt
kd = {}
root = ET.parse(gzip.open(os.path.join(dl_dir, 'kanjidic2.xml.gz'))).getroot()
for ch in root.iter('character'):
    lit = ch.findtext('literal')
    if lit not in want: continue
    rm = ch.find('reading_meaning')
    on, kun, vi, mean = [], [], [], []
    if rm is not None:
        for g in rm.iter('rmgroup'):
            for r in g.iter('reading'):
                t = r.get('r_type')
                if t == 'ja_on': on.append(r.text)
                elif t == 'ja_kun': kun.append(r.text)
                elif t == 'vietnam': vi.append(r.text)
            mean += [m.text for m in g.iter('meaning') if m.get('m_lang') is None]
    misc = ch.find('misc')
    kd[lit] = {'on': on[:3], 'kun': kun[:3], 'hv': vi[:2], 'mean': mean[:4],
               'jlpt': int(misc.findtext('jlpt') or 0), 'grade': int(misc.findtext('grade') or 0),
               'strokes': int(misc.findtext('stroke_count') or 0)}
    if lit not in used: kd[lit]['x'] = 1  # only here as a look-alike
for k, v in sims.items():
    kd[k]['sim'] = [x for x in v if x in kd]

uni_vi, variants = {}, {}
for fn, store, field in (('Unihan_Readings.txt', uni_vi, 'kVietnamese'),):
    for ln in open(os.path.join(dl_dir, fn), encoding='utf-8'):
        p = ln.rstrip('\n').split('\t')
        if len(p) == 3 and p[1] == field:
            store[chr(int(p[0][2:], 16))] = p[2].split()
for ln in open(os.path.join(dl_dir, 'Unihan_Variants.txt'), encoding='utf-8'):
    p = ln.rstrip('\n').split('\t')
    if len(p) == 3 and p[1] in ('kTraditionalVariant', 'kSemanticVariant', 'kZVariant'):
        c = chr(int(p[0][2:], 16))
        variants.setdefault(c, []).extend(chr(int(x.split('<')[0][2:], 16)) for x in p[2].split())
missing = []
for k in used | set(kd):
    d = kd.setdefault(k, {'on': [], 'kun': [], 'hv': [], 'mean': [], 'jlpt': 0, 'grade': 0, 'strokes': 0})
    if not d['hv']:
        cands = uni_vi.get(k) or next((uni_vi[v] for v in variants.get(k, []) if v in uni_vi), [])
        d['hv'] = cands[:2]
        d['hvsrc'] = 'unihan' if cands else ''
    if not d['hv'] and k in used: missing.append(k)

json.dump({'clips': clips, 'kanji': kd}, open(out, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
print(f'clips={len(clips)} kanji={len(used)} no_han_viet={len(missing)} {"".join(sorted(missing))}')
print('bytes', os.path.getsize(out))
