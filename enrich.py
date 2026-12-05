"""Add Vietnamese to data.json with an LLM on OpenRouter (build time, on the Mac).
Per line: a Vietnamese translation, made with the whole clip as context.
Per word with kanji: the Hán Việt reading that fits this word, and a short Vietnamese meaning.
Per kanji: a Vietnamese meaning and its usual Hán Việt reading.
Usage: OPENROUTER_API_KEY=... python3 enrich.py data.json
Responses are cached in enrich_cache.json, so a rerun costs nothing.
"""
import json, os, re, sys, hashlib, unicodedata, urllib.request

MODEL = 'anthropic/claude-haiku-5.5'
KANJI = re.compile(r'[一-鿿㐀-䶿]')
path = sys.argv[1]
D = json.load(open(path, encoding='utf-8'))
cache_path = os.path.join(os.path.dirname(os.path.abspath(path)), 'enrich_cache.json')
cache = json.load(open(cache_path, encoding='utf-8')) if os.path.exists(cache_path) else {}
cost = 0.0

def ask(system, user):
    global cost
    key = hashlib.sha256((MODEL + system + user).encode()).hexdigest()
    if key in cache:
        return cache[key]
    body = json.dumps({'model': MODEL, 'temperature': 0.2, 'response_format': {'type': 'json_object'},
                       'usage': {'include': True},
                       'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]}).encode()
    req = urllib.request.Request('https://openrouter.ai/api/v1/chat/completions', body, {
        'Authorization': 'Bearer ' + os.environ['OPENROUTER_API_KEY'], 'Content-Type': 'application/json'})
    r = json.load(urllib.request.urlopen(req, timeout=180))
    cost += float((r.get('usage') or {}).get('cost') or 0)
    txt = r['choices'][0]['message']['content']
    txt = txt[txt.find('{'):txt.rfind('}') + 1]
    out = json.loads(txt)
    cache[key] = out
    json.dump(cache, open(cache_path, 'w', encoding='utf-8'), ensure_ascii=False)
    return out

nfc = lambda s: unicodedata.normalize('NFC', s.strip().lower())
word_text = lambda w: ''.join(p[0] for p in w['p'])

SYS_LINES = """You translate Japanese video subtitles for a Vietnamese learner of Japanese.
You get every subtitle line of one clip, split into words with |, each word numbered.
Return JSON: {"lines":[{"vi":"...","words":{"<n>":{"hv":["..."],"vi":"..."}}}]}, one entry per line, in order.
- "vi": a natural Vietnamese translation of the line, using the other lines as context.
- "words": only words that contain kanji. "hv": the Sino-Vietnamese (Hán Việt) reading of each kanji in the word, in order, one lowercase syllable per kanji, chosen for this word's meaning (学校 → ["học","hiệu"], 会社 → ["hội","xã"], 寒い → ["hàn"]). "vi": what the word means here, in 1-4 Vietnamese words."""

bad_hv = 0
for c in D['clips']:
    rows = []
    for i, l in enumerate(c['lines']):
        rows.append(f'{i}: ' + ' | '.join(f'{n}:{word_text(w)}' for n, w in enumerate(l['w'])))
    out = ask(SYS_LINES, f'Video: {c["title"]}\n\n' + '\n'.join(rows))
    for l, o in zip(c['lines'], out.get('lines', [])):
        l['vi'] = o.get('vi', '')
        for n, wo in (o.get('words') or {}).items():
            if not str(n).isdigit() or int(n) >= len(l['w']):
                continue
            w = l['w'][int(n)]
            ks = KANJI.findall(word_text(w))
            hv = [nfc(x) for x in wo.get('hv') or []]
            if len(hv) == len(ks):
                w['hv'] = hv
            if wo.get('vi'):
                w['vi'] = wo['vi']
    print('clip', c['id'], 'lines', len(c['lines']), 'translated', sum(1 for l in c['lines'] if l.get('vi')))

SYS_KANJI = """For each Japanese kanji, give its meaning in Vietnamese for a Vietnamese learner of Japanese, as used in Japanese (2-6 words), and its main Sino-Vietnamese (Hán Việt) reading, one lowercase syllable.
You get the English meanings and the listed Hán Việt candidates as hints.
Return JSON: {"<kanji>":{"vi":"...","hv":"..."}}."""
items = [f'{k}: {", ".join(v.get("mean", [])[:3])} | candidates: {", ".join(v.get("hv", []))}' for k, v in sorted(D['kanji'].items())]
kv = {}
for i in range(0, len(items), 70):
    kv.update(ask(SYS_KANJI, '\n'.join(items[i:i + 70])))
for k, v in D['kanji'].items():
    o = kv.get(k) or {}
    if o.get('vi'):
        v['vi'] = o['vi']
    h = nfc(o.get('hv') or '')
    cands = [nfc(x) for x in v.get('hv', [])]
    if h:
        v['hv'] = [h] + [x for x in cands if x != h]
    else:
        v['hv'] = cands

# Reconcile word readings: keep the model's word-level pick only when the dictionaries list it
# (or it matches the kanji-level pick); otherwise use the kanji-level pick. Fills words it skipped.
fixed = 0
for c in D['clips']:
    for l in c['lines']:
        for w in l['w']:
            ks = KANJI.findall(word_text(w))
            if not ks:
                w.pop('hv', None); continue
            got = w.get('hv') or [None] * len(ks)
            out = []
            for k, h in zip(ks, got):
                ok = D['kanji'].get(k, {}).get('hv', [])
                if h and h in ok:
                    out.append(h)
                else:
                    out.append(ok[0] if ok else (h or ''))
                    fixed += 1
            w['hv'] = out
bad_hv = fixed

json.dump(D, open(path, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
nl = sum(len(c['lines']) for c in D['clips'])
print(f'lines with vi {sum(1 for c in D["clips"] for l in c["lines"] if l.get("vi"))}/{nl}',
      f'kanji with vi {sum(1 for v in D["kanji"].values() if v.get("vi"))}/{len(D["kanji"])}',
      f'kanji readings replaced or filled from the kanji list {bad_hv}', f'cost ${cost:.4f}')
