"""Add Vietnamese to data.json from build2.py, with DeepSeek Flash on OpenRouter (reasoning off: about
1 s per short call). Japanese → Vietnamese directly; no English in any prompt.
Per line: meaning-sized chunks (word ranges), each with its own translation and explanation; the
line's translation; each word's short gloss, its role in the sentence, and the Hán Việt of kanji words.
Per kanji: Vietnamese meaning and main Hán Việt. Per kanji word: two example sentences (fallback for
when the phone can't generate them live).
Usage: OPENROUTER_API_KEY=... /usr/bin/python3 enrich2.py data.json   (cache: enrich_cache.json)
"""
import json, os, re, sys, hashlib, threading, unicodedata, urllib.request
from concurrent.futures import ThreadPoolExecutor

FLASH = '~deepseek/deepseek-flash-latest'
KANJI = re.compile(r'[一-鿿㐀-䶿]')
PUNCT = re.compile(r'^[\s、。！？!?「」『』（）()…・ー〜~,.\-]+$')
path = sys.argv[1]
D = json.load(open(path, encoding='utf-8'))
cache_path = os.path.join(os.path.dirname(os.path.abspath(path)), 'enrich_cache.json')
cache = json.load(open(cache_path, encoding='utf-8')) if os.path.exists(cache_path) else {}
lock, cost = threading.Lock(), [0.0]

def ask(system, user, max_tokens=8000):
    key = hashlib.sha256((FLASH + system + user).encode()).hexdigest()
    if key in cache: return cache[key]
    body = json.dumps({'model': FLASH, 'temperature': 0.3, 'max_tokens': max_tokens, 'reasoning': {'enabled': False},
                       'response_format': {'type': 'json_object'}, 'usage': {'include': True},
                       'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]}).encode()
    for attempt in range(3):
        try:
            req = urllib.request.Request('https://openrouter.ai/api/v1/chat/completions', body, {
                'Authorization': 'Bearer ' + os.environ['OPENROUTER_API_KEY'], 'Content-Type': 'application/json'})
            r = json.load(urllib.request.urlopen(req, timeout=240))
            txt = r['choices'][0]['message']['content'] or ''
            out = json.loads(txt[txt.find('{'):txt.rfind('}') + 1])
            break
        except Exception as e:
            print('retry', e, file=sys.stderr)
            if attempt == 2: return {}
    with lock:
        cost[0] += float((r.get('usage') or {}).get('cost') or 0)
        cache[key] = out
        json.dump(cache, open(cache_path, 'w', encoding='utf-8'), ensure_ascii=False)
    return out

nfc = lambda s: unicodedata.normalize('NFC', str(s or '').strip())
wt = lambda w: ''.join(p[0] for p in w['p'])

SYS_CLIP = """Bạn là giáo viên tiếng Nhật người Việt. Dịch và giải thích trực tiếp từ tiếng Nhật sang tiếng Việt, không dùng tiếng Anh. Văn phong ngắn gọn.
Bạn nhận phụ đề (do máy nghe chép lại, có thể sai vài chữ) của một đoạn video tiếng Nhật tự nhiên; mỗi dòng đã tách từ bằng |, mỗi từ có số.
Trả về JSON: {"lines":[{"vi":"...","chunks":[{"a":0,"b":3,"vi":"...","x":"..."}],"words":{"<n>":{"g":"...","x":"...","hv":["..."]}}}]}, mỗi dòng một mục, đúng thứ tự.
- "vi": bản dịch tự nhiên của cả dòng, dựa vào ngữ cảnh các dòng khác.
- "chunks": chia dòng thành các cụm liền nhau, mỗi cụm dịch riêng được mà không mất hay đổi nghĩa (thường 3-12 chữ; câu ngắn thì một cụm). "a","b": số từ đầu và cuối (bao gồm), các cụm nối tiếp nhau và phủ hết mọi từ. "vi": bản dịch cụm. "x": 1-2 câu giải thích cho người Việt: ý thật sự, sắc thái, tiếng lóng, câu đùa, khẩu ngữ hay văn hoá nếu có; nếu không có gì đặc biệt thì nêu điểm ngữ pháp chính.
- "words": mọi từ trừ dấu câu. "g": nghĩa tiếng Việt thông dụng ngắn (1-3 từ) như từ điển Nhật–Việt, không phải âm Hán Việt; "" cho trợ từ, trợ động từ, đuôi câu. "x": vai trò của từ trong câu, 1 câu (trợ từ: chức năng và vì sao dùng; từ thường: dạng gốc, dạng chia, sắc thái). "hv": chỉ với từ có kanji: âm Hán Việt của từng kanji theo thứ tự, mỗi kanji một âm tiết chữ thường."""

SYS_KANJI = """Với mỗi chữ kanji, cho nghĩa tiếng Việt (2-6 từ) như chữ đó được dùng trong tiếng Nhật, và âm Hán Việt chính (một âm tiết, chữ thường). Dịch trực tiếp, không qua tiếng Anh. Mỗi dòng có âm On, Kun và các âm Hán Việt ứng viên để tham khảo.
Trả về JSON: {"<kanji>":{"vi":"...","hv":"..."}}."""

SYS_EX = """Với mỗi từ tiếng Nhật, viết 2 câu ví dụ mới, tự nhiên, ngắn (dưới 20 chữ), trình độ N5-N3, dùng từ đó với cùng nghĩa như ngữ cảnh. Không được dùng lại câu ngữ cảnh.
Trả về JSON: {"<từ>":[{"ja":"...","kana":"cả câu bằng hiragana","vi":"bản dịch tiếng Việt"}]}. Không dùng tiếng Anh."""

def numbered(c):
    return '\n'.join(f'{i}: ' + ' | '.join(f'{n}:{wt(w)}' for n, w in enumerate(l['w'])) for i, l in enumerate(c['lines']))

with ThreadPoolExecutor(8) as ex:
    outs = list(ex.map(lambda c: ask(SYS_CLIP, f'Video: {c["channel"]} — {c["title"]}\n\n' + numbered(c)), D['clips']))

bad_chunks = 0
for c, o in zip(D['clips'], outs):
    for l, ol in zip(c['lines'], (o.get('lines') or []) + [{}] * 99):
        n = len(l['w'])
        l['vi'] = nfc(ol.get('vi'))
        for k, wo in (ol.get('words') or {}).items():
            if not str(k).isdigit() or int(k) >= n: continue
            w = l['w'][int(k)]
            if PUNCT.match(wt(w)): continue
            if wo.get('g'): w['g'] = nfc(wo['g'])
            if wo.get('x'): w['x'] = nfc(wo['x'])
            hv = [nfc(x).lower() for x in wo.get('hv') or []]
            if hv and len(hv) == len(KANJI.findall(wt(w))): w['hv'] = hv
        # chunks must be contiguous and cover every word; otherwise one chunk for the whole line
        chs, pos, ok = [], 0, True
        for ch in ol.get('chunks') or []:
            try: a, b = int(ch['a']), int(ch['b'])
            except Exception: ok = False; break
            if a != pos or b < a or b >= n: ok = False; break
            chs.append({'a': a, 'b': b, 'vi': nfc(ch.get('vi')), 'x': nfc(ch.get('x'))}); pos = b + 1
        if not ok or pos != n or not chs:
            bad_chunks += 1
            chs = [{'a': 0, 'b': n - 1, 'vi': l['vi'], 'x': nfc((ol.get('chunks') or [{}])[0].get('x') if ol.get('chunks') else '')}]
        for ch in chs:
            ch['s'] = l['w'][ch['a']]['s']; ch['e'] = l['w'][ch['b']]['e']
        l['ch'] = chs

items = [f'{k}: On {"、".join(v.get("on", [])) or "-"} | Kun {"、".join(v.get("kun", [])) or "-"} | Hán Việt {", ".join(v.get("hv", [])) or "-"}'
         for k, v in sorted(D['kanji'].items())]
with ThreadPoolExecutor(8) as ex:
    parts = list(ex.map(lambda i: ask(SYS_KANJI, '\n'.join(items[i:i + 80])), range(0, len(items), 80)))
kv = {k: v for p in parts for k, v in p.items()}
for k, v in D['kanji'].items():
    o = kv.get(k) or {}
    if o.get('vi'): v['vi'] = nfc(o['vi'])
    cands = [nfc(x).lower() for x in v.get('hv', [])]
    h = nfc(o.get('hv')).lower()
    v['hv'] = [h] + [x for x in cands if x != h] if h in cands else cands

words = {}
for c in D['clips']:
    for l in c['lines']:
        for w in l['w']:
            if KANJI.search(wt(w)): words.setdefault(w['b'], l['text'])
wl = [f'{b} (ngữ cảnh: {ctx})' for b, ctx in words.items()]
with ThreadPoolExecutor(8) as ex:
    parts = list(ex.map(lambda i: ask(SYS_EX, '\n'.join(wl[i:i + 25])), range(0, len(wl), 25)))
exs = {}
for p in parts:
    for k, v in p.items():
        k = re.sub(r'\s*\(.*$', '', k)
        if k in words and isinstance(v, list):
            exs[k] = [{'ja': nfc(e.get('ja')), 'kana': nfc(e.get('kana')), 'vi': nfc(e.get('vi'))} for e in v[:2] if isinstance(e, dict) and e.get('ja') and e.get('ja') != words[k]]
D['ex'] = exs

# word Hán Việt: keep the model's pick only if the dictionaries list it, else the kanji's main reading
for c in D['clips']:
    for l in c['lines']:
        for w in l['w']:
            ks = KANJI.findall(wt(w))
            if not ks: w.pop('hv', None); continue
            got = w.get('hv') or [None] * len(ks)
            w['hv'] = [h if h and h in D['kanji'].get(k, {}).get('hv', []) else (D['kanji'].get(k, {}).get('hv') or [h or ''])[0] for k, h in zip(ks, got)]

json.dump(D, open(path, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
nl = sum(len(c['lines']) for c in D['clips'])
allw = [w for c in D['clips'] for l in c['lines'] for w in l['w'] if not PUNCT.match(wt(w))]
print(f'lines {nl}, translated {sum(1 for c in D["clips"] for l in c["lines"] if l.get("vi"))}, chunks {sum(len(l["ch"]) for c in D["clips"] for l in c["lines"])} (fallback lines {bad_chunks})',
      f'| words with role {sum(1 for w in allw if w.get("x"))}/{len(allw)}',
      f'| kanji vi {sum(1 for v in D["kanji"].values() if v.get("vi"))}/{len(D["kanji"])} | example sets {len(exs)}/{len(words)}',
      f'| cost ${cost[0]:.4f} | bytes {os.path.getsize(path)}')
