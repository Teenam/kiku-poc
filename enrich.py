"""Add Vietnamese to data.json with LLMs on OpenRouter (build time, on the Mac). Japanese → Vietnamese
directly in every prompt: no English in, no English out.
  Claude Haiku 5.5: each line's translation, with the whole clip as context; each kanji word's Hán Việt.
  DeepSeek (pro):   each line's explanation (slang, jokes, nuance); every word's short gloss and its role
                    in the sentence.
  Claude Haiku 5.5: each kanji's Vietnamese meaning (DeepSeek pro was too slow for 500 kanji).
  DeepSeek (flash): two example sentences per kanji word.
Usage: OPENROUTER_API_KEY=... python3 enrich.py data.json
Responses are cached in enrich_cache.json, so a rerun costs nothing.
"""
import json, os, re, sys, hashlib, threading, unicodedata, urllib.request
from concurrent.futures import ThreadPoolExecutor

HAIKU, DS_PRO, DS_FLASH = 'anthropic/claude-haiku-5.5', '~deepseek/deepseek-pro-latest', '~deepseek/deepseek-flash-latest'
KANJI = re.compile(r'[一-鿿㐀-䶿]')
PUNCT = re.compile(r'^[\s、。！？!?「」『』（）()…・ー〜~,.\-]+$')
path = sys.argv[1]
D = json.load(open(path, encoding='utf-8'))
cache_path = os.path.join(os.path.dirname(os.path.abspath(path)), 'enrich_cache.json')
cache = json.load(open(cache_path, encoding='utf-8')) if os.path.exists(cache_path) else {}
lock, cost = threading.Lock(), [0.0]

def ask(model, system, user):
    key = hashlib.sha256((model + system + user).encode()).hexdigest()
    if key in cache:
        return cache[key]
    body = json.dumps({'model': model, 'temperature': 0.3, 'response_format': {'type': 'json_object'},
                       'usage': {'include': True},
                       'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]}).encode()
    for attempt in range(3):
        try:
            req = urllib.request.Request('https://openrouter.ai/api/v1/chat/completions', body, {
                'Authorization': 'Bearer ' + os.environ['OPENROUTER_API_KEY'], 'Content-Type': 'application/json'})
            r = json.load(urllib.request.urlopen(req, timeout=400))
            txt = r['choices'][0]['message']['content']
            out = json.loads(txt[txt.find('{'):txt.rfind('}') + 1])
            break
        except Exception as e:
            print('retry', model, e, file=sys.stderr)
            if attempt == 2:
                return {}
    with lock:
        cost[0] += float((r.get('usage') or {}).get('cost') or 0)
        cache[key] = out
        json.dump(cache, open(cache_path, 'w', encoding='utf-8'), ensure_ascii=False)
    return out

nfc = lambda s: unicodedata.normalize('NFC', str(s).strip())
word_text = lambda w: ''.join(p[0] for p in w['p'])
def numbered(c):
    return '\n'.join(f'{i}: ' + ' | '.join(f'{n}:{word_text(w)}' for n, w in enumerate(l['w'])) for i, l in enumerate(c['lines']))

# ---------- 1. line translations + word Hán Việt (Haiku; prompt unchanged so the cache still hits)
SYS_LINES = """You translate Japanese video subtitles for a Vietnamese learner of Japanese.
You get every subtitle line of one clip, split into words with |, each word numbered.
Return JSON: {"lines":[{"vi":"...","words":{"<n>":{"hv":["..."],"vi":"..."}}}]}, one entry per line, in order.
- "vi": a natural Vietnamese translation of the line, using the other lines as context.
- "words": only words that contain kanji. "hv": the Sino-Vietnamese (Hán Việt) reading of each kanji in the word, in order, one lowercase syllable per kanji, chosen for this word's meaning (学校 → ["học","hiệu"], 会社 → ["hội","xã"], 寒い → ["hàn"]). "vi": what the word means here, in 1-4 Vietnamese words."""

# ---------- 2. explanations and glosses (DeepSeek pro)
SYS_EXPLAIN = """Bạn là giáo viên tiếng Nhật người Việt. Giải thích trực tiếp từ tiếng Nhật sang tiếng Việt, không dùng tiếng Anh.
Bạn nhận toàn bộ phụ đề của một đoạn video, mỗi dòng đã tách từ bằng |, mỗi từ có số.
Trả về JSON: {"lines":[{"x":"...","words":{"<n>":{"g":"...","x":"..."}}}]}, mỗi dòng một mục, đúng thứ tự.
- "x" của dòng: giải thích câu cho người Việt trong 1-3 câu: ý thật sự, sắc thái, tiếng lóng, câu đùa, cách nói địa phương hay bối cảnh văn hoá Nhật nếu có; nếu câu đơn giản thì nêu điểm ngữ pháp đáng chú ý nhất.
- "words": mọi từ trừ dấu câu. "g": nghĩa tiếng Việt thông dụng ngắn gọn (1-3 từ) của từ này trong câu, như từ điển Nhật–Việt sẽ dịch, không phải âm Hán Việt; để "" cho trợ từ, trợ động từ và đuôi câu. "x": vai trò của từ trong câu này, 1-2 câu: với trợ từ/trợ động từ/đuôi câu thì giải thích chức năng ngữ pháp và vì sao dùng ở đây; với từ thường thì nêu dạng gốc, dạng chia và sắc thái."""

# ---------- 3. kanji meanings (DeepSeek pro)
SYS_KANJI = """Với mỗi chữ kanji, cho nghĩa tiếng Việt (2-6 từ) như cách chữ đó được dùng trong tiếng Nhật, cho người Việt học tiếng Nhật, và âm Hán Việt chính (một âm tiết, chữ thường). Dịch trực tiếp, không qua tiếng Anh.
Mỗi dòng có âm On, âm Kun và các âm Hán Việt ứng viên để tham khảo.
Trả về JSON: {"<kanji>":{"vi":"...","hv":"..."}}."""

# ---------- 4. example sentences (DeepSeek flash)
SYS_EX = """Với mỗi từ tiếng Nhật, viết 2 câu ví dụ tự nhiên, ngắn (dưới 20 chữ), trình độ N5-N3, dùng từ đó với cùng nghĩa như trong ngữ cảnh đã cho.
Trả về JSON: {"<từ>":[{"ja":"câu tiếng Nhật","kana":"cả câu viết bằng hiragana","vi":"bản dịch tiếng Việt tự nhiên"}]}. Không dùng tiếng Anh."""

def run_clip(c):
    return ask(HAIKU, SYS_LINES, f'Video: {c["title"]}\n\n' + numbered(c)), ask(DS_PRO, SYS_EXPLAIN, f'Video: {c["title"]}\n\n' + numbered(c))

with ThreadPoolExecutor(8) as ex:
    clip_out = list(ex.map(run_clip, D['clips']))

for c, (tr, xp) in zip(D['clips'], clip_out):
    for l, o, ox in zip(c['lines'], tr.get('lines', []) + [{}] * 99, xp.get('lines', []) + [{}] * 99):
        l['vi'] = o.get('vi', '')
        l['x'] = nfc(ox.get('x', ''))
        for n, wo in (o.get('words') or {}).items():
            if str(n).isdigit() and int(n) < len(l['w']):
                w = l['w'][int(n)]
                hv = [nfc(x).lower() for x in wo.get('hv') or []]
                if len(hv) == len(KANJI.findall(word_text(w))):
                    w['hv'] = hv
                if wo.get('vi'):
                    w['vi'] = nfc(wo['vi'])
        for n, wo in (ox.get('words') or {}).items():
            if str(n).isdigit() and int(n) < len(l['w']):
                w = l['w'][int(n)]
                if PUNCT.match(word_text(w)):
                    continue
                if wo.get('g'):
                    w['g'] = nfc(wo['g'])
                if wo.get('x'):
                    w['x'] = nfc(wo['x'])

# kanji meanings, no English hints
items = [f'{k}: On {"、".join(v.get("on", [])) or "-"} | Kun {"、".join(v.get("kun", [])) or "-"} | Hán Việt {", ".join(v.get("hv", [])) or "-"}'
         for k, v in sorted(D['kanji'].items())]
with ThreadPoolExecutor(8) as ex:
    parts = list(ex.map(lambda i: ask(HAIKU, SYS_KANJI, '\n'.join(items[i:i + 60])), range(0, len(items), 60)))
kv = {k: v for p in parts for k, v in p.items()}
for k, v in D['kanji'].items():
    o = kv.get(k) or {}
    if o.get('vi'):
        v['vi'] = nfc(o['vi'])
    cands = [nfc(x).lower() for x in v.get('hv', [])]
    h = nfc(o.get('hv') or '').lower()
    v['hv'] = ([h] if h in cands else []) + [x for x in cands if x != h] if h in cands else cands
    v.pop('mean', None)  # English meanings no longer shown

# example sentences per kanji word
words = {}
for c in D['clips']:
    for l in c['lines']:
        for w in l['w']:
            t = word_text(w)
            if KANJI.search(t) and w.get('b') not in words:
                words[w.get('b') or t] = l['text']
wl = [f'{b} (ngữ cảnh: {ctx})' for b, ctx in words.items()]
with ThreadPoolExecutor(8) as ex:
    parts = list(ex.map(lambda i: ask(DS_FLASH, SYS_EX, '\n'.join(wl[i:i + 30])), range(0, len(wl), 30)))
exs = {}
for p in parts:
    for k, v in p.items():
        k = re.sub(r'\s*\(.*$', '', k)
        if isinstance(v, list):
            exs[k] = [{'ja': nfc(e.get('ja', '')), 'kana': nfc(e.get('kana', '')), 'vi': nfc(e.get('vi', ''))} for e in v[:2] if isinstance(e, dict)]
D['ex'] = {k: v for k, v in exs.items() if k in words}

# reconcile word Hán Việt with the dictionaries, fill words the model skipped
fixed = 0
for c in D['clips']:
    for l in c['lines']:
        for w in l['w']:
            ks = KANJI.findall(word_text(w))
            if not ks:
                w.pop('hv', None); continue
            got, out = w.get('hv') or [None] * len(ks), []
            for k, h in zip(ks, got):
                ok = D['kanji'].get(k, {}).get('hv', [])
                if h and h in ok:
                    out.append(h)
                else:
                    out.append(ok[0] if ok else (h or '')); fixed += 1
            w['hv'] = out

json.dump(D, open(path, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
allw = [w for c in D['clips'] for l in c['lines'] for w in l['w'] if not PUNCT.match(word_text(w))]
nl = sum(len(c['lines']) for c in D['clips'])
print(f'lines vi {sum(1 for c in D["clips"] for l in c["lines"] if l.get("vi"))}/{nl}',
      f'explained {sum(1 for c in D["clips"] for l in c["lines"] if l.get("x"))}/{nl}',
      f'words with role {sum(1 for w in allw if w.get("x"))}/{len(allw)}',
      f'kanji vi {sum(1 for v in D["kanji"].values() if v.get("vi"))}/{len(D["kanji"])}',
      f'example sets {len(D["ex"])}/{len(words)}', f'hv fixed {fixed}', f'cost ${cost[0]:.4f}',
      f'bytes {os.path.getsize(path)}')
