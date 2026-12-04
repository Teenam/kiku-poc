# Kiku-style Japanese feed — proof of concept

A phone web app: swipe short Japanese clips (YouTube's embedded player), tap a line to jump to it, tap a kanji for its Hán Việt reading, and mark the kanji you know.

- `index.html` — the app (no build step)
- `data.json` — clips, timed lines with furigana, kanji data; made by `build.py`
- `build.py` — builds `data.json` from YouTube subtitles (yt-dlp), KANJIDIC2 and Unicode Unihan

Kanji data: KANJIDIC2 © EDRDG, CC BY-SA 4.0. Unihan © Unicode, Inc. Videos and subtitles belong to their creators and play through YouTube's official embed.
