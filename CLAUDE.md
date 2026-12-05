# Kiku PoC

A personal iPhone PWA: a vertical feed of short Japanese YouTube clips with timed lines, Vietnamese
meanings and kanji tracking. Live at https://teenam.github.io/kiku-poc/ (GitHub Pages from `main`).
The research and decisions live in the Obsidian vault note "Japanese immersion feed app"
(`~/Library/Mobile Documents/iCloud~md~obsidian/Documents/Main/Knowledge/wiki/`).

## Files
- `index.html`: the whole app. Plain HTML/CSS/JS, no build step, no framework.
- `data.json`: clips, words, translations, kanji. Generated; never edit by hand.
- `build.py`: subtitles (yt-dlp json3) + KANJIDIC2 + Unihan + look-alike kanji → `data.json`.
  Needs `fugashi` + `unidic-lite`. Inputs (subs/, dl/) are not in the repo.
- `enrich.py`: adds Vietnamese with OpenRouter (Claude Haiku 5.5, DeepSeek). Japanese → Vietnamese
  directly, never through English. Needs `OPENROUTER_API_KEY`; responses cached in
  `enrich_cache.json` (git-ignored). Run with `/usr/bin/python3` (python.org's Python lacks certs).

## Rules
- The page is public: no API key or personal data in anything served. All AI runs at build time.
- Test in a 375 px phone view. Localhost is muted on purpose; add `?sound=1` to hear it.
- The one YouTube player sits under the feed and follows the live card; never create one iframe per
  clip (iOS needs a tap per player for sound).
- Commit to `main` and push; Pages redeploys in about a minute.
