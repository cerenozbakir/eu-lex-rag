"""Download acts from EUR-Lex by CELEX number.

EUR-Lex occasionally answers automated requests with a bot-check page. If that
happens, open the printed URL in a browser, save the page as HTML into
``data/raw/<CELEX>_<lang>.html`` and run ``eurag ingest`` again.
"""

from __future__ import annotations

from pathlib import Path

import requests

URL = "https://eur-lex.europa.eu/legal-content/{lang}/TXT/HTML/?uri=CELEX:{celex}"

# A few acts that make a good multilingual corpus.
PRESETS = {
    "ai-act": "32024R1689",  # Artificial Intelligence Act
    "gdpr": "32016R0679",  # General Data Protection Regulation
    "dsa": "32022R2065",  # Digital Services Act
}


def url_for(celex: str, lang: str) -> str:
    return URL.format(lang=lang.upper(), celex=celex)


def fetch(celex: str, lang: str, out_dir: Path, timeout: int = 60) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{celex}_{lang}.html"
    if out.exists():
        return out
    url = url_for(celex, lang)
    resp = requests.get(url, timeout=timeout, headers={"User-Agent": "eurag/0.1 (research)"})
    resp.raise_for_status()
    if 'id="art_1"' not in resp.text and "Article 1" not in resp.text:
        raise RuntimeError(
            f"EUR-Lex did not return the act text (bot check?). "
            f"Download it manually from {url} and save it as {out}"
        )
    out.write_text(resp.text, encoding="utf-8")
    return out
