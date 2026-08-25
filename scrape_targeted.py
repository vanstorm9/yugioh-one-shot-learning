#!/usr/bin/env python3
"""
Targeted real-world eval scraper.

Searches for *specific card names* across Reddit RSS, Flickr, and
direct web searches so that ground truth is known from the query.

Each downloaded image is then shown to the running Claude process via
the Read tool for verification — we confirm the card in the image
matches the search term and reject cosplay/art/non-card images.

Output:  eval_real_world/images/{cardslug}_{source}_{n}.jpg
         eval_real_world/manifest.json  (with label pre-set to card name)

Usage:
  python scrape_targeted.py
  python scrape_targeted.py --cards "Dark Magician" "Kuriboh" "Raigeki"
  python scrape_targeted.py --per-card 8
"""

import os
import re
import sys
import json
import time
import random
import argparse
import requests
from pathlib import Path
from urllib.parse import quote_plus, quote

MANIFEST  = "eval_real_world/manifest.json"
OUT_DIR   = "eval_real_world/images"
PER_CARD  = 8     # images to download per card (before visual filtering)

# Cards confirmed to be in cardDatabaseFull/
DEFAULT_CARDS = [
    "Dark Magician",
    "Kuriboh",
    "Raigeki",
    "Pot of Greed",
    "Monster Reborn",
    "Change of Heart",
    "Mystical Space Typhoon",
    "Call of the Haunted",
    "Graceful Charity",
    "Injection Fairy Lily",
    "Dark Magician Girl",
    "Exodia the Forbidden One",
    "Barrel Dragon",
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "text/html,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


def _card_slug(name):
    return re.sub(r'[^a-z0-9]+', '_', name.lower()).strip('_')


def _get(url, params=None, timeout=15):
    try:
        r = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
        r.raise_for_status()
        return r
    except Exception as e:
        print(f"    GET failed {url[:70]}: {e}")
        return None


def _download(url, dest):
    try:
        r = requests.get(url, headers=HEADERS, timeout=18, stream=True)
        if r.status_code != 200:
            return False
        data = b""
        for chunk in r.iter_content(8192):
            data += chunk
            if len(data) > 10_000_000:
                return False
        if len(data) < 8_000:
            return False
        with open(dest, "wb") as f:
            f.write(data)
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Reddit RSS search  (no auth needed)
# ---------------------------------------------------------------------------

def search_reddit(card_name, n=PER_CARD):
    """Search r/yugioh RSS for posts containing the card name."""
    urls = []
    queries = [
        f'"{card_name}"',
        f'{card_name} card',
    ]
    for q in queries:
        if len(urls) >= n:
            break
        r = _get("https://www.reddit.com/r/yugioh/search.rss",
                 params={"q": q, "sort": "relevance", "t": "year", "limit": 25})
        if not r:
            time.sleep(2)
            continue
        # Extract i.redd.it direct image URLs
        for m in re.findall(r'(https://i\.redd\.it/[^\s"<&]+)', r.text):
            if m not in urls:
                urls.append(m)
        # Also preview.redd.it
        for m in re.findall(r'(https://preview\.redd\.it/[^\s"<&]+\.(?:jpg|jpeg|png))', r.text):
            clean = m.split("?")[0]
            if clean not in urls:
                urls.append(clean)
        time.sleep(random.uniform(1.5, 3.0))  # respect rate limits
    return urls[:n]


# ---------------------------------------------------------------------------
# Flickr RSS  (tag-based, no API key)
# ---------------------------------------------------------------------------

def search_flickr(card_name, n=PER_CARD):
    """Search Flickr for photos tagged with the card name."""
    slug = _card_slug(card_name).replace("_", "")  # "darkmagician"
    urls = []
    tags_to_try = [slug, f"yugioh{slug}", f"yugioh,{card_name.lower().replace(' ','')}"]
    for tag in tags_to_try:
        if len(urls) >= n:
            break
        r = _get("https://api.flickr.com/services/feeds/photos_public.gne",
                 params={"tags": tag, "format": "json", "nojsoncallback": 1})
        if not r:
            continue
        try:
            data = r.json()
        except Exception:
            continue
        for item in data.get("items", []):
            url = item.get("media", {}).get("m", "").replace("_m.", "_b.")
            if url and url not in urls:
                urls.append(url)
        time.sleep(1)
    return urls[:n]


# ---------------------------------------------------------------------------
# DuckDuckGo image fallback  (keyword → image search)
# ---------------------------------------------------------------------------

def search_ddg(card_name, n=PER_CARD):
    """
    DuckDuckGo image search. Requires getting a vqd token first.
    Falls back gracefully if blocked.
    """
    urls = []
    query = f"yugioh {card_name} card photo"

    # Step 1: get vqd token
    r = _get("https://duckduckgo.com/", params={"q": query})
    if not r:
        return []
    vqd_m = re.search(r'vqd=([\d-]+)', r.text)
    if not vqd_m:
        return []

    time.sleep(0.5)
    r2 = _get("https://duckduckgo.com/i.js",
              params={"l": "us-en", "o": "json", "q": query,
                      "vqd": vqd_m.group(1), "f": ",,,,,", "p": "1"})
    if not r2:
        return []
    try:
        results = r2.json().get("results", [])
        for item in results[:n * 2]:
            url = item.get("image", "")
            if url and re.search(r'\.(jpg|jpeg|png)', url, re.I) and url not in urls:
                urls.append(url)
    except Exception:
        pass
    return urls[:n]


# ---------------------------------------------------------------------------
# Main download loop
# ---------------------------------------------------------------------------

def scrape_card(card_name, existing_urls, manifest, n=PER_CARD):
    slug = _card_slug(card_name)
    saved = []

    print(f"\n  Searching Reddit...")
    reddit_urls = search_reddit(card_name, n)
    print(f"  Searching Flickr...")
    flickr_urls = search_flickr(card_name, n // 2)
    print(f"  Searching DuckDuckGo...")
    ddg_urls = search_ddg(card_name, n)

    all_urls = reddit_urls + flickr_urls + ddg_urls
    # Deduplicate
    seen = set()
    unique = []
    for u in all_urls:
        if u not in seen and u not in existing_urls:
            seen.add(u)
            unique.append(u)

    print(f"  {len(unique)} unique candidate URLs from all sources")

    for url in unique:
        if len(saved) >= n:
            break
        idx = len(manifest)
        ext = url.rsplit(".", 1)[-1].lower().split("?")[0]
        if ext not in ("jpg", "jpeg", "png"):
            ext = "jpg"
        fname = f"{slug}_{idx:03d}.{ext}"
        dest  = os.path.join(OUT_DIR, fname)

        ok = _download(url, dest)
        if ok:
            source = ("reddit" if "redd.it" in url
                      else "flickr" if "flickr" in url else "ddg")
            entry = {
                "idx":    idx,
                "source": source,
                "url":    url,
                "file":   fname,
                "label":  card_name,   # pre-labeled — we searched for this card
            }
            manifest.append(entry)
            existing_urls.add(url)
            saved.append(entry)
            print(f"  [{len(saved):2d}] {fname}  ({source})")
        time.sleep(random.uniform(0.4, 1.0))

    return saved


def run(cards, per_card):
    os.makedirs(OUT_DIR, exist_ok=True)

    manifest = []
    if os.path.exists(MANIFEST):
        with open(MANIFEST) as f:
            manifest = json.load(f)
    existing_urls = {e["url"] for e in manifest}

    total_new = 0
    for card_name in cards:
        print(f"\n{'='*60}")
        print(f"  Card: {card_name}  (target {per_card} images)")
        print(f"{'='*60}")
        new = scrape_card(card_name, existing_urls, manifest, per_card)
        total_new += len(new)
        print(f"  → saved {len(new)} images for '{card_name}'")

    with open(MANIFEST, "w") as f:
        json.dump(manifest, f, indent=2)

    labeled = [e for e in manifest if e.get("label")]
    print(f"\nDone. {total_new} new images. Manifest: {len(manifest)} total, {len(labeled)} labeled.")
    print(f"Run:  python eval_real_world.py  to evaluate.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards",    nargs="+", default=DEFAULT_CARDS)
    ap.add_argument("--per-card", type=int,  default=PER_CARD)
    args = ap.parse_args()
    run(args.cards, args.per_card)
