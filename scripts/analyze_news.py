#!/usr/bin/env python3
"""Generate SCL-focused AI analysis from public news headlines."""

import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

NEWS_FILE = Path("news.json")
OUTPUT_FILE = Path("ai_analysis.json")

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

API_URL = (
    "https://generativelanguage.googleapis.com/"
    f"v1beta/models/{MODEL}:generateContent"
)

MAX_ATTEMPTS = 5
RETRY_CODES = {429, 500, 502, 503, 504}


def call_gemini(payload, api_key):
    """Call Gemini with retries for temporary errors."""

    for attempt in range(1, MAX_ATTEMPTS + 1):

        request = urllib.request.Request(
            API_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key
            },
            method="POST"
        )

        try:
            with urllib.request.urlopen(
                request, timeout=90
            ) as response:
                return json.loads(
                    response.read().decode("utf-8")
                )

        except urllib.error.HTTPError as error:
            details = error.read().decode(
                "utf-8", errors="replace"
            )

            print(
                f"Gemini HTTP {error.code}, "
                f"attempt {attempt}/{MAX_ATTEMPTS}"
            )

            if error.code not in RETRY_CODES:
                print(details[:1000])
                raise SystemExit(1)

            if attempt == MAX_ATTEMPTS:
                print("Gemini unavailable after all retries.")
                print(details[:1000])
                raise SystemExit(1)

        except (urllib.error.URLError, TimeoutError) as error:
            print(
                f"Connection error on attempt "
                f"{attempt}/{MAX_ATTEMPTS}: {error}"
            )

            if attempt == MAX_ATTEMPTS:
                raise SystemExit(1)

        delay = min(60, 5 * (2 ** (attempt - 1)))
        delay += random.uniform(0, 2)

        print(f"Retrying in {delay:.1f} seconds...")
        time.sleep(delay)

    raise SystemExit("Gemini request unsuccessful.")


def main():
    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not api_key:
        raise SystemExit("GEMINI_API_KEY is missing.")

    if not NEWS_FILE.exists():
        raise SystemExit("news.json not found.")

    news = json.loads(NEWS_FILE.read_text(encoding="utf-8"))
    articles = news.get("articles", [])

    if not articles:
        raise SystemExit("No news available for AI analysis.")

    selected = []
    counts = {}

    for article in articles:
        category = article.get("category", "Other")

        if counts.get(category, 0) >= 5:
            continue

        title = str(article.get("title", "")).strip()

        if not title:
            continue

        selected.append({
            "category": category,
            "title": title,
            "source": str(article.get("source", ""))
        })

        counts[category] = counts.get(category, 0) + 1

    prompt = f"""
You are a technology intelligence analyst.

Analyse the following PUBLIC news headlines for
Sundaram-Clayton Limited (SCL), an automotive
components and die-casting manufacturer.

Focus areas:
- Cybersecurity
- Artificial Intelligence
- Digital Technology
- Smart Manufacturing
- Business & Technology
- Die Casting Industry

Rules:
1. Use only the supplied headlines.
2. Do not invent facts, figures or business outcomes.
3. Distinguish news developments from possible implications.
4. Make the analysis relevant to manufacturing and SCL.
5. Keep recommendations practical.
6. Return valid JSON only.

Required JSON keys:
"what", "why", "next"

Each value should contain 2-4 concise sentences.

PUBLIC HEADLINES:
{json.dumps(selected, ensure_ascii=False)}
"""

    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": prompt}]
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json"
        }
    }

    result = call_gemini(payload, api_key)

    try:
        text = result["candidates"][0]["content"]["parts"][0]["text"]
        analysis = json.loads(text)

        for key in ("what", "why", "next"):
            if not isinstance(analysis.get(key), str):
                raise ValueError(f"Invalid analysis field: {key}")

    except (KeyError, IndexError, ValueError, TypeError) as error:
        raise SystemExit(f"Invalid Gemini response: {error}")

    output = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "model": MODEL,
        "source": "Gemini AI analysis of public news headlines",
        "what": analysis["what"],
        "why": analysis["why"],
        "next": analysis["next"]
    }

    OUTPUT_FILE.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8"
    )

    print("AI analysis generated successfully.")


if __name__ == "__main__":
    main()
