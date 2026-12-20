#!/usr/bin/env python3
"""Generate SCL-focused AI analysis from public news headlines."""

import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

NEWS_FILE = Path("news.json")
OUTPUT_FILE = Path("ai_analysis.json")

# Free-tier availability depends on the Google AI Studio project.
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

API_URL = (
    "https://generativelanguage.googleapis.com/"
    f"v1beta/models/{MODEL}:generateContent"
)


def main():
    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not api_key:
        sys.exit("GEMINI_API_KEY is missing.")

    if not NEWS_FILE.exists():
        sys.exit("news.json not found.")

    news = json.loads(NEWS_FILE.read_text(encoding="utf-8"))
    articles = news.get("articles", [])

    if not articles:
        sys.exit("No news articles available for AI analysis.")

    # Limit input to selected public headlines.
    selected = []
    categories_seen = {}

    for article in articles:
        category = article.get("category", "Other")
        count = categories_seen.get(category, 0)

        if count >= 5:
            continue

        title = str(article.get("title", "")).strip()
        source = str(article.get("source", "")).strip()

        if not title:
            continue

        selected.append({
            "category": category,
            "title": title,
            "source": source
        })

        categories_seen[category] = count + 1

    prompt = f"""
You are a technology intelligence analyst.

Analyse the following PUBLIC news headlines for
Sundaram-Clayton Limited (SCL), an automotive
components and die-casting manufacturer.

Business context:
- Manufacturing and die casting
- Cybersecurity and operational resilience
- Artificial intelligence
- Smart factories and Industry 4.0
- Digital transformation
- R&D, quality and productivity

IMPORTANT RULES:
1. Use only the supplied headlines.
2. Do not invent facts, financial figures or outcomes.
3. Clearly distinguish reported developments from possible implications.
4. Keep recommendations practical and concise.
5. Do not claim that SCL has implemented any technology.
6. Do not include confidential business information.
7. Return valid JSON only, with exactly these keys:
   "what", "why", "next"

Each value must be a concise paragraph of 2-4 sentences.
The "what" section must summarize important developments.
The "why" section must explain potential relevance to SCL.
The "next" section must suggest practical areas to evaluate.

Public news headlines:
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
        with urllib.request.urlopen(request, timeout=90) as response:
            result = json.loads(response.read().decode("utf-8"))

    except urllib.error.HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        print(f"Gemini API HTTP error: {error.code}")
        print(details[:1000])
        sys.exit(1)

    except Exception as error:
        sys.exit(f"Gemini request failed: {error}")

    try:
        text = result["candidates"][0]["content"]["parts"][0]["text"]
        analysis = json.loads(text)

        for field in ("what", "why", "next"):
            if not isinstance(analysis.get(field), str):
                raise ValueError(f"Missing or invalid field: {field}")

    except (KeyError, IndexError, ValueError, TypeError) as error:
        sys.exit(f"Invalid Gemini response: {error}")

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
