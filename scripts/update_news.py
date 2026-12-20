#!/usr/bin/env python3

import json
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

# Technology Intelligence: Six news categories
QUERIES = {
    "Cybersecurity": "cybersecurity ransomware vulnerability",
    "Artificial Intelligence": "artificial intelligence enterprise AI",
    "Digital Technology": "cloud ERP digital transformation",
    "Smart Manufacturing": "smart manufacturing industry 4.0 industrial IoT",
    "Business & Technology": "technology investment manufacturing business",
    "Die Casting Industry": "aluminium die casting automotive components"
}

articles = []

for category, query in QUERIES.items():

    params = urllib.parse.urlencode({
        "q": query,
        "hl": "en-IN",
        "gl": "IN",
        "ceid": "IN:en"
    })

    url = "https://news.google.com/rss/search?" + params

    try:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0"}
        )

        with urllib.request.urlopen(request, timeout=25) as response:
            root = ET.fromstring(response.read())

        for entry in root.findall("./channel/item")[:12]:

            title = (entry.findtext("title") or "").strip()
            link = (entry.findtext("link") or "").strip()

            if not title or not link.startswith("https://"):
                continue

            source = entry.find("source")
            source_name = (
                source.text.strip()
                if source is not None and source.text
                else "Google News"
            )

            raw_date = entry.findtext("pubDate") or ""

            try:
                date = parsedate_to_datetime(
                    raw_date
                ).astimezone(timezone.utc).isoformat()
            except (TypeError, ValueError):
                date = ""

            articles.append({
                "category": category,
                "title": title,
                "url": link,
                "source": source_name,
                "date": date
            })

        print(category, "collected")

    except Exception as error:
        print("Warning:", category, error)

if not articles:
    raise SystemExit(
        "No news collected. Existing news.json remains unchanged."
    )

output = {
    "updated_at": datetime.now(timezone.utc).isoformat(),
    "articles": articles
}

# Save news.json in the repository root
Path("news.json").write_text(
    json.dumps(output, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8"
)

print("Saved", len(articles), "articles")
