import feedparser
import json
import re
import html
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

OUTPUT_FILE = Path("news.json")

CATEGORIES = {
    "Artificial Intelligence": [
        "artificial intelligence OR generative AI OR AI agents",
        "AI India OR artificial intelligence India"
    ],
    "Cybersecurity": [
        "cybersecurity OR ransomware OR cyber attack",
        "cyber attack India OR CERT-In OR data breach India"
    ],
    "Digital Transformation": [
        "enterprise digital transformation OR ERP OR cloud computing",
        "digital transformation India OR enterprise technology India"
    ],
    "Industry 4.0": [
        "smart manufacturing OR industrial IoT OR digital twin",
        "smart factory India OR manufacturing automation India"
    ],
    "Emerging Technology": [
        "quantum computing OR private 5G OR edge computing",
        "quantum technology India OR private 5G India"
    ]
}

MAX_PER_FEED = 8
MAX_PER_CATEGORY = 8


def clean_text(text):
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = html.unescape(text)
    return " ".join(text.split())


def fetch_feed(query, category, region):

    url = (
        "https://news.google.com/rss/search?"
        f"q={quote(query)}&hl=en-IN&gl=IN&ceid=IN:en"
    )

    feed = feedparser.parse(url)
    results = []

    for entry in feed.entries[:MAX_PER_FEED]:

        title = clean_text(entry.get("title", ""))
        link = entry.get("link", "")

        if not title or not link.startswith("https://"):
            continue

        source = "Google News"

        if entry.get("source"):
            source = entry.source.get("title", source)

        published = entry.get("published_parsed")

        if published:
            date = datetime(
                *published[:6],
                tzinfo=timezone.utc
            ).strftime("%Y-%m-%d")
        else:
            date = ""

        summary = clean_text(entry.get("summary", ""))

        if title.lower() in summary.lower():
            summary = ""

        results.append({
            "title": title,
            "summary": summary[:250],
            "category": category,
            "region": region,
            "source": source,
            "date": date,
            "url": link,
            "image": ""
        })

    return results


def normalize_title(title):
    title = title.lower()
    title = re.sub(r"[^a-z0-9 ]", "", title)
    return " ".join(title.split())


def main():

    all_articles = []
    seen_titles = set()
    seen_links = set()

    for category, queries in CATEGORIES.items():

        category_articles = []

        global_query = queries[0]
        india_query = queries[1]

        for region, query in [
            ("India", india_query),
            ("Global", global_query)
        ]:

            print(f"Fetching {category} - {region}")

            try:
                articles = fetch_feed(query, category, region)

                for article in articles:

                    title_key = normalize_title(article["title"])

                    if (
                        title_key not in seen_titles
                        and article["url"] not in seen_links
                    ):

                        seen_titles.add(title_key)
                        seen_links.add(article["url"])

                        category_articles.append(article)

            except Exception as error:
                print("Feed error:", error)

        # Limit articles per category
        category_articles = category_articles[:MAX_PER_CATEGORY]

        all_articles.extend(category_articles)

    # Sort newest first
    all_articles.sort(
        key=lambda article: article["date"],
        reverse=True
    )

    if not all_articles:
        print("No news retrieved. Existing news preserved.")
        return

    output = {
        "updated": datetime.now(timezone.utc).isoformat(),
        "articles": all_articles
    }

    OUTPUT_FILE.write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print(f"Saved {len(all_articles)} articles.")


if __name__ == "__main__":
    main()
