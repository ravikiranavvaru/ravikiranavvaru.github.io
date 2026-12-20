import feedparser
import json
import re
import html
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

# Technology news categories and search topics
TOPICS = {
    "Artificial Intelligence":
        "artificial intelligence OR generative AI OR AI agents",

    "Cybersecurity":
        "cybersecurity OR ransomware OR zero trust",

    "Digital Transformation":
        "enterprise digital transformation OR ERP OR cloud computing",

    "Industry 4.0":
        "smart manufacturing OR industrial IoT OR digital twin",

    "Emerging Technology":
        "quantum computing OR private 5G OR robotics OR edge computing"
}

OUTPUT_FILE = Path("news.json")
MAX_PER_CATEGORY = 8


def clean_text(text):
    """Remove HTML tags and clean article descriptions."""
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = html.unescape(text)
    return " ".join(text.split())


def fetch_news(category, query):
    """Retrieve technology headlines from Google News RSS."""
    encoded_query = quote(query)

    url = (
        "https://news.google.com/rss/search?"
        f"q={encoded_query}&hl=en-IN&gl=IN&ceid=IN:en"
    )

    feed = feedparser.parse(url)
    articles = []

    for entry in feed.entries[:MAX_PER_CATEGORY]:

        title = clean_text(entry.get("title", ""))
        link = entry.get("link", "")

        if not title or not link.startswith("https://"):
            continue

        source = "Google News"

        if entry.get("source"):
            source = entry.source.get("title", source)

        summary = clean_text(entry.get("summary", ""))

        # Google News summaries can repeat the headline.
        if title.lower() in summary.lower():
            summary = ""

        published = entry.get("published_parsed")

        if published:
            date = datetime(
                *published[:6],
                tzinfo=timezone.utc
            ).strftime("%Y-%m-%d")
        else:
            date = ""

        articles.append({
            "title": title,
            "summary": summary[:250],
            "category": category,
            "source": source,
            "date": date,
            "url": link,
            "image": ""
        })

    return articles


def main():

    all_articles = []
    seen_links = set()

    for category, query in TOPICS.items():

        print(f"Fetching {category}...")

        try:
            results = fetch_news(category, query)

            for article in results:

                if article["url"] not in seen_links:
                    seen_links.add(article["url"])
                    all_articles.append(article)

        except Exception as error:
            print(f"Error fetching {category}: {error}")

    all_articles.sort(
        key=lambda article: article["date"],
        reverse=True
    )

    # Preserve existing news if every feed fails.
    if not all_articles:
        print("No articles retrieved. Existing news preserved.")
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
