# Raw listings

`app/ingest.py` reads a JSON file shaped like `example.json`:

```json
[{"source_url": "https://...", "text": "full text of the listing"}]
```

## How to collect listings (start manual, automate later)

1. **Week 1: by hand.** Open 50 to 100 real internship pages (YC Work at a Startup, Wellfound,
   company career pages), copy the listing text, and paste it into `listings.json`
   with its URL. That's enough for a first version and for your eval set.
2. **Week 2: a small fetcher** for one or two sources that allow it. Check each site's
   `robots.txt` and terms first, wait a few seconds between requests, and only store
   the public listing text. Many job boards forbid scraping; respect that.

`listings.json` is in `.gitignore` so you don't publish copied listing text.
