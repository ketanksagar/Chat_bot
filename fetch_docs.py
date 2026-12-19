""" Downloading the Wikipedia articles used as the data for chatgpt.py.

Run once, on your own computer (needs internet):
    python fetch_docs.py

Each article is saved as a plain-text file in data/. Wikipedia text is licensed
CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/).

"""
import json
import os
import sys
import urllib.parse
import urllib.request

DATA_FOLDER = "data"
API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "assignment_study_data/1.0 (Intro to AI course assignment)"

# (Wikipedia article title, file name)
ARTICLES = [
    ("Artificial intelligence", "Artificial_intelligence.txt"),
    ("Machine learning", "Machine_learning.txt"),
    ("Neural network (machine learning)", "Neural_network.txt"),
    ("Transformer (deep learning)", "Transformer.txt"),
    ("Large language model", "Large_language_model.txt"),
    ("Retrieval-augmented generation", "Retrieval_augmented_generation.txt"),
    ("Word embedding", "Word_embedding.txt"),
]


def fetch_text(title):
    """Return (resolved title, plain text) of one Wikipedia article."""
    params = urllib.parse.urlencode({
        "action": "query", "prop": "extracts", "explaintext": 1,
        "titles": title, "redirects": 1, "format": "json", "formatversion": 2,
    })
    request = urllib.request.Request(f"{API}?{params}", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        data = json.load(response)
    page = data["query"]["pages"][0]
    text = page.get("extract", "")
    if not text:
        raise ValueError(f"no text returned for '{title}'")
    return page["title"], text


def main():
    os.makedirs(DATA_FOLDER, exist_ok=True)
    for title, filename in ARTICLES:
        try:
            resolved, text = fetch_text(title)
        except Exception as error:
            sys.exit(f"Could not download '{title}': {error}")
        url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(resolved.replace(" ", "_"), safe="()")
        path = os.path.join(DATA_FOLDER, filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"{resolved}\nSource: {url} (CC BY-SA 4.0)\n\n{text}\n")
        print(f"saved {path}  ({len(text):,} characters)")

    others = [n for n in os.listdir(DATA_FOLDER) if n not in {f for _, f in ARTICLES}]
    if others:
        print("\nNote: data/ also contains other files, and chatgpt.py will read them too:")
        for name in others:
            print("  ", name)
        print("Move them out of data/ if you only want the 7 Wikipedia articles.")


if __name__ == "__main__":
    main()
