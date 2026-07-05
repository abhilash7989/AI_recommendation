"""
Project 3: AI Recommendation Logic
-----------------------------------
A simple content-based recommendation system that suggests movies to a user
based on their selected interests (genres) using cosine similarity on
TF-IDF-like binary genre vectors.

Pipeline (IPO):
    Input   -> User picks interest tags (genres / keywords).
    Process -> Build item feature vectors, compute similarity with the
               user's preference vector.
    Output  -> Top-N recommended items ranked by similarity score.
"""

import os
import math
import pandas as pd
from collections import Counter

# ---------------------------------------------------------------
# 1. Sample dataset (items with tags)
# ---------------------------------------------------------------
ITEMS = [
    {"title": "Inception",              "tags": ["sci-fi", "action", "thriller"]},
    {"title": "The Dark Knight",        "tags": ["action", "thriller", "drama"]},
    {"title": "Interstellar",           "tags": ["sci-fi", "drama", "adventure"]},
    {"title": "The Notebook",           "tags": ["romance", "drama"]},
    {"title": "Toy Story",              "tags": ["animation", "comedy", "family"]},
    {"title": "Finding Nemo",           "tags": ["animation", "family", "adventure"]},
    {"title": "The Hangover",           "tags": ["comedy"]},
    {"title": "Avengers: Endgame",      "tags": ["action", "sci-fi", "adventure"]},
    {"title": "La La Land",             "tags": ["romance", "drama", "music"]},
    {"title": "The Conjuring",          "tags": ["horror", "thriller"]},
    {"title": "Get Out",                "tags": ["horror", "thriller", "drama"]},
    {"title": "Coco",                   "tags": ["animation", "family", "music"]},
    {"title": "Mad Max: Fury Road",     "tags": ["action", "adventure", "sci-fi"]},
    {"title": "Pride and Prejudice",    "tags": ["romance", "drama"]},
    {"title": "Shrek",                  "tags": ["animation", "comedy", "family"]},
]

ALL_TAGS = sorted({t for item in ITEMS for t in item["tags"]})


# ---------------------------------------------------------------
# 2. Vectorization + similarity
# ---------------------------------------------------------------
def vectorize(tags):
    """Convert a list of tags into a binary feature vector."""
    return [1 if tag in tags else 0 for tag in ALL_TAGS]


def cosine_similarity(a, b):
    """Cosine similarity between two equal-length numeric vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


# ---------------------------------------------------------------
# 3. Recommendation engine
# ---------------------------------------------------------------
def recommend(user_prefs, top_n=5):
    """Return top-N items ranked by similarity to user preferences."""
    user_vec = vectorize(user_prefs)
    scored = []
    for item in ITEMS:
        item_vec = vectorize(item["tags"])
        score = cosine_similarity(user_vec, item_vec)
        overlap = len(set(user_prefs) & set(item["tags"]))
        scored.append((item["title"], item["tags"], score, overlap))
    scored.sort(key=lambda x: (x[2], x[3]), reverse=True)
    return scored[:top_n]


# ---------------------------------------------------------------
# 4. CLI Interface
# ---------------------------------------------------------------
def get_user_input():
    print("\n=== AI Recommendation System ===")
    print("\nAvailable interests:")
    for i, tag in enumerate(ALL_TAGS, 1):
        print(f"  {i:>2}. {tag}")
    raw = input("\nEnter numbers of your interests (comma-separated), "
                "or type tag names: ").strip()
    if not raw:
        return []
    prefs = []
    for token in raw.split(","):
        token = token.strip().lower()
        if token.isdigit():
            idx = int(token) - 1
            if 0 <= idx < len(ALL_TAGS):
                prefs.append(ALL_TAGS[idx])
        elif token in ALL_TAGS:
            prefs.append(token)
    return list(dict.fromkeys(prefs))  # dedupe, keep order


def main():
    prefs = get_user_input()
    if not prefs:
        print("\nNo valid interests provided. Using default: ['action', 'sci-fi']")
        prefs = ["action", "sci-fi"]

    print(f"\nYour preferences: {prefs}")
    results = recommend(prefs, top_n=5)

    print("\n--- Top Recommendations ---")
    print(f"{'Rank':<5}{'Title':<28}{'Score':<8}{'Matched Tags'}")
    print("-" * 70)
    for rank, (title, tags, score, overlap) in enumerate(results, 1):
        matched = ", ".join(sorted(set(prefs) & set(tags))) or "-"
        print(f"{rank:<5}{title:<28}{score:<8.3f}{matched}")

    # Save results
    os.makedirs("outputs", exist_ok=True)
    df = pd.DataFrame(
        [(r + 1, t, round(s, 3), ", ".join(tg)) for r, (t, tg, s, _) in enumerate(results)],
        columns=["Rank", "Title", "Score", "Tags"],
    )
    out_path = os.path.join("outputs", "recommendations.csv")
    df.to_csv(out_path, index=False)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
