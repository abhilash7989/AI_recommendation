# Project 3: AI Recommendation Logic

A simple **content-based recommendation system** that suggests items (movies)
to a user based on their selected interests using **cosine similarity** on
binary tag-feature vectors.

---

## Goal
Create a simple recommendation system based on user preferences.

## Key Requirements
- Take user input (choices or interests)
- Match preferences using logic / similarity
- Display recommended items

## Key Skills Demonstrated
- Logic building
- Pattern matching
- Recommendation concepts (content-based filtering, cosine similarity)

---

## IPO Framework

| Stage    | Description |
|----------|-------------|
| **Input**   | User selects interest tags (e.g. `action`, `sci-fi`, `romance`) |
| **Process** | Each item is converted to a binary tag vector. User preferences are converted the same way. Cosine similarity is computed between user vector and every item vector. |
| **Output**  | Top-N items ranked by similarity score are displayed and saved to `outputs/recommendations.csv`. |

---

## Algorithm

1. **Build vocabulary** — collect all unique tags from the item catalog.
2. **Vectorize** — represent each item and the user profile as a binary vector
   over the tag vocabulary.
3. **Score** — compute cosine similarity:  
   `sim(u, i) = (u · i) / (||u|| * ||i||)`
4. **Rank** — sort items by score (with matched-tag count as tiebreaker).
5. **Recommend** — return the top-N items.

---

## Project Structure

```
ai_recommendation/
├── main.py               # Complete recommendation pipeline
├── requirements.txt      # Dependencies
├── README.md             # This file
└── outputs/              # Auto-generated results (CSV)
```

---

## How to Run

```bash
pip install -r requirements.txt
python main.py
```

You'll be prompted to enter interests by number or name, e.g.:

```
Enter numbers of your interests (comma-separated): 1, 3, 8
```

or

```
Enter numbers of your interests (comma-separated): action, sci-fi
```

---

## Example Output

```
Your preferences: ['action', 'sci-fi']

--- Top Recommendations ---
Rank Title                       Score   Matched Tags
----------------------------------------------------------------------
1    Mad Max: Fury Road          0.816   action, sci-fi
2    Avengers: Endgame           0.816   action, sci-fi
3    Inception                   0.816   action, sci-fi
4    Interstellar                0.408   sci-fi
5    The Dark Knight             0.408   action
```

---

## Extensions

- Add **collaborative filtering** using a user-rating matrix.
- Replace binary vectors with **TF-IDF** weighting.
- Add a **web UI** (Streamlit / Flask).
- Persist user history and produce personalized ranking over time.
