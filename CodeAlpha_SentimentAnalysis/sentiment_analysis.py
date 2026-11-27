"""
CodeAlpha Data Analytics Internship - TASK 4: Sentiment Analysis
Classifies reviews as Positive / Negative / Neutral with VADER and detects emotions
with a small keyword lexicon.

Run with the built-in sample reviews:   python sentiment_analysis.py
Run with your own CSV (e.g. Amazon):    python sentiment_analysis.py reviews.csv review_text_column
"""
import os
import re
import sys
from collections import Counter

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk

sns.set_theme(style="whitegrid")
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)

try:
    nltk.data.find("sentiment/vader_lexicon.zip")
except LookupError:
    nltk.download("vader_lexicon", quiet=True)

# ------------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------------
SAMPLE = [
    "Absolutely love this phone, the battery lasts two days and the camera is amazing!",
    "Terrible quality. It stopped working after one week and support never replied.",
    "It is okay, does the job but nothing special.",
    "Fast delivery and great packaging. Very happy with my purchase.",
    "Worst purchase ever, I want my money back. Very disappointed.",
    "The sound is decent for the price. Average product.",
    "Excellent value, the screen is gorgeous and the build feels premium.",
    "Screen cracked in a week. Poor build and I am angry about the waste of money.",
    "Not bad, but the charger heats up a lot. I am a bit worried.",
    "Fantastic customer service, they fixed my issue in minutes. Thank you!",
    "The product arrived late and the box was damaged. Frustrating experience.",
    "Works as described. No complaints.",
    "I am so excited to use it every day, best gift I got for myself!",
    "Software keeps crashing and hanging. Awful and annoying.",
    "Good laptop for students, smooth performance and light weight.",
    "Disgusting smell from the plastic, I fear it is not safe.",
    "Packaging was fine. Product is what it says.",
    "Super impressed, would definitely recommend to my friends and family.",
    "Overpriced for what it offers. Sad that I trusted the reviews.",
    "Battery is average, camera is great, price is fair.",
]

if len(sys.argv) >= 3:
    df = pd.read_csv(sys.argv[1])
    TEXT_COL = sys.argv[2]
    df = df.dropna(subset=[TEXT_COL]).rename(columns={TEXT_COL: "text"})
else:
    df = pd.DataFrame({"text": SAMPLE})
print("Reviews loaded:", len(df))

# ------------------------------------------------------------------
# 2. CLEAN TEXT
# ------------------------------------------------------------------
def clean(t):
    t = re.sub(r"http\S+|@\w+|#", "", str(t))
    return re.sub(r"\s+", " ", t).strip()

df["clean_text"] = df["text"].apply(clean)

# ------------------------------------------------------------------
# 3. SENTIMENT CLASSIFICATION (VADER compound score)
# ------------------------------------------------------------------
sia = SentimentIntensityAnalyzer()
df["compound"] = df["clean_text"].apply(lambda t: sia.polarity_scores(t)["compound"])


def label(score):
    if score >= 0.05:
        return "Positive"
    if score <= -0.05:
        return "Negative"
    return "Neutral"


df["sentiment"] = df["compound"].apply(label)
counts = df["sentiment"].value_counts()
print("\nSentiment distribution:\n", counts)
print("\nAverage compound score: %.3f" % df["compound"].mean())

# ------------------------------------------------------------------
# 4. EMOTION DETECTION (simple lexicon)
# ------------------------------------------------------------------
EMOTIONS = {
    "Joy": ["love", "happy", "great", "amazing", "excellent", "fantastic", "excited", "best", "impressed", "gorgeous", "thank"],
    "Anger": ["angry", "worst", "terrible", "awful", "annoying", "frustrating", "disgusting", "refund", "money back"],
    "Sadness": ["sad", "disappointed", "poor", "waste", "regret"],
    "Fear": ["worried", "fear", "unsafe", "not safe", "risk", "heats"],
    "Trust": ["recommend", "reliable", "premium", "works as described", "trusted", "support"],
}


def detect_emotions(t):
    t = t.lower()
    return [e for e, words in EMOTIONS.items() if any(w in t for w in words)] or ["None"]


df["emotions"] = df["clean_text"].apply(detect_emotions)
emo_counts = Counter(e for lst in df["emotions"] for e in lst if e != "None")
print("\nEmotion counts:", dict(emo_counts))

# ------------------------------------------------------------------
# 5. WORDS DRIVING EACH SENTIMENT
# ------------------------------------------------------------------
STOP = set("the a an and or is it was i my to of for in on with this that but so be are as at have has had very not no me they them it's its you your from by just".split())


def top_words(texts, n=8):
    words = [w for t in texts for w in re.findall(r"[a-z']+", t.lower()) if w not in STOP and len(w) > 2]
    return Counter(words).most_common(n)


for s in ["Positive", "Negative"]:
    print(f"\nTop words in {s} reviews:", top_words(df.loc[df.sentiment == s, "clean_text"]))

# ------------------------------------------------------------------
# 6. VISUALS
# ------------------------------------------------------------------
colors = {"Positive": "#2ca02c", "Neutral": "#7f7f7f", "Negative": "#d62728"}
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
order = ["Positive", "Neutral", "Negative"]
sns.countplot(x="sentiment", data=df, order=order, palette=colors, ax=ax[0])
ax[0].set_title("Sentiment distribution")
sns.histplot(df["compound"], bins=15, kde=True, ax=ax[1])
ax[1].set_title("Compound score distribution")
if emo_counts:
    ax[2].bar(emo_counts.keys(), emo_counts.values(), color="#1f77b4")
ax[2].set_title("Emotions detected")
plt.tight_layout()
plt.savefig(f"{OUT}/sentiment_overview.png", dpi=150)
plt.close()

# ------------------------------------------------------------------
# 7. SAVE RESULTS
# ------------------------------------------------------------------
df.drop(columns=["clean_text"]).to_csv(f"{OUT}/sentiment_results.csv", index=False)

pos = counts.get("Positive", 0) / len(df) * 100
neg = counts.get("Negative", 0) / len(df) * 100
print(f"""
INSIGHTS
- {pos:.0f}% of reviews are positive and {neg:.0f}% are negative.
- Praise focuses on battery, camera, screen, delivery and customer service.
- Complaints focus on build quality, crashes, late delivery and refunds.
- Action: fix durability and software stability, and keep investing in support and packaging,
  because these are what customers mention most.
Results saved in ./outputs
""")
