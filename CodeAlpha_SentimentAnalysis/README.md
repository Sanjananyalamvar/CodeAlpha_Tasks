# CodeAlpha_SentimentAnalysis
**CodeAlpha Data Analytics Internship - Task 4: Sentiment Analysis**

## Objective
Classify product reviews as positive, negative or neutral, detect emotions, and turn the results into business insight.

## Method
1. Clean text (links, mentions, extra spaces)
2. VADER lexicon compound score: >= 0.05 Positive, <= -0.05 Negative, otherwise Neutral
3. Emotion detection with a keyword lexicon (joy, anger, sadness, fear, trust)
4. Top words per sentiment, charts, and a results CSV

## How to run
```
pip install -r requirements.txt
python sentiment_analysis.py                          # built-in sample reviews
python sentiment_analysis.py reviews.csv review_text  # your own Amazon/Kaggle CSV
```
Outputs are saved in `outputs/`.

**Tools:** Python, Pandas, NLTK (VADER), Matplotlib, Seaborn
