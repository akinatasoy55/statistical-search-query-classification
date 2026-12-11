# statistical-search-query-classification
Machine learning NLP pipeline (TF-IDF &amp; Logistic Regression) for classifying official statistical portal search queries into thematic domains.
# Statistical Search Query Classification with Machine Learning

This repository contains a Natural Language Processing (NLP) and Machine Learning pipeline designed to classify user search queries on official statistical portals into 100 distinct statistical domains (e.g., Population, Inflation, Foreign Trade, Labor Force).

## Methodology
1. **Text Preprocessing:** Custom Turkish character normalization, lowercasing, punctuation removal, and filtering out purely numeric or short (<3 chars) queries.
2. **Feature Extraction:** TF-IDF Vectorization (`ngram_range=(1,2)`, `max_features=5000`, `sublinear_tf=True`).
3. **Classification Model:** Multi-class Logistic Regression (`max_iter=1000`) trained on ~560,000 labeled search queries.
4. **Batch Inference:** Automated pipeline processing ~3 million raw web search logs.

## Performance Metrics
* **Accuracy:** 89.41%
* **Weighted F1-Score:** 0.8922
