<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0D1117,50:0369A1,100:38BDF8&height=170&section=header&text=Airline%20Sentiment%20NLP&fontSize=38&fontColor=FFFFFF&animation=fadeIn&fontAlignY=38&desc=U.S.%20Airline%20Tweet%20Classification%20with%20TF-IDF%20and%20Tree%20Models&descAlignY=62&descSize=16" width="100%" alt="Airline Sentiment NLP Banner" />

<a href="https://github.com/Ayushkumr1/Twitter-US-Airline-Sentiment">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&size=20&duration=3000&pause=1000&color=38BDF8&center=true&vCenter=true&width=640&lines=88.15%25+Accuracy+with+Random+Forest+%2B+TF-IDF;80.47%25+Precision+with+XGBoost+Classifier;End-to-End+NLTK+Preprocessing+%26+PR-Curve+Analysis" alt="Typing SVG" />
</a>

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Best%20Accuracy-88.15%25-238636?style=flat-square" alt="88.15% Accuracy" />
  <img src="https://img.shields.io/badge/Best%20Precision-80.47%25-0284C7?style=flat-square" alt="80.47% Precision" />
  <img src="https://img.shields.io/badge/Domain-NLP%20%2F%20Sentiment-0369A1?style=flat-square" alt="NLP" />
  <a href="https://ayushkumr1.github.io/Twitter-US-Airline-Sentiment/"><img src="https://img.shields.io/badge/Live%20Interactive%20Demo-GitHub%20Pages-238636?style=flat-square&logo=githubpages&logoColor=white" alt="Live Interactive Demo" /></a>
</p>

</div>

---

## Project Overview

A reproducible **Natural Language Processing (NLP)** pipeline classifying U.S. airline tweets into **positive** vs. **negative** sentiment. Raw text is cleaned, tokenized, stopword-filtered with **NLTK**, vectorized via **TF-IDF**, and benchmarked across **Decision Tree**, **Random Forest**, and **XGBoost** classifiers.

---

## Model Benchmark Results

| Model | Accuracy | F1-Score | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest (`sklearn`)** 🏆 | **`88.15%`** | **`64.89%`** | `76.89%` | `56.13%` |
| **XGBoost (DT-style params)** | `86.76%` | `55.58%` | **`80.47%`** | `42.45%` |
| **XGBoost (`gpu_hist` params)** | `84.86%` | `45.98%` | `75.61%` | `33.04%` |
| **Decision Tree (`sklearn`)** | `83.19%` | `58.79%` | `56.35%` | **`61.46%`** |

*Metrics may vary with seeds/splits; class imbalance affects F1 and recall.*

---

## Dataset & Pipeline

- **Input:** `Tweets.csv` (`text` feature; `airline_sentiment` mapped to `1` = positive, `0` = negative; neutral excluded)
- **Dropped columns:** `airline_sentiment_gold`, `negativereason_gold`, `tweet_coord`
- **Pipeline:**
  1. Clean tweets (keep letters, lowercase, tokenize)
  2. Remove punctuation and English stopwords (`NLTK`)
  3. Vectorize via `TfidfVectorizer`
  4. Train & compare `DecisionTree`, `RandomForest`, and `XGBoost`
  5. Evaluate with accuracy, F1, precision, recall, confusion matrices & precision–recall curves

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-154360?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189AB4?style=flat-square)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square)
![Seaborn](https://img.shields.io/badge/Seaborn-4C72B0?style=flat-square)
![missingno](https://img.shields.io/badge/missingno-475569?style=flat-square)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)

---

## Quick Start

```bash
git clone https://github.com/Ayushkumr1/Twitter-US-Airline-Sentiment.git
cd Twitter-US-Airline-Sentiment
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
jupyter notebook
```

Open `Twitter (RF,DT).ipynb` and run all cells *(if running without an NVIDIA GPU, remove or change `tree_method='gpu_hist'` in XGBoost params)*.

### Inference Example

```python
sample = "I loved the service and the flight was on time!"
cleaned = text_process(clean_the_tweet(sample))
X_sample = vectorizer.transform([cleaned])
label = "positive" if model.predict(X_sample)[0] == 1 else "negative"
print(label)
```

---

## Future Ideas & Contributing

- Compare `CountVectorizer` or character n-grams; tune with `GridSearchCV` / `RandomizedSearchCV`
- Serve predictions via a lightweight FastAPI or Flask API using `joblib`
- PRs welcome — fork, create a feature branch, and document seeds/metrics.

Built by **[Ayush Kumar](https://github.com/Ayushkumr1)**.

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:38BDF8,100:0D1117&height=100&section=footer" width="100%" alt="Footer Wave" />
