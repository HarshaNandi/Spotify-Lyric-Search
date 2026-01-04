# 🎵 Lyrics-Based Song Identification System

A text-identification model that predicts the **Song Title and Artist** from a **small snippet of song lyrics**, built using **Python and NLP similarity modeling**.

---

## 📌 Project Overview

Music identification based on partial lyrics is a challenging NLP problem due to overlapping vocabulary and ambiguous phrases.  
This project implements a **similarity-based text retrieval system** that efficiently identifies the most relevant song from a large Spotify lyrics dataset.

---

## 🎯 Objective

To create a model that:
- Accepts a **short lyrics snippet**
- Identifies the **correct song title and artist**
- Works efficiently on **50k+ songs**

---

## 🛠 Tech Stack

- **Language:** Python  
- **Libraries:**  
  - pandas, numpy  
  - nltk (text preprocessing)  
  - scikit-learn (TF-IDF & cosine similarity)  
- **Model Type:** Similarity-based NLP model  
- **Framework:** Classical NLP (extendable to TensorFlow / PyTorch)

---

## 📂 Dataset

- **Source:** Spotify Million Song Dataset (Lyrics Version)
- **Size:** ~57,000 songs
- **Used Columns:**
  - `song_name` – Song title  
  - `artist_name` – Artist name  
  - `lyrics` – Full song lyrics  

---

## 🔍 Data Preprocessing

The following preprocessing steps were applied:
1. Lowercasing text  
2. Removing punctuation and numbers  
3. Tokenization  
4. Stop-word removal  

```python
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in stop_words]
    return " ".join(tokens)
