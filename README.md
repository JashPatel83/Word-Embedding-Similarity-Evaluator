Word Embedding Similarity Evaluator

Evaluate and compare Word2Vec, GloVe, and FastText word embeddings on word 
similarity tasks using cosine similarity and Spearman correlation.

What it does
 Loads pretrained Word2Vec, GloVe, and FastText embeddings
 Computes cosine similarity between word pairs
 Evaluates model performance against human judgments using Spearman correlation
 Supports custom datasets (WordSim-353 format) or built-in sample word pairs

Requirements
 Python 3.7+

Install dependencies:
pip install -r requirements.txt

Usage
Run with all embeddings (default):
python main.py --embeddings all

Run with a specific embedding:
python main.py --embeddings glove
python main.py --embeddings word2vec
python main.py --embeddings fasttext

Run with a custom dataset:
python main.py --embeddings all --dataset path/to/dataset.csv

Dataset Format
CSV or TSV file with 3 columns:
word1, word2, human_score

Models Used
 Word2Vec (Google News 300d)
 GloVe (Wiki Gigaword 100d)
 FastText (Wiki News 300d)

Output
 Cosine similarity scores for each word pair
 Spearman correlation with human judgments (if dataset provided)
 OOV (out-of-vocabulary) word report