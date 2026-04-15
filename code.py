import os
import sys
import argparse
import logging
from typing import Tuple, List, Dict

import numpy as np
import pandas as pd
from scipy.spatial.distance import cosine
from scipy.stats import spearmanr

import gensim
import gensim.downloader as api
from gensim.models import KeyedVectors
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

LOCAL_PATHS = {
    'word2vec_google_news': None,
    'glove_6b_300d': None,
    'fasttext_wiki': None,
}

GENSIM_MODELS = {
    'glove': 'glove-wiki-gigaword-100',
    'word2vec': 'word2vec-google-news-300',
    'fasttext': 'fasttext-wiki-news-subwords-300'
}

SAMPLE_PAIRS = [
    ("king", "queen"),
    ("man", "woman"),
    ("apple", "orange"),
    ("car", "automobile"),
    ("cat", "dog"),
    ("tree", "forest"),
    ("king", "apple"),
    ("table", "chair"),
    ("good", "bad"),
    ("student", "teacher"),
]

def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    if vec1 is None or vec2 is None:
        return float('nan')
    try:
        sim = 1 - cosine(vec1, vec2)
    except Exception:
        sim = float('nan')
    return sim

def safe_get_vector(kv: KeyedVectors, word: str) -> np.ndarray:
    if word in kv:
        return kv[word]
    for w in (word.lower(), word.capitalize(), word.upper()):
        if w in kv:
            return kv[w]
    return None

def load_gensim_model(name: str) -> KeyedVectors:
    logging.info(f"Attempting to load model via gensim: {name}")
    model = api.load(name)
    logging.info("Model loaded via gensim.downloader")
    return model

def load_word2vec_local(path: str) -> KeyedVectors:
    logging.info(f"Loading Word2Vec binary from {path}")
    kv = KeyedVectors.load_word2vec_format(path, binary=True)
    logging.info("Loaded Word2Vec (binary) successfully")
    return kv

def load_fasttext_local(path: str) -> KeyedVectors:
    logging.info(f"Loading FastText vectors from {path}")
    if path.endswith('.bin'):
        ft = gensim.models.FastText.load_fasttext_format(path)
        return ft.wv
    else:
        kv = KeyedVectors.load_word2vec_format(path, binary=False)
        return kv

def glove_to_word2vec(glove_input_file: str, word2vec_output_file: str):
    logging.info("Converting GloVe -> word2vec format (this may take time)")
    from gensim.scripts.glove2word2vec import glove2word2vec
    glove2word2vec(glove_input_file, word2vec_output_file)
    logging.info("Conversion complete")

def try_load_embeddings(which: str) -> KeyedVectors:
    if which == 'word2vec':
        local = LOCAL_PATHS.get('word2vec_google_news')
        if local and os.path.exists(local):
            return load_word2vec_local(local)
        else:
            return load_gensim_model(GENSIM_MODELS['word2vec'])

    if which == 'glove':
        local = LOCAL_PATHS.get('glove_6b_300d')
        if local and os.path.exists(local):
            tmp_out = local + '.word2vec'
            if not os.path.exists(tmp_out):
                glove_to_word2vec(local, tmp_out)
            return KeyedVectors.load_word2vec_format(tmp_out, binary=False)
        else:
            return load_gensim_model(GENSIM_MODELS['glove'])

    if which == 'fasttext':
        local = LOCAL_PATHS.get('fasttext_wiki')
        if local and os.path.exists(local):
            return load_fasttext_local(local)
        else:
            return load_gensim_model(GENSIM_MODELS['fasttext'])

    raise ValueError('Unknown embedding type')

def load_wordsim353(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=None, engine='python')
    df = df.iloc[:, :3]
    df.columns = ['word1', 'word2', 'human_score']
    return df

def evaluate_model_on_pairs(kv: KeyedVectors, pairs: List[Tuple[str, str]], human_scores: List[float] = None) -> Dict:
    model_sims = []
    available = []

    for (w1, w2) in pairs:
        v1 = safe_get_vector(kv, w1)
        v2 = safe_get_vector(kv, w2)
        sim = cosine_similarity(v1, v2)
        model_sims.append(sim)
        available.append((w1, w2, v1 is not None and v2 is not None))

    result = {
        'pairs': pairs,
        'model_sim': model_sims,
        'available': available,
    }

    if human_scores is not None:
        if len(human_scores) != len(model_sims):
            raise ValueError('Length mismatch between human_scores and model results')
        paired = [(h, m) for h, m in zip(human_scores, model_sims) if not (np.isnan(m) or np.isnan(h))]
        if len(paired) == 0:
            corr = float('nan')
            pval = float('nan')
        else:
            human_arr, model_arr = zip(*paired)
            corr, pval = spearmanr(human_arr, model_arr)
        result['spearman_r'] = corr
        result['p_value'] = pval

    return result

def main(args):
    parser = argparse.ArgumentParser(description='Evaluate embeddings on word similarity')
    parser.add_argument('--embeddings', choices=['glove', 'word2vec', 'fasttext', 'all'], default='all')
    parser.add_argument('--dataset', type=str, default=None)
    parser.add_argument('--top-n', type=int, default=20)

    ns = parser.parse_args(args)
    to_run = ['glove', 'word2vec', 'fasttext'] if ns.embeddings == 'all' else [ns.embeddings]

    if ns.dataset and os.path.exists(ns.dataset):
        logging.info(f"Loading dataset from {ns.dataset}")
        df = load_wordsim353(ns.dataset)
        pairs = list(zip(df['word1'].astype(str), df['word2'].astype(str)))
        human_scores = df['human_score'].astype(float).tolist()
        use_human = True
    else:
        logging.info("No dataset provided or file not found; using SAMPLE_PAIRS")
        pairs = SAMPLE_PAIRS
        human_scores = None
        use_human = False

    summary_rows = []
    for emb in to_run:
        try:
            logging.info(f"Loading embeddings for: {emb}")
            kv = try_load_embeddings(emb)
        except Exception as e:
            logging.error(f"Failed to load {emb} embeddings: {e}")
            continue

        logging.info(f"Evaluating {emb} on {len(pairs)} word pairs")
        res = evaluate_model_on_pairs(kv, pairs, human_scores)

        print('\n' + '=' * 60)
        print(f"Embedding: {emb}")
        if use_human:
            print(f"Spearman correlation (model vs human): {res.get('spearman_r'):.4f} (p={res.get('p_value')})")
        else:
            sims = list(zip(pairs, res['model_sim']))
            sims_sorted = sorted(sims, key=lambda x: (np.nan if np.isnan(x[1]) else -x[1]))
            print(f"Top {min(5, len(sims_sorted))} most similar pairs according to {emb}:")
            for (w1, w2), s in sims_sorted[:5]:
                print(f"  {w1} - {w2}: {s:.4f}")

        missing = [p for p, a in zip(pairs, res['available']) if not a[2]]
        if missing:
            print(f"Warning: {sum(1 for x in res['available'] if not x[2])} pairs had missing vectors (OOV) for {emb}")

        summary_rows.append({
            'embedding': emb,
            'spearman': res.get('spearman_r', float('nan')),
            'p_value': res.get('p_value', float('nan')),
            'pairs_total': len(pairs),
            'pairs_oov': sum(1 for x in res['available'] if not x[2])
        })

    print('\n' + '=' * 60)
    if summary_rows:
        df_sum = pd.DataFrame(summary_rows)
        print(df_sum.to_string(index=False))
    else:
        print('No embeddings were successfully loaded.')

if __name__ == '__main__':
    main(['--embeddings', 'all'])