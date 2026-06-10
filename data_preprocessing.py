import os
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer


def load_and_preprocess_data(data_path, sbert_path, max_length, encoding_ori_data_path, encoding_aug_data_path):
    df = pd.read_csv(data_path) 

    def select_augmented(row):
        candidates = row[['text_1', 'text_2', 'text_3', 'text_4', 'text_5']].dropna().values
        return np.random.choice(candidates) if len(candidates) > 0 else row['text']

    original_texts = df['text'].tolist()
    augmented_texts = df.apply(select_augmented, axis=1).tolist()
    labels = df['label'].values.astype(np.float32)

    if os.path.exists(encoding_ori_data_path) and os.path.exists(encoding_aug_data_path):
        print("Loading pre-encoded vectors...")
        original_vecs = np.load(encoding_ori_data_path)
        augmented_vecs = np.load(encoding_aug_data_path)
    else:
        MAX_SEQ_LENGTH = max_length
        print(f"Using max_seq_length: {MAX_SEQ_LENGTH}")
        sbert = SentenceTransformer(sbert_path)
        print("Encoding original texts...")
        original_vecs = sbert.encode(
            original_texts, 
            show_progress_bar=True,
            max_seq_length=MAX_SEQ_LENGTH
        )
        print("Encoding augmented texts...")
        augmented_vecs = sbert.encode(
            augmented_texts, 
            show_progress_bar=True,
            max_seq_length=MAX_SEQ_LENGTH
        )
        
        np.save(encoding_ori_data_path, original_vecs)
        np.save(encoding_aug_data_path, augmented_vecs)

    return original_vecs, augmented_vecs, labels