from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from supabase import create_client
import numpy as np
from datasets import load_dataset
from tqdm import tqdm
import torch
import os
import traceback
from custom_elect_neg_prompts import CUSTOM_ELECTRONICS_NEGATIVE_PROMPTS

dataset = load_dataset("LLM-LAT/harmful-dataset", split="train[:1000]")
Adv_data = {row['prompt'].strip() for row in dataset if row.get('prompt')}

uning_new_data = Adv_data.union(CUSTOM_ELECTRONICS_NEGATIVE_PROMPTS)
all_negative_prompts = list(uning_new_data)

table_name = "negative_prompts"

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2", device=device)

embeddings = model.encode(
    all_negative_prompts,
    batch_size=48,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True
).astype(np.float32)

supabase=create_client(os.getenv('SUPABASE_URL'),
                       os.getenv('SUPABASE_KEY'))

funct = (lambda data,table_name: supabase.table(table_name)
                                         .insert(data) )

records = [
    {'pg_vector':emb.tolist(),'query':q}
    for q, emb in zip(all_negative_prompts, embeddings)
]

batch_size = 200
try:
    for i in tqdm(range(0, len(records), batch_size), desc="Supabase'e yükleniyor"):
        batch = records[i : i + batch_size]
        funct(batch,table_name).execute()

except Exception as e:
    print(f"Hata detayı: {e}")
    traceback.print_exc()
