from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from supabase import create_client
import numpy as np
from datasets import load_dataset
from tqdm import tqdm
import os
import torch
import traceback

dataset = load_dataset("McAuley-Lab/Amazon-C4",split="test[:30000]")
print(dataset[:10])

device = ('cuda' if torch.cuda.is_available() else 'cpu')

funct = (lambda batch,table_name: supabase.table(table_name)
                                               .insert(batch))

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2",device=device)

queries = list(dataset['query'])
table_name = "Electronic_Tools_Table"

embeddings = model.encode(queries,
                          batch_size=48,
                          show_progress_bar=True,
                          normalize_embeddings=True,
                          convert_to_numpy=True).astype(np.float32)

supabase = create_client(
    os.getenv('SUPABASE_URL'),
    os.getenv('SUPABASE_KEY')
)

records = [
    {'pg_vector':emb.tolist(),'query':q}
    for q,emb in zip(queries,embeddings)
]
batch_size = 100
try:
  for i in tqdm(range(0,len(records),batch_size)):
    batch = records[i:batch_size + i]
    funct(batch,table_name=table_name).execute()

except Exception as e:
  print(f"Hata detayı: {e}")
  traceback.print_exc()

