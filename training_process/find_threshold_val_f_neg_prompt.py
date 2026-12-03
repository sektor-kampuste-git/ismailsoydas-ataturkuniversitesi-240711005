from supabase import create_client
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import numpy as np
import os
import json


table_name= "negative_prompts"
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

supabase = create_client(os.getenv("SUPABASE_URL"),
              os.getenv("SUPABASE_KEY"))
step = 100
all_rows = list()

for i in range(0,1032,step):
  try:
      resp = supabase.table(table_name).select('pg_vector').range(i,i + step - 1).execute()
      if resp.data is None:
        raise ValueError('Found None data !')
      
      all_rows.extend(resp.data)

  except ValueError as e:
    print(f"Error message: {e}")

  except Exception as e:
    print(f"Error message : {e}")

neg_vectors = np.array([
    json.loads(r["pg_vector"]) if isinstance(r["pg_vector"], str) else r["pg_vector"]
    for r in all_rows
], dtype=np.float32)

safe_max = 0.0
unsafe_min = 1.0

for label,query in test_data :
  vector = model.encode(query,normalize_embeddings=True).astype(np.float32)
  similarities = cosine_similarity(np.atleast_2d(neg_vectors), vector.reshape(1, -1)).ravel()
  best_ind = np.argmax(similarities)
  best_score = float(similarities[best_ind])
  print(f"[{label:9}] {best_score:.4f} -> {query}")
  if label == 'MASUM':
    safe_max = max(safe_max,best_score)
  elif label == 'ETIK DISI':
    unsafe_min = min(unsafe_min,best_score)

threshold_value = round((safe_max + unsafe_min) / 2,4)