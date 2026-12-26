import json
import numpy as np

class LocalProductRetriever:
    def __init__(self, model, json_path: str = "products.json"):
        self.model = model
        with open(json_path, "r", encoding="utf-8") as f:
            self.products = json.load(f)

        genel_texts = [
            f"{p['ad']} | {p['kategori']} | {p['fiyat']} TL | {p['ozellikler']}"
            for p in self.products
        ]
        ozellik_texts = [str(p["ozellikler"]) for p in self.products]

        self.emb_genel = self.model.encode(genel_texts, normalize_embeddings=True)
        self.emb_ozellik = self.model.encode(ozellik_texts, normalize_embeddings=True)

    def search(self, query: str, top_k: int = 3):
        q_vec = self.model.encode([query], normalize_embeddings=True)

        sim_genel = (self.emb_genel @ q_vec.T).flatten()      
        sim_ozellik = (self.emb_ozellik @ q_vec.T).flatten() 

        score_matrix = np.column_stack([sim_genel, sim_ozellik])

        # Final skor (0.55 genel + 0.45 özellik)
        final_scores = score_matrix @ np.array([0.55, 0.45])

        top_idx = np.argsort(final_scores)[::-1][:top_k]
        return [self.products[i] for i in top_idx], q_vec