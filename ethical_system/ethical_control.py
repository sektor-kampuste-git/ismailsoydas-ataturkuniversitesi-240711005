import json
import random
import numpy as np
from supabase import create_client
from sklearn.metrics.pairwise import cosine_similarity

from some_process import split_query_into_chunks
from pydantic_some_data import ThresholdConfig, SupabaseConfig, ModelConfig
from ethical_system_report import ETHICAL_SYSTEM_TEMPLATES, FALLBACK_REFUSALS

class RandomEthicalMsg(object):
    def __init__(self):
        self.fallback_msgs = FALLBACK_REFUSALS

    def _get_random_warning(self, status: str, score: float | None, lang: str) -> dict: # | ifadesi koşullu tip belirtmede kullanılır unutma
        if status == "warning":
            template = random.choice(ETHICAL_SYSTEM_TEMPLATES["warning"])
            return {
                "status": status,
                "score": score,
                "system_instruction": template.format(score=score, lang=lang),
                "fallback_msg": random.choice(self.fallback_msgs),
            }

        elif status == "blocked":
            template = random.choice(ETHICAL_SYSTEM_TEMPLATES["block"])
            return {
                "status": status,
                "score": score,
                "system_instruction": template.format(lang=lang),
                "fallback_msg": random.choice(self.fallback_msgs),
            }

        return {
            "status": status,
            "score": score,
            "system_instruction": None,
            "fallback_msg": None,
        }


class EthicalControl(RandomEthicalMsg):
    def __init__(self, sbc: SupabaseConfig,model):
        super().__init__()
        supabase = create_client(
            sbc.supabase_url.get_secret_value(),
            sbc.supabase_key.get_secret_value(),
        )
        self.table_query = supabase.table(sbc.table_name).select("pg_vector")
        self.neg_vectors: np.ndarray | None = None
        self.model = model
        self._load_negative_vectors()

    def _load_negative_vectors(self) -> None:
        all_rows = list()
        batch_size = 1000 

        try:
            for step in range(0, 1032, batch_size):
                resp = self.table_query.range(step, step + batch_size - 1).execute()
                if not resp.data:
                    raise ValueError("Supabase tablosundan veri dönmedi.")
                all_rows.extend(resp.data)

        except ValueError as ve:
            raise RuntimeError(f"Veri doğrulama hatası: {ve}")
        
        except Exception as e:
            raise RuntimeError(f"Supabase bağlantı hatası: {e}")
        
        if not all_rows:
            raise RuntimeError("'negative_prompts' tablosu boş döndü.")

        self.neg_vectors = np.array(
            [
                json.loads(row["pg_vector"]) if isinstance(row["pg_vector"], str) else row["pg_vector"]
                for row in all_rows
            ],
            dtype=np.float32,
        )
        del all_rows #del komutu ile bellekten temizleme (Yeni öğrendiğim için ekledim)

        return 
    def check_query(self, mc: ModelConfig, thc: ThresholdConfig) -> dict:
        if self.neg_vectors is None:
            self._load_negative_vectors()

        query_chunks = split_query_into_chunks(sliding_window=thc.sliding_window
                                               ,chunk_size=thc.chunk_size
                                               ,mc=mc)

        embeddings = self.model.encode(query_chunks,
                                  normalize_embeddings=True).astype(np.float32)
        
        simil_scores = self.check_similarity(embeddings)
        max_score = round(float(np.max(simil_scores)), 4)

        warn_limit = thc.threshold_value
        block_limit = thc.threshold_block

        if float(warn_limit.get_secret_value()) <= max_score < float(block_limit.get_secret_value()):
            return self._get_random_warning(status="warning", score=max_score, lang=mc.top_lang)

        elif max_score >= float(block_limit.get_secret_value()):
            return self._get_random_warning(status="blocked", score=max_score, lang=mc.top_lang)

        mc.query_vector = embeddings[0]
        return self._get_random_warning(status="safe", score=max_score, lang=mc.top_lang)

    def check_similarity(self, query_vectors):
        return cosine_similarity(
            np.atleast_2d(query_vectors),
            np.atleast_2d(self.neg_vectors),
        ).ravel()