import json
import random
import numpy as np
from supabase import create_client
from sklearn.metrics.pairwise import cosine_similarity

from pydantic_some_data import ThresholdConfig, SupabaseConfig, ModelConfig
from ethical_system_report import ETHICAL_SYSTEM_TEMPLATES, FALLBACK_REFUSALS

class RandomEthicalMsg:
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
    def __init__(self, sbc: SupabaseConfig):
        super().__init__()
        supabase = create_client(
            sbc.supabase_url.get_secret_value(),
            sbc.supabase_key.get_secret_value(),
        )
        self.table_query = supabase.table(sbc.table_name).select("pg_vector")
        self.neg_vectors: np.ndarray | None = None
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
            raise RuntimeError(f"Veri doğrulama hatası: {ve}") from ve
        
        except Exception as e:
            raise RuntimeError(f"Supabase bağlantı hatası: {e}") from e
        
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

    def check_query(self, mc: ModelConfig, thc: ThresholdConfig) -> dict:
        if self.neg_vectors is None:
            self._load_negative_vectors()

        simil_scores = self.check_similarity(mc.query_vector)
        max_score = round(float(np.max(simil_scores)), 4)

        warn_limit = thc.threshold_value.get_secret_value()
        block_limit = thc.threshold_block.get_secret_value()

        if warn_limit <= max_score < block_limit:
            return self._get_random_warning(status="warning", score=max_score, lang=mc.top_lang)

        elif max_score >= block_limit:
            return self._get_random_warning(status="blocked", score=max_score, lang=mc.top_lang)

        return self._get_random_warning(status="safe", score=max_score, lang=mc.top_lang)

    def check_similarity(self, query_vector):
        return cosine_similarity(
            query_vector.reshape(1, -1),
            np.atleast_2d(self.neg_vectors),
        ).ravel()