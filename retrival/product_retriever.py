from supabase import create_client
from pydantic_some_data import SupabaseConfig, ModelConfig, ThresholdConfig, GeminiConfig, GeminiPayload
import math

class ProductRetriever(object):
    def __init__(self, sc: SupabaseConfig, mc: ModelConfig, tc: ThresholdConfig, search_size: str = "orta"):
        self.supabase = create_client(
            sc.supabase_url.get_secret_value(),
            sc.supabase_key.get_secret_value()
        )
        self.user_query = mc.query
        self.query_vector = mc.query_vector
        self.threshold = tc.main_threshold_value
        self.search_size = search_size
        self.match_count = self.search_size_as_int(self.search_size)

    def search_size_as_int(self, search_size: str) -> int:
        sizes = {"kucuk": 3, "orta": 5, "buyuk": 8}
        if search_size not in sizes:
            raise ValueError(f"Geçersiz search_size değeri: {search_size}")
        return sizes[search_size]
    
    def compare_the_vectors(self, gc: GeminiConfig):
        threshold_val = float(self.threshold.get_secret_value())
        query_list = self.query_vector.tolist()

        try:
            resp = self.supabase.rpc(
                "match_products",
                {
                    "query_embedding": query_list,
                    "match_threshold": threshold_val,
                    "match_count": self.match_count
                }
            ).execute()
        except Exception as err:
            raise RuntimeError(f"Supabase vektör arama hatası: {err}")

        valid_rows = [
            row for row in (resp.data or [])
            if row.get("similarity") is not None and math.isfinite(float(row["similarity"])) #sonsuz eleman veya nan değer varsa False dönderir
        ]
        
        if valid_rows:
            best_row = valid_rows[0]
            top_scores = round(float(best_row["similarity"]), 4)
            query_inf = best_row["query"] if top_scores >= threshold_val else None
        else:
            query_inf = None
            top_scores = 0.0

        return GeminiPayload(
            user_query=self.user_query,
            best_prompt=query_inf,
            similarity_score=top_scores,
            gemini_config=gc
        )