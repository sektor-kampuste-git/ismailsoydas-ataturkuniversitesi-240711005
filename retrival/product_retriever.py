import json
import numpy as np
from supabase import create_client

from ethical_system.some_process import check_similarity
from pydantic_some_data import SupabaseConfig,ModelConfig,ThresholdConfig

class ProductRetriever(object):
    def __init__(self, sc:SupabaseConfig, mc:ModelConfig, search_size: str):
        self.supabase = create_client(sc.supabase_url,sc.supabase_key)

        self.search_size = self.search_size_as_int(search_size=search_size)

        self.funct = (
            lambda table_name: self.supabase.rpc(
                "get_random_records",
                {"target_table": table_name, "sample_limit": self.search_size}
            ).range(0, self.search_size - 1)
        )
 
        self.query_vector = mc.query_vector
        self.table_name = sc.table_name
        self.records = list()

    def search_size_as_int(self,search_size):

        pass

    def compare_the_vectors(self):
        fetching_queries= self.fetch_records()
        similarity_scores = check_similarity(self.query_vector,self.records)
        indices = np.argmax(similarity_scores) 
        top_scores = similarity_scores[indices]
        if top_scores[0] < 

        pass

    def fetch_records(self):

        try:
            queries = self.funct(table_name=self.table_name).execute()
            if not queries.data:
                raise ValueError("Supabase tablosundan veri dönmedi.")
            
        except ValueError as err:
            raise RuntimeError(f"Veri doğrulama hatası: {err}")
        
        except Exception as err:
            raise RuntimeError(f"Supabase bağlantı hatası: {err}")

        self.records = [row for row in queries.data if row.get("pg_vector") is not None]

        if self.records:
            self.vectors = np.array(
                [
                    json.loads(row["pg_vector"]) if isinstance(row["pg_vector"], str) else row["pg_vector"]
                    for row in self.records
                ],
                dtype=np.float32
            )

        return queries
