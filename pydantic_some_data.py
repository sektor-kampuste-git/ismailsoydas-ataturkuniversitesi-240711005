from pydantic import BaseModel,SecretStr,Field,ConfigDict #ConfigDict yapısı sınıfı bir sema olarak dondurebilmemizi saglar
from typing import Optional #-> Optional varsayılan değeri ister ama harici değeri de onaylayabilir
import numpy as np

class SupabaseConfig(BaseModel):
    supabase_url : SecretStr = Field(..., min_length=1)
    supabase_key : SecretStr = Field(..., min_length=1)
    table_name : str = Field(...,min_length=1)
    
class ModelConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True) #np.ndarray gibi dışarıdan gelebilecek veri tiplerini okumasına izin veririz

    query : str = Field(..., min_length=2,max_length=500)
    search_size : str = Field(..., min_length=1)
    query_vector : Optional[np.ndarray] = None
    top_lang : str = Field(...,min_length=1)

class ThresholdConfig(BaseModel):
    threshold_value : SecretStr = Field(..., min_length=1)
    threshold_block : SecretStr = Field(..., min_length=1)
    sliding_window : int = Field(...,ge=1) # -> 1 den daha büyük olmalı
    chunk_size : int = Field(...,ge=1)
    

