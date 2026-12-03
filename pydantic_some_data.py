from pydantic import BaseModel,SecretStr,Field

class SupabaseConfig(BaseModel):
    supabase_url : SecretStr
    supabase_key : SecretStr

class ModelConfig(BaseModel):
    query : str
    search_size : str

class ThresholdConfig(BaseModel):
    threshold_value : SecretStr
    threshold_block : SecretStr
