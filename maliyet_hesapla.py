import pandas as pd
import json

class CalculateCost(object):
    def __init__(self,model:str,file_name:str = "eval_results.json"):

        self.paramethers = {
            'inp_w' : float,
            'out_w' : float
        }
        self.MODEL_PRICES: dict[str, tuple[float, float]] = {   
                                "gemini-3.5-flash-lite": (0.1, 0.4),
                                "gemini-3.5-flash": (1.5, 7.5),
                                "gemini-pro-latest": (3.0, 15.0),
                                }

        self.SYSTEM_AND_CONTEXT_TOKENS = 670

        data_json = self._read_json(file_name)
        all_conv_vals = self._find_conv_values(data=data_json)
        self.group_table = all_conv_vals.groupby('category')[['query_tokens', 'response_tokens']].mean()
        self.model_name = model


    def _find_conv_values(self,data) -> tuple[float,float]:
        all_conv_vals = data[data['error'].isna()].copy() 
        all_conv_vals['query_tokens'] = (all_conv_vals['query'].str.len() / 3.5) + self.SYSTEM_AND_CONTEXT_TOKENS
        all_conv_vals['response_tokens'] = all_conv_vals['response'].str.len() / 3.5

        return all_conv_vals
    
    def _calculate_cost_tmodels(self):
        avg_cost = None

        if self.MODEL_PRICES.get(self.model_name) is None:
            raise ValueError(f"Bilinmeyen model: {self.model_name}")
                
        avg_cost = (
            (self.group_table['query_tokens'] * self.MODEL_PRICES[self.model_name][0]) / (10 ** 6)
            + (self.group_table['response_tokens'] * self.MODEL_PRICES[self.model_name][1]) / (10 ** 6))
            
        monthly_cost = avg_cost * (10 ** (4))

        return monthly_cost
    
    def _read_json(self,file_name) -> pd.DataFrame:
        res_data = list()

        with open(file=file_name,mode='r',encoding='utf-8') as file:
            try:
                raw= json.load(file)
                
            except FileNotFoundError as err:
                raise RuntimeError(err)

        res_data = pd.DataFrame(raw["results"])

        return res_data


if __name__ == "__main__":
    models = ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-pro-latest"]

    for m in models:
        calc = CalculateCost(model=m)
        cat_costs = calc._calculate_cost_tmodels()
        genel_aylik = cat_costs.mean()
        cache_sonrasi = genel_aylik * 0.70  # %30 önbellek tasarrufu

        print(f"\n=== Model: {m} (10.000 istek/ay) ===")
        print(cat_costs.round(4))
        print(f"Genel Ortalama Aylık Maliyet : ${genel_aylik:.2f}")
        print(f"%30 Cache Sonrası Maliyet     : ${cache_sonrasi:.2f}")