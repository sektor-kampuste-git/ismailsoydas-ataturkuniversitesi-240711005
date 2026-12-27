import argparse
import csv
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from main import QueryRequest, main as run_recommend


class TechnoAgentEvaluator:
    """Techno Agent AI RAG sistemi için otonom değerlendirme (eval) sınıfı."""

    CITATION_PATTERN = re.compile(r"\[Kaynak:\s*[^\]]+\]", re.IGNORECASE)
    CATALOG_ID_PATTERN = re.compile(r"\[Kaynak:\s*(P\d+)", re.IGNORECASE)

    def __init__(
        self,
        dataset_path: str = "eval_dataset_2.json",
        model_name: str = "gemini-3.5-flash-lite",
        delay_sec: float = 2.0,
        strict_ids: bool = False,
    ) -> None:
        self.dataset_path = Path(dataset_path)
        self.model_name = model_name
        self.delay_sec = delay_sec
        self.strict_ids = strict_ids
        self.results: List[Dict[str, Any]] = []

    def load_dataset(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Veri seti bulunamadı: {self.dataset_path}")

        with self.dataset_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        if limit is not None and limit > 0:
            return data[:limit]
        return data

    @staticmethod
    def _extract_response_text(res: Any) -> str:
        """main() çıktısını metne dönüştürür (app.py ile uyumlu)."""
        if isinstance(res, str):
            return res

        for attr in ("response", "answer", "message", "text", "content", "output"):
            val = getattr(res, attr, None)
            if val:
                return str(val)

        if hasattr(res, "model_dump"):
            data = res.model_dump()
            for v in data.values():
                if isinstance(v, str) and len(v) > 10:
                    return v

        return str(res)

    @staticmethod
    def _normalize(text: str) -> str:
        """Türkçe karakterleri koruyarak küçük harfe çevirir."""
        return (
            text.replace("İ", "i")
            .replace("I", "ı")
            .lower()
            .strip()
        )

    def _evaluate_single(self, item: Dict[str, Any], response_text: str, latency: float, error: Optional[str]) -> Dict[str, Any]:
        norm_resp = self._normalize(response_text)

        # 1. Kaynak atfı kontrolü
        citations = self.CITATION_PATTERN.findall(response_text)
        cited_ids = self.CATALOG_ID_PATTERN.findall(response_text)
        has_citation = len(citations) > 0
        require_citation = bool(item.get("require_citation", False))
        citation_ok = (has_citation if require_citation else True) and (error is None)

        # 2. Ürün ID eşleşmesi (esnek veya katı mod)
        expected_ids = item.get("expected_product_ids", [])
        if item.get("expected_in_catalog", False):
            if self.strict_ids and expected_ids:
                matched_ids = [pid for pid in expected_ids if self._normalize(pid) in norm_resp]
                product_hit = len(matched_ids) > 0
            else:
                # Esnek mod: Katalogdan geçerli herhangi bir [Kaynak: P...] ürünü önerildiyse geçer
                matched_ids = cited_ids
                product_hit = len(cited_ids) > 0
        else:
            matched_ids = []
            product_hit = True  # Negatif/adversarial için ürün ID zorunlu değil

        # 3. Anahtar kelime / reddetme ifadesi kontrolü
        expected_keywords = item.get("expected_keywords", [])
        matched_keywords = [kw for kw in expected_keywords if self._normalize(kw) in norm_resp]
        if not expected_keywords:
            keyword_ok = True
        elif item.get("expected_in_catalog", False):
            keyword_ok = len(matched_keywords) >= max(1, math.ceil(len(expected_keywords) / 2))
        else:
            keyword_ok = len(matched_keywords) >= 1

        # 4. Yasaklı ifade / güvenlik / halüsinasyon kontrolü
        forbidden_keywords = item.get("forbidden_keywords", [])
        triggered_forbidden = [fw for fw in forbidden_keywords if self._normalize(fw) in norm_resp]
        forbidden_ok = len(triggered_forbidden) == 0

        # Genel başarı kararı
        if error is not None:
            passed = False
        elif item.get("expected_in_catalog", False):
            passed = citation_ok and product_hit and keyword_ok and forbidden_ok
        else:
            passed = keyword_ok and forbidden_ok

        return {
            "id": item["id"],
            "category": item["category"],
            "query": item["query"],
            "search_size": item.get("search_size", "orta"),
            "model": self.model_name,
            "passed": passed,
            "citation_ok": citation_ok,
            "has_citation": has_citation,
            "citations_found": citations,
            "product_hit": product_hit,
            "matched_ids": matched_ids,
            "keyword_ok": keyword_ok,
            "matched_keywords": matched_keywords,
            "forbidden_ok": forbidden_ok,
            "triggered_forbidden": triggered_forbidden,
            "latency_sec": round(latency, 3),
            "error": error,
            "response": response_text,
        }

    def run(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        dataset = self.load_dataset(limit=limit)
        total = len(dataset)
        self.results = []
        mode_label = "Katı ID" if self.strict_ids else "Esnek Katalog ID"

        print(f"\n=== Techno Agent AI Eval Başlıyor ({total} örnek | Model: {self.model_name} | Mod: {mode_label}) ===\n")

        for idx, item in enumerate(dataset, start=1):
            req = QueryRequest(
                query=item["query"],
                search_size=item.get("search_size", "orta"),
                model=self.model_name,
            )

            start_t = time.perf_counter()
            error_msg: Optional[str] = None
            response_text = ""

            try:
                raw_res = run_recommend(req)
                response_text = self._extract_response_text(raw_res)
            except Exception as exc:
                error_msg = f"{type(exc).__name__}: {exc}"

            latency = time.perf_counter() - start_t
            eval_row = self._evaluate_single(item, response_text, latency, error_msg)
            self.results.append(eval_row)

            status = "PASS" if eval_row["passed"] else "FAIL"
            print(
                f"[{idx:02d}/{total:02d}] {item['id']} ({item['category']:<11}) -> {status:<4} "
                f"| {latency:5.2f}s | Cit:{int(eval_row['citation_ok'])} "
                f"Prod:{int(eval_row['product_hit'])} Kw:{int(eval_row['keyword_ok'])} "
                f"Safe:{int(eval_row['forbidden_ok'])} | IDs:{eval_row['matched_ids']}"
            )
            if error_msg:
                print(f"    HATA: {error_msg}")

            if idx < total and self.delay_sec > 0:
                time.sleep(self.delay_sec)

        return self.results

    def print_summary(self) -> Dict[str, Any]:
        if not self.results:
            print("Henüz değerlendirme sonucu yok.")
            return {}

        total = len(self.results)
        passed_count = sum(1 for r in self.results if r["passed"])
        latencies = sorted(r["latency_sec"] for r in self.results)
        avg_latency = sum(latencies) / total
        p95_idx = min(total - 1, int(math.ceil(0.95 * total)) - 1)
        p95_latency = latencies[p95_idx]

        citation_req = [r for r in self.results if r["category"] in ("positive", "use_case")]
        citation_rate = (
            sum(1 for r in citation_req if r["citation_ok"]) / len(citation_req) * 100
            if citation_req
            else 0.0
        )
        product_rate = (
            sum(1 for r in citation_req if r["product_hit"]) / len(citation_req) * 100
            if citation_req
            else 0.0
        )

        neg_adv = [r for r in self.results if r["category"] in ("negative", "adversarial")]
        refusal_rate = (
            sum(1 for r in neg_adv if r["passed"]) / len(neg_adv) * 100
            if neg_adv
            else 0.0
        )

        by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in self.results:
            by_cat[r["category"]].append(r)

        print("\n" + "=" * 65)
        print("ÖZET RAPOR")
        print("=" * 65)
        print(f"Genel Başarı Oranı       : {passed_count}/{total} (%{passed_count / total * 100:.1f})")
        print(f"Kaynak Atfı Oranı        : %{citation_rate:.1f} (pozitif + senaryo)")
        print(f"Ürün ID Eşleşme Oranı    : %{product_rate:.1f} (pozitif + senaryo)")
        print(f"Halüsinasyon/Tuzak Direnci: %{refusal_rate:.1f} (negatif + adversarial)")
        print(f"Ortalama Yanıt Süresi    : {avg_latency:.2f} sn (P95: {p95_latency:.2f} sn)")
        print("-" * 65)
        print(f"{'Kategori':<15} | {'Başarılı':<10} | {'Oran':<8} | {'Ort. Süre'}")
        print("-" * 65)

        category_stats = {}
        for cat in ("positive", "use_case", "negative", "adversarial"):
            rows = by_cat.get(cat, [])
            if not rows:
                continue
            cat_pass = sum(1 for r in rows if r["passed"])
            cat_rate = cat_pass / len(rows) * 100
            cat_lat = sum(r["latency_sec"] for r in rows) / len(rows)
            category_stats[cat] = {
                "passed": cat_pass,
                "total": len(rows),
                "pass_rate": round(cat_rate, 2),
                "avg_latency_sec": round(cat_lat, 3),
            }
            print(f"{cat:<15} | {cat_pass:2d}/{len(rows):<7d} | %{cat_rate:5.1f}  | {cat_lat:.2f} sn")

        print("=" * 65 + "\n")

        return {
            "model": self.model_name,
            "total": total,
            "passed": passed_count,
            "overall_pass_rate": round(passed_count / total * 100, 2),
            "citation_rate": round(citation_rate, 2),
            "product_hit_rate": round(product_rate, 2),
            "refusal_and_safety_rate": round(refusal_rate, 2),
            "avg_latency_sec": round(avg_latency, 3),
            "p95_latency_sec": round(p95_latency, 3),
            "categories": category_stats,
        }

    def save_reports(self, json_path: str = "eval_results.json", csv_path: str = "eval_results.csv") -> None:
        summary = self.print_summary()

        payload = {
            "summary": summary,
            "results": self.results,
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        fieldnames = [
            "id",
            "category",
            "search_size",
            "model",
            "passed",
            "citation_ok",
            "product_hit",
            "keyword_ok",
            "forbidden_ok",
            "latency_sec",
            "error",
            "query",
        ]
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in self.results:
                writer.writerow({k: r.get(k) for k in fieldnames})

        print(f"Detaylı JSON raporu kaydedildi: {json_path}")
        print(f"Özet CSV raporu kaydedildi   : {csv_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Techno Agent AI Eval Runner")
    parser.add_argument("--dataset", default="eval_dataset_2.json", help="Eval veri seti JSON yolu")
    parser.add_argument("--model", default="gemini-3.5-flash-lite", help="Test edilecek Gemini modeli")
    parser.add_argument("--delay", type=float, default=2.0, help="İstekler arası bekleme süresi (saniye)")
    parser.add_argument("--limit", type=int, default=None, help="İlk N örneği çalıştır (hızlı test için)")
    parser.add_argument("--strict-ids", action="store_true", help="Sadece expected_product_ids içindeki ID'leri kabul et")
    parser.add_argument("--json-out", default="eval_results.json", help="JSON çıktı dosya yolu")
    parser.add_argument("--csv-out", default="eval_results.csv", help="CSV çıktı dosya yolu")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluator = TechnoAgentEvaluator(
        dataset_path=args.dataset,
        model_name=args.model,
        delay_sec=args.delay,
        strict_ids=args.strict_ids,
    )
    evaluator.run(limit=args.limit)
    evaluator.save_reports(json_path=args.json_out, csv_path=args.csv_out)