"""Compare retrieval strategies against manually judged course URLs.

Input JSON array: [{"query":"...", "relevant_urls":["https://..."]}].
Use an independently labelled dataset; no synthetic performance claims.
"""
import argparse
import json
import math
import time
from pathlib import Path
from search import CourseSearch,load_catalog
from hybrid import HybridSearch

def evaluate(engine,cases,mode,k):
    rows=[]
    for case in cases:
        relevant=set(case["relevant_urls"])
        if not relevant: raise ValueError("Each case needs relevant URLs")
        start=time.perf_counter()
        hits=engine.search(case["query"],limit=k,mode=mode,**case.get("filters",{}))
        latency=time.perf_counter()-start
        flags=[int(h.course.url in relevant) for h in hits]
        dcg=sum(v/math.log2(i+2) for i,v in enumerate(flags))
        ideal=sum(1/math.log2(i+2) for i in range(min(k,len(relevant))))
        rows.append([sum(flags)/len(relevant),sum(flags)/k,next((1/(i+1) for i,v in enumerate(flags) if v),0),dcg/ideal,latency])
    if not rows: raise ValueError("No evaluation cases")
    result={name:sum(r[i] for r in rows)/len(rows) for i,name in enumerate(["recall","precision","mrr","ndcg","mean_seconds"])}
    result["p95_seconds"]=sorted(r[4] for r in rows)[math.ceil(.95*len(rows))-1]
    return result

if __name__=="__main__":
    from sentence_transformers import CrossEncoder
    parser=argparse.ArgumentParser()
    parser.add_argument("labels",type=Path)
    parser.add_argument("--k",type=int,default=5,choices=range(1,21))
    args=parser.parse_args()
    engine=HybridSearch(CourseSearch(load_catalog(Path(__file__).with_name("course_catalogue.csv"))),CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2",device="cpu"))
    cases=json.loads(args.labels.read_text())
    print(json.dumps({mode:evaluate(engine,cases,mode,args.k) for mode in ("dense","hybrid","rerank")},indent=2))
