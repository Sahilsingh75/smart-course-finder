"""Hybrid retrieval over the existing course catalogue."""
import math
import re
from collections import Counter
from dataclasses import dataclass
from search import QUERY_PREFIX, ALL_LEVELS, ALL_ACCESS, ALL_PROVIDERS

def tokens(text):
    return re.findall(r"[a-z0-9]+(?:[+#.-][a-z0-9]+)*", text.lower())

def course_text(course):
    return " ".join(str(x) for x in (course.name, course.category, course.description, course.provider, course.level) if x)

@dataclass(frozen=True)
class Hit:
    course_id: int
    course: object
    score: float

class HybridSearch:
    def __init__(self, engine, reranker=None):
        self.engine = engine
        self.courses = engine.courses
        self.reranker = reranker
        self.docs = [Counter(tokens(course_text(c))) for c in self.courses]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lengths) / max(1, len(self.docs)) or 1
        df = Counter(t for d in self.docs for t in d)
        self.idf = {t: math.log(1+(len(self.docs)-n+.5)/(n+.5)) for t,n in df.items()}

    def eligible(self, level=ALL_LEVELS, access=ALL_ACCESS, provider=ALL_PROVIDERS, max_hours=None, min_rating=0):
        ids = set()
        for i,c in enumerate(self.courses):
            if level != ALL_LEVELS and c.level != level: continue
            if access != ALL_ACCESS and c.access != access: continue
            if provider != ALL_PROVIDERS and c.provider != provider: continue
            if min_rating and (c.rating is None or c.rating < min_rating): continue
            if max_hours is not None:
                m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:hours?|hrs?)", c.duration.strip(), re.I)
                if not m or float(m[1]) > max_hours: continue
            ids.add(i)
        return ids

    def sparse(self, query, eligible):
        terms = set(tokens(query))
        scores = []
        for i in eligible:
            d = self.docs[i]
            norm = 1.5*(.25+.75*self.lengths[i]/self.avg)
            score = sum(self.idf.get(t,0)*d[t]*2.5/(d[t]+norm) for t in terms if d[t])
            if score > 0: scores.append((i,score))
        return [i for i,_ in sorted(scores,key=lambda x:(-x[1],x[0]))]

    def search(self, query, limit=8, mode="rerank", candidates=50, **filters):
        if not query.strip() or len(query)>2000: raise ValueError("Enter a query of 1-2000 characters.")
        if mode not in {"dense","hybrid","rerank"}: raise ValueError("Unknown retrieval mode")
        eligible = self.eligible(**filters)
        if not eligible: return []
        scores, ids = self.engine.index.search(self.engine.encode([QUERY_PREFIX+query]), self.engine.index.ntotal)
        dense = [int(i) for i in ids[0] if int(i) in eligible][:candidates]
        fused = {i:1/(60+r) for r,i in enumerate(dense,1)}
        if mode != "dense":
            for r,i in enumerate(self.sparse(query,eligible)[:candidates],1):
                fused[i] = fused.get(i,0)+1/(60+r)
        ranked = sorted(fused,key=lambda i:(-fused[i],i))[:candidates]
        if mode == "rerank" and self.reranker is not None:
            predictions = self.reranker.predict([(query,course_text(self.courses[i])) for i in ranked])
            ranked = [i for i,_ in sorted(zip(ranked,predictions),key=lambda x:-float(x[1]))]
        return [Hit(i,self.courses[i],fused[i]) for i in ranked[:max(1,min(limit,20))]]
