"""Offline evidence lookup. Image cues are curated catalog metadata, never generated at inference."""
import argparse
import csv
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KB = ROOT / "kb"
SAMPLE = ROOT.parents[1] / "data" / "入选作品.csv"
STOP = set("a an art artist artwork as and at by for from in into is it of on or the to with their this that are has one two three untitled de la le en et du les un une el".split())


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def words(text):
    normalized = "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c))
    parts = re.findall(r"[a-z]+|[\u3400-\u9fff]+", normalized)
    result = []
    for part in parts:
        if part.isascii():
            if len(part) > 1 and part not in STOP:
                result.append(part)
        else:
            result.extend(part[i:i+2] for i in range(max(1, len(part)-1)))
    return result


class LocalKnowledge:
    def __init__(self, directory=KB, sample=SAMPLE):
        self.directory = directory
        nodes = json.loads((directory / "documents.json").read_text())
        self.docs = {n["id"]: n for n in nodes}
        if len(nodes) != len(self.docs):
            raise ValueError("Duplicate knowledge ID")
        with sample.open(encoding="utf-8-sig", newline="") as f:
            self.works = {r["作品编号"]:r for r in csv.DictReader(f)}
        with (directory / "image_cues.tsv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        self.cues = {r["work_id"]:set(r["visible_features"].split(";")) for r in rows}
        if len(rows)!=len(self.cues) or self.cues.keys()!=self.works.keys():
            raise ValueError("Image metadata must match the frozen artwork list")
        self.facts = json.loads((directory / "catalog_facts.json").read_text())
        if not self.facts.keys() <= self.works.keys():
            raise ValueError("Catalog facts reference an unknown work")
        self.neighbors = defaultdict(list)
        for edge in json.loads((directory / "relations.json").read_text()):
            left,right=edge["start"],edge["end"]
            if left not in self.docs or right not in self.docs:raise ValueError(f"Dangling link: {edge}")
            self.neighbors[left].append((edge["relation"],right))
            self.neighbors[right].append(("inverse_"+edge["relation"],left))
        self.by_cue = defaultdict(list)
        self.by_topic = defaultdict(list)
        counts = {}
        for n in nodes:
            for cue in n["cues"]:self.by_cue[cue].append(n["id"])
            for topic in n["topics"]:self.by_topic[topic].append(n["id"])
            counts[n["id"]] = Counter(words(" ".join([n["title"]]*2 + n["aliases"] + [n["text"]])))
        df=Counter(w for c in counts.values() for w in c)
        self.idf={w: math.log(1+(len(nodes)-cnt+0.5)/(cnt+0.5)) for w,cnt in df.items()}
        avg=sum(map(lambda c:sum(c.values()), counts.values()))/len(nodes)
        self.weights={}
        for k,c in counts.items():
            length=sum(c.values())
            self.weights[k]={w:self.idf[w]*n*2.2/(n+1.2*(0.25+0.75*length/avg)) for w,n in c.items()}

    def fingerprint(self):
        files=[self.directory/n for n in ("documents.json","relations.json","image_cues.tsv","catalog_facts.json")]
        files.append(Path(__file__))
        return {p.name:file_hash(p) for p in files}

    def lookup(self,work_id=None,query="",limit=3):
        if not 1<=limit<=10:raise ValueError("limit must be 1–10")
        if work_id is not None:
            if work_id not in self.works:raise ValueError(f"Unknown artwork: {work_id}")
            row=self.works[work_id];query=" ".join([row["作品名称"],row["艺术家"],query])
        cues=self.cues.get(work_id,set()); keys=set(words(query))
        catalog_cues=set(self.facts.get(work_id,{}).get("cues",[]))
        direct={}; traces={}
        for k,n in self.docs.items():
            matches=sorted(cues.intersection(n["cues"]))
            catalog=sorted(catalog_cues.intersection(n["cues"]))
            lexical=sorted(keys.intersection(self.weights[k]))
            bm25=sum(self.weights[k][w] for w in lexical)
            # Shared physical cues dominate isolated title fragments. Rare matches beat broad ones.
            visual=sum(math.log(1+len(self.docs)/len(self.by_cue[w])) for w in matches)
            score=visual+3.0*len(catalog)+min(bm25/3,4.0)
            if matches or catalog or (bm25>=3 and lexical):
                direct[k]=score;traces[k]=dict(visible_features=matches,catalog_features=catalog,catalog_source=self.facts[work_id]["source"] if catalog else None,query_terms=lexical)
        bonuses=defaultdict(float);paths={}
        for seed in sorted(direct,key=lambda k:(-direct[k],k))[:3]:
            for rel,neighbor in self.neighbors[seed]:
                # Require independent image or text support before a neighbor enters top-k.
                if neighbor not in direct:continue
                bonus=min(1.3,0.15*direct[seed])
                if bonus>bonuses[neighbor]:
                    bonuses[neighbor]=bonus;paths[neighbor]=dict(via=seed,relation=rel)
        ranks=sorted(direct,key=lambda k:(-round(direct[k]+bonuses[k],8),k))
        return [dict(id=k,title=self.docs[k]["title"],text=self.docs[k]["text"],source=self.docs[k]["source"],
                     score=round(direct[k]+bonuses[k],4),trace=dict(**traces[k],graph_path=paths.get(k)))
                for k in ranks[:limit]]

    def inspect(self,k):
        n=self.docs[k]
        return dict(**n,links=[dict(relation=r,target=t) for r,t in self.neighbors[k]],
                    shared_topics={t:[x for x in self.by_topic[t] if x!=k] for t in n["topics"]},
                    indexed_works=[i for i,c in self.cues.items() if c.intersection(n["cues"])])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    look=sub.add_parser("lookup");look.add_argument("--work");look.add_argument("--query",default="");look.add_argument("--limit",type=int,default=3)
    show=sub.add_parser("show");show.add_argument("node")
    args=parser.parse_args();kb=LocalKnowledge()
    if args.command=="show":
        if args.node not in kb.docs:parser.error("Unknown document ID")
        result=kb.inspect(args.node)
    else:
        if not args.work and not args.query:parser.error("Provide --work or --query")
        result=kb.lookup(args.work,args.query,args.limit)
    print(json.dumps(result,ensure_ascii=False,indent=2))
