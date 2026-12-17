"""Build the offline document catalog from verified local inputs; validate its links."""
import csv
import json
from pathlib import Path

KB=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def main():
    base={row["id"]:row for row in read(KB.parent/"background.json")}
    updates=read(KB/"document_updates.json")
    nodes=[{**base.get(u["id"],{}), **u} for u in updates]
    ids={n["id"] for n in nodes}
    if len(ids)!=len(nodes) or not set(base)<=ids:raise ValueError("Missing or duplicate document ID")
    with (KB/"image_cues.tsv").open() as f:rows=list(csv.DictReader(f,delimiter="\t"))
    with (KB.parents[2]/"data/入选作品.csv").open(encoding="utf-8-sig") as f:works={r["作品编号"] for r in csv.DictReader(f)}
    if len(rows)!=len(works) or {r["work_id"] for r in rows}!=works:raise ValueError("Missing/duplicate artwork index")
    cues={c for r in rows for c in r["visible_features"].split(";")}
    facts=read(KB/"catalog_facts.json")
    if not set(facts)<=works:raise ValueError("Unknown work in source facts")
    for fact in facts.values():
        if not fact['source'].startswith('https://') or not fact['fact']:raise ValueError('Incomplete catalog fact')
        cues.update(fact['cues'])
    for n in nodes:
        if (not n["text"].strip() or not n["source"].startswith("https://") or
                not n["anchors"] or not set(n["cues"])<=cues):raise ValueError("Invalid node "+n["id"])
    for edge in read(KB/"relations.json"):
        if edge["start"] not in ids or edge["end"] not in ids or edge['relation'] not in {'related','uses_medium','compare'}:
            raise ValueError(f"Invalid link {edge}")
    p=KB/"documents.json";tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(nodes,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
    print(f"{len(nodes)} documents; {len(works)} indexed artworks; {len(facts)} technical records")
if __name__=="__main__":main()
