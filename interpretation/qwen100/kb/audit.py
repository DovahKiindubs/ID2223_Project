"""Rebuild the retrieval audit offline using the frozen sample and local evidence graph."""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from local_kb import LocalKnowledge, KB, ROOT
from run import read, retrieval

def main():
    graph=LocalKnowledge(); legacy=retrieval(read(ROOT/'background.json'))
    rows=[]
    for k,r in graph.works.items():
        old=legacy(r['作品名称']+' '+r['艺术家'])
        new=graph.lookup(k)
        rows.append(dict(work=k,title=r['作品名称'],old=[x['id'] for x in old],
                         new=[dict(id=x['id'],trace=x['trace']) for x in new]))
    (KB/'retrieval_audit.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
    with (KB/'review20.tsv').open(encoding='utf-8') as f:
        review=list(csv.DictReader(f,delimiter='\t'))
    assert [r['work_id'] for r in review]==[r['work'] for r in rows[2::5]]
    print('Nonempty:',sum(bool(r['old']) for r in rows),'->',sum(bool(r['new']) for r in rows))
    for field in ('old_top1','new_top1'):
        print(field, {label:sum(r[field]==label for r in review) for label in ('0','1','2')})
if __name__=='__main__':main()
