"""Score a completed paired run against the sealed single-judge reference."""
import csv, hashlib, json, random, statistics, sys
from pathlib import Path
from collections import Counter
from run import CODES, REF, read, dump

def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def summarize(pairs):
    a,b=zip(*pairs);d=[x-y for x,y in pairs];rng=random.Random(42)
    draws=sorted(sum(rng.choices(d,k=len(d)))/len(d) for _ in range(10000))
    return dict(n=len(d),baseline=statistics.mean(a),rag=statistics.mean(b),gain=statistics.mean(d),
                ci95=[draws[249],draws[9749]],better=sum(x>0 for x in d),worse=sum(x<0 for x in d),tied=d.count(0))

def main(path):
    v=read(REF/'版本记录.json')
    for name,h in v['文件SHA256'].items():
        assert hashlib.sha256((REF/name).read_bytes()).hexdigest()==h
    ref=list(csv.DictReader((REF/'参考评分.csv').open(encoding='utf-8-sig')))
    assert len(ref)==len({r['作品编号'] for r in ref})==100
    dims=dict(zip(CODES,list(ref[0])[3:17],strict=True))
    cfg=read(path/'manifest.json')
    rows=[];texts=[];results={}
    ark = cfg.get('provider') == 'ark'
    models = ('deepseek',) if ark else ('3b', '7b')
    if ark:
        from run_ark import valid_answer
    for model in models:
        all_zero=Counter(); retries=Counter(); per_work_scores=[]
        with_cards=[]; without_cards=[]
        pairs=[]; per_dim={c:[] for c in CODES}; high=[[],[]]; low=[[],[]]
        for r in ref:
            k=r['作品编号'];inputs=read(path/'inputs'/(k+'.json'));errs=[[],[]];predictions=[];retry_pair=False;entry={'work':k,'title':r['作品名称'],'model':model}
            for j,arm in enumerate(['baseline','rag']):
                rec=read(path/model/arm/(k+'.json'));a=rec['answer']
                assert rec['work']==k and rec['arm']==arm and rec['image_sha256']==inputs['image_sha256']
                if ark:
                    assert rec['model']==cfg['model'] and valid_answer(rec['raw'],cfg['model'])==a
                else:
                    assert rec['model']=='qwen2.5vl:'+model
                    assert rec['raw']['done_reason']=='stop' and not rec['raw']['message'].get('tool_calls')
                assert rec['source_ids']==([c['id'] for c in inputs['retrieved']] if j else [])
                predictions.append(a)
                all_zero[arm]+=int(all(a[c]==0 for c in CODES))
                retries[arm]+=int(rec.get('format_retry',0)>0)
                retry_pair=retry_pair or rec.get('format_retry',0)>0
                if cfg.get('protocol') == 'direct_image_scores_only':
                    assert set(a) == set(CODES) and set(inputs['fields']) == {'title','artist','year'}
                else:
                    entry[arm] = a['interpretation']
                errs[j]=[abs(a[c]-int(r[dims[c]])) for c in CODES]
            for i,c in enumerate(CODES):
                truth=int(r[dims[c]]);per_dim[c].append((errs[0][i],errs[1][i]))
                preds=[a[c] for a in predictions]
                assert all(type(n)==int and 0<=n<=4 for n in preds)
                if truth>=3 or truth==0:
                    selected=high if truth>=3 else low
                    for j in (0,1):selected[j].append(errs[j][i])
                rows.append(dict(work=k,title=r['作品名称'],model=model,dimension=dims[c],reference=truth,baseline=preds[0],rag=preds[1]))
            pair = tuple(map(statistics.mean, errs))
            pairs.append((pair, r['来源状态']))
            (with_cards if inputs['retrieved'] else without_cards).append(pair)
            per_work_scores.append((pair, retry_pair))
            entry['cards'] = ' | '.join(c['title'] for c in inputs['retrieved'])
            if cfg.get('protocol') == 'direct_image_scores_only':
                entry.update(mae_baseline=pair[0], mae_rag=pair[1])
            else:
                entry['judge'] = r['评委判词']
            texts.append(entry)
        results[model]=dict(with_cards=summarize(with_cards) if with_cards else None, without_cards=summarize(without_cards) if without_cards else None, all_zero_artworks=dict(all_zero),bounded_retry_responses=dict(retries),
            no_retry_pairs=summarize([p for p,retry in per_work_scores if not retry]),all=summarize([p for p,s in pairs]),web76=summarize([p for p,s in pairs if s!='未独立核实网页正文']),
            core=dict(n=len(high[0]),baseline=statistics.mean(high[0]),rag=statistics.mean(high[1])),
            zero=dict(n=len(low[0]),baseline=statistics.mean(low[0]),rag=statistics.mean(low[1])),
            dimensions={dims[c]:[statistics.mean(x) for x in zip(*p)] for c,p in per_dim.items()})
    results['constant_zero_mae']=statistics.mean(int(r[d]) for r in ref for d in dims.values())
    results['retrieval_card_counts']=dict(Counter(len(read(f)['retrieved']) for f in (path/'inputs').glob('*.json')))
    write_csv(path/'scores.csv',rows);write_csv(path/('per_work.csv' if cfg.get('protocol') == 'direct_image_scores_only' else 'interpretations.csv'),texts);dump(path/'metrics.json',results)
    for model in models:print(model,{k:v for k,v in results[model].items() if k!='dimensions'})
    print('constant_zero',results['constant_zero_mae'],'retrieval',results['retrieval_card_counts'])
if __name__=='__main__':main(Path(sys.argv[1]))
