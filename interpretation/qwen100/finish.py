"""Complete interrupted local runs. Keep failed responses and flag bounded-format retries."""
import json,random
from run import ROOT, REF, CODES, MODELS, api, dump, read, jpeg
import csv
def main():
    target=ROOT/'runs/94517e312327'
    manifest=read(target/'manifest.json')
    tags={x['name']:x['digest'] for x in api('/api/tags')['models']}
    assert all(manifest['models'][m]==tags[m] for m in MODELS)
    sample=list(csv.DictReader((REF/'入选作品.csv').open(encoding='utf-8-sig')))
    inputs={r['作品编号']:(jpeg(r),read(target/'inputs'/(r['作品编号']+'.json'))) for r in sample}
    tasks=[(k,a) for k in inputs for a in ('baseline','rag')];random.Random(42).shuffle(tasks)
    for model in MODELS:
        for i,(k,arm) in enumerate(tasks,1):
            p=target/model.split(':')[1]/arm/(k+'.json')
            if p.exists():continue
            img,data=inputs[k];ev=data['retrieved'] if arm=='rag' else []
            body=dict(**data['fields'],background=[{'title':c['title'],'text':c['text']} for c in ev])
            messages=[dict(role='system',content=manifest['system']+manifest['rubric']),dict(role='user',content=json.dumps(body,ensure_ascii=False),images=[img])]
            for attempt in (0,1,2):
                props=dict(interpretation={'type':'string'},**{c:{'type':'integer','enum':list(range(5))} for c in CODES})
                if attempt:props['interpretation']['maxLength']=90 if attempt==1 else 50
                schema={'type':'object','properties':props,'required':list(props),'additionalProperties':False}
                req=dict(model=model,messages=messages,options=dict(num_ctx=8192,num_predict=1800,temperature=0,seed=42),stream=False,format=schema)
                res=api('/api/chat',req)
                try:
                    assert res.get('model')==model and res.get('done') and res.get('done_reason')=='stop' and not res['message'].get('tool_calls')
                    a=json.loads(res['message']['content']);assert set(a)==set(props) and a['interpretation'].strip()
                    assert all(type(a[c])==int and 0<=a[c]<=4 for c in CODES)
                except (ValueError,KeyError,AssertionError):
                    dump(target/'failed_attempts'/model.split(':')[1]/arm/(k+f'-{attempt}.json'),res)
                    if attempt==2:raise
                    continue
                dump(p,dict(work=k,arm=arm,model=model,image_sha256=data['image_sha256'],source_ids=[x['id'] for x in ev],answer=a,raw=res,format_retry=attempt))
                break
            if i%25==0:print(model,i,'/200',flush=True)
if __name__=='__main__':main()
