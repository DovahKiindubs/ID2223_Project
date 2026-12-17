"""Local paired contemporary-art experiment, independent of the Ark client and judge scores."""
import argparse, base64, csv, hashlib, io, json, math, os, random, re, unicodedata
from collections import Counter
from pathlib import Path
from urllib.request import build_opener, ProxyHandler, Request
from PIL import Image, ImageOps
from local_kb import LocalKnowledge

ROOT = Path(__file__).resolve().parent
REF = ROOT.parent / 'reference_100'
DATA = Path(os.getenv('ART_IMAGE_ROOT', ROOT.parents[1] / 'data'))
BASE = 'http://127.0.0.1:11434'
OPENER = build_opener(ProxyHandler({}))
MODELS = ['qwen2.5vl:3b','qwen2.5vl:7b']
CODES = 'IBMPCGVATEONFS'
SYSTEM = '你是当代艺术作品的评阅者。直接观察原图，依据下列维度和锚点独立评分。背景卡如与作品无关可以忽略。只输出14个维度代码及其0到4的整数分数。\n'
STOP = set('a an and at by for from in into is it of on or the to with this that are has as one two three image appears showing shows artwork untitled de la le en et du les un une el'.split())

def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2))
    tmp.replace(path)

def read(path): return json.loads(path.read_text())
def sha(data): return hashlib.sha256(data).hexdigest()
def api(route, body=None):
    req=Request(BASE+route, data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    with OPENER.open(req,timeout=360) as res: return json.load(res)

def jpeg(row):
    p=DATA/row['图像相对路径']
    raw=p.read_bytes()
    if sha(raw)!=row['图像SHA256']:raise ValueError(f"Image changed: {p}")
    im=ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert('RGB')
    im.thumbnail((1024,1024)); out=io.BytesIO(); im.save(out,format='JPEG',quality=85)
    return base64.b64encode(out.getvalue()).decode()

def tokens(text):
    return [w for w in re.findall(r'[^\W\d_]+',unicodedata.normalize('NFC',text).casefold()) if len(w)>1 and w not in STOP]

def retrieval(cards):
    counts=[Counter(tokens(c['title']+' '+c['text'])) for c in cards]
    df=Counter(w for c in counts for w in c)
    idf={w:math.log((1+len(cards))/(1+n))+1 for w,n in df.items()}
    def vec(cnt):
        v={w:(1+math.log(n))*idf[w] for w,n in cnt.items() if w in idf}; norm=math.sqrt(sum(x*x for x in v.values()))
        return {w:x/norm for w,x in v.items()} if norm else {}
    docs=[vec(c) for c in counts]
    def search(query):
        q=vec(Counter(tokens(query)))
        scores=[sum(v*d.get(w,0) for w,v in q.items()) for d in docs]
        return [dict(cards[i],similarity=round(scores[i],6)) for i in sorted(range(len(cards)),key=lambda i:-scores[i])[:3] if scores[i]>0]
    return search

def chat(model,messages,limit,schema=None):
    req=dict(model=model,messages=messages,options=dict(num_ctx=8192,num_predict=limit,temperature=0,seed=42),stream=False)
    if schema:req['format']=schema
    res=api('/api/chat',req)
    if res.get('model')!=model or not res.get('done') or res.get('done_reason')!='stop' or res['message'].get('tool_calls'):
        raise RuntimeError('Unexpected response: '+str(res)[:400])
    return res

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retriever", choices=("linked", "legacy"), default="linked")
    parser.add_argument("--prepare-only", action="store_true", help="构建离线检索，不加载模型")
    args = parser.parse_args()
    kb = LocalKnowledge() if args.retriever == "linked" else None
    rows=list(csv.DictReader((REF/'入选作品.csv').open(encoding='utf-8-sig')))
    assert len(rows)==len({r['作品编号'] for r in rows})==100
    rubric=(REF/'评分标准.md').read_text().split('校准例：')[0]
    assert 'CA-' not in rubric
    cards=read(ROOT/'background.json');assert len(cards)==58
    search = retrieval(cards)
    def retrieve(k, query):
        return kb.lookup(k) if kb else search(query)
    if args.prepare_only:
        print(json.dumps({r['作品编号']:[c['id'] for c in retrieve(r['作品编号'],r['作品名称']+' '+r['艺术家'])] for r in rows}, ensure_ascii=False,indent=2))
        return
    tags={x['name']:x['digest'] for x in api('/api/tags')['models']}
    config=dict(models={m:tags[m] for m in MODELS},ollama=api('/api/version'),rubric=rubric,system=SYSTEM,protocol="direct_image_scores_only",sample_sha256=sha((REF/'入选作品.csv').read_bytes()),knowledge_sha256=sha((ROOT/'background.json').read_bytes()),script_sha256=sha(Path(__file__).read_bytes()),retrieval='TF-IDF cosine top 3 positive; title + artist; zero results retained',image_max_edge=1024,quality=85,num_predict=256,num_ctx=8192,temperature=0,seed=42)
    if kb:
        config.update(retrieval="linked local image-cue index + BM25 + corroborated graph neighbors", knowledge_files=kb.fingerprint())
    target=ROOT/'runs'/sha(json.dumps(config,sort_keys=True).encode())[:12];target.mkdir(parents=True,exist_ok=True);dump(target/'manifest.json',config)
    print('RUN',target,flush=True)
    inputs={}
    for r in rows:
        k=r['作品编号'];path=target/'inputs'/(k+'.json');img=jpeg(r)
        if not path.exists():
            fields = dict(title=r['作品名称'], artist=r['艺术家'], year=r['年代'])
            query = fields['title'] + ' ' + fields['artist']
            dump(path, dict(fields=fields, query=query, image_sha256=r['图像SHA256'], retrieved=retrieve(k, query)))
        inputs[k]=(img,read(path))
    props = {k: {'type':'integer','enum':list(range(5))} for k in CODES}
    schema={'type':'object','properties':props,'required':list(props),'additionalProperties':False}
    tasks=[(k,arm) for k in inputs for arm in ['baseline','rag']];random.Random(42).shuffle(tasks)
    for model in MODELS:
        for i,(k,arm) in enumerate(tasks,1):
            path=target/model.split(':')[1]/arm/(k+'.json')
            if not path.exists():
                img,data=inputs[k];evidence=data['retrieved'] if arm=='rag' else []
                body=dict(**data['fields'],background=[{'title':c['title'],'text':c['text']} for c in evidence])
                messages=[dict(role='system',content=SYSTEM+rubric),dict(role='user',content=json.dumps(body,ensure_ascii=False),images=[img])]
                res=chat(model,messages,256,schema);answer=json.loads(res['message']['content'])
                assert set(answer)==set(props)
                assert all(type(answer[c])==int and 0<=answer[c]<=4 for c in CODES)
                dump(path,dict(work=k,arm=arm,model=model,image_sha256=data['image_sha256'],source_ids=[x['id'] for x in evidence],answer=answer,raw=res))
            if i%25==0:print(model,i,'/200',flush=True)
if __name__=='__main__':main()
