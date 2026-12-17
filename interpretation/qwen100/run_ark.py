"""Run the Ark vision model on the frozen inputs from the linked Qwen experiment."""
import argparse
import csv
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from run import CODES, REF, ROOT, dump, jpeg, read, sha

sys.path.insert(0, str(ROOT.parents[1]))
from art_rag import settings, get_client, payload
from provider import output_text

SOURCE = ROOT / 'runs' / '12fd6ad388b0'


def valid_answer(raw, model):
    if raw.get('model') != model or raw.get('status') != 'completed':
        raise ValueError(f"Unexpected model/status: {raw.get('model')}, {raw.get('status')}")
    answer = json.loads(output_text(raw))
    if isinstance(answer, dict) and answer.get("type") == "json_object":
        del answer["type"]  # Remove the format marker only; never change a score.
    if not isinstance(answer, dict) or set(answer) != set(CODES):
        raise ValueError("Expected 14 rubric codes")
    if any(type(n) is not int or not 0 <= n <= 4 for n in answer.values()):
        raise ValueError("Scores must be integers in [0,4]")
    return answer


def main():
    config = settings()
    client = get_client(config)
    previous = read(SOURCE / 'manifest.json')
    sample = REF / '入选作品.csv'
    assert sha(sample.read_bytes()) == previous['sample_sha256']
    rows = list(csv.DictReader(sample.open(encoding='utf-8-sig')))
    assert len(rows) == len({r['作品编号'] for r in rows}) == 100
    inputs = {}
    images = {}
    for row in rows:
        k = row['作品编号']
        record = read(SOURCE / 'inputs' / (k + '.json'))
        assert record['image_sha256'] == row['图像SHA256']
        assert set(record['fields']) == {'title', 'artist', 'year'}
        inputs[k] = record
        images[k] = jpeg(row)
    manifest = {key: previous[key] for key in ('rubric','system','sample_sha256','protocol','retrieval','knowledge_files','image_max_edge','quality')}
    manifest.update(provider='ark', model=config['model'], endpoint=config['base_url'], reference_run=SOURCE.name,
                    input_snapshot_sha256=sha(json.dumps(inputs,sort_keys=True).encode()),
                    max_output_tokens=256, temperature=0, disable_thinking=True, tools=[],
                    output_format='json_object', runner_sha256=sha(Path(__file__).read_bytes()))
    manifest['format_instruction'] = '以 JSON 对象返回维度代码和整数分数。'
    config['disable_thinking'] = True
    dest = ROOT / 'runs' / ('ark-' + sha(json.dumps(manifest,sort_keys=True).encode())[:12])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.resume:
        dest = args.resume.resolve()
        saved = read(dest/'manifest.json')
        if {k:v for k,v in saved.items() if k!='runner_sha256'} != {k:v for k,v in manifest.items() if k!='runner_sha256'}:
            raise ValueError("Experiment settings changed")
        dump(dest/'resume_revision.json',dict(runner_sha256=manifest['runner_sha256'],change='Accept optional type=json_object format marker'))
    else:
        dest.mkdir(parents=True, exist_ok=True)
        dump(dest/'manifest.json', manifest)
    for k, val in inputs.items():
        dump(dest/'inputs'/(k+'.json'), val)
    tasks = [(k,arm) for k in inputs for arm in ('baseline','rag')]
    random.Random(42).shuffle(tasks)
    print('RUN',dest,flush=True)

    def infer(task):
        k,arm=task
        record=inputs[k]
        evidence=record['retrieved'] if arm=='rag' else []
        fields=dict(**record['fields'],background=[{'title':c['title'],'text':c['text']} for c in evidence])
        path=dest/'deepseek'/arm/(k+'.json')
        if path.exists():
            assert valid_answer(read(path)['raw'],config['model']) == read(path)['answer']
            return
        text=json.dumps(fields,ensure_ascii=False)
        messages=[{'role':'system','content':[{'type':'input_text','text':previous['system']+previous['rubric']+'\n'+manifest['format_instruction']}]},
                  {'role':'user','content':[{'type':'input_text','text':text},{'type':'input_image','image_url':'data:image/jpeg;base64,'+images[k]}]}]
        req=payload(config,messages,max_tokens=256)
        req['text']={'format':{'type':'json_object'}}
        for attempt in range(2):
            prior = dest/'invalid_outputs'/arm/(k+f'-{attempt}.json')
            raw = read(prior) if prior.exists() else client.call(req)
            try:
                answer=valid_answer(raw,config['model'])
            except (json.JSONDecodeError,ValueError):
                dump(dest/'invalid_outputs'/arm/(k+f'-{attempt}.json'),raw)
                if attempt:raise
                continue
            dump(path,dict(work=k,arm=arm,model=config['model'],image_sha256=record['image_sha256'],
                           source_ids=[c['id'] for c in evidence],format_retry=attempt,answer=answer,raw=raw))
            return

    infer(tasks[0])
    with ThreadPoolExecutor(5) as pool:
        for i,_ in enumerate(pool.map(infer,tasks[1:]),2):
            if i%25==0:print(i,'/200',flush=True)

if __name__=='__main__':
    main()
