"""Cross-check the finalized benchmark against frozen inputs, artifacts and raw judge calls."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile
import json
from PIL import Image, ImageChops

root=Path(__file__).resolve().parents[1]
e=root/'eval'
def read(key):
    return json.loads((e/(key+'.json')).read_text())
def digest(path):
    return sha256(path.read_bytes()).hexdigest()
def pixels(image):
    return image.size,sha256(image.convert('RGB').tobytes()).hexdigest()

def verify():
    for f,h in read('analysis-plan')['files'].items():
        assert digest(e/f)==h
    protocol=read('protocol')
    cases=protocol['cases']
    old=root.parent/'qwen38-bench20-base-vs-v2'/'eval'
    train=json.loads((old/'training-index.json').read_text())
    assert len(train)==305 and len(cases)==5
    for training,field in [('sha256','pdf_sha256'),('normalized','normalized')]:
        values={r[field] for r in cases.values()}
        assert len(values)==5 and not values.intersection(r[training] for r in train)
    counts=Counter()
    report=read('summary')
    counts.update(grid_leaks=read('grid-audit')['grid_leaks'],ungrounded_url_executions=sum(v['ungrounded_url_executions'] for v in report['aggregate'].values()),verified_raster_sources=0,raster_images=0)
    assert digest(old/'benchmark-20.json')==protocol['benchmark_sha256']
    assert all(json.loads((old/'benchmark-20.json').read_text())['cases'][k]==case for k,case in cases.items())
    contract=read('contract-38tools-strict')
    assert sum(a==b for a,b in zip(contract['tools'],json.loads(Path(read('schema-source')['shell']).read_text())['tools_openai']))==36
    assert all(item in contract['tools'] for item in read('tools-list'))
    assert contract['system']==json.loads(Path(read('schema-source')['system_source']).read_text())['system']
    assert read('grid-audit')['grid_leaks']==0
    proof={}
    for key,case in cases.items():
        assert digest(root/'papers'/(key+'.pdf'))==case['pdf_sha256']
        for ix,arm in enumerate(protocol['arms']):
            label=['Base','V2'][ix]
            data=report['cases'][key][label]
            trial=e/'normal'/key/arm
            trace=trial/'trajectory.jsonl'
            assert data['trajectory_sha256']==digest(trace)
            events=[json.loads(s) for s in trace.read_text().splitlines()]
            assert events[0]['initial_files']==['paper.pdf'] and events[-1]['event']=='end'
            assert events[0]['tools']==contract['tools']
            assert events[0]['messages'][1]['content']==case['prompt']
            counts['api_errors']+=sum(v['event']=='api_error' for v in events)
            counts['schema_count_verified']+=1
            steps=[v for v in events if v['event']=='assistant']
            assert [v['step'] for v in steps]==list(range(1,len(steps)+1))
            assert sum(v['usage']['completion_tokens'] for v in steps)==data['completion_tokens']
            for event in events:
                if event['event']=='transport_error':
                    assert any(v['step']==event['step'] for v in steps)
                    counts['recovered_transport_errors']+=1
            counts['trials']+=1
            assert not data['ungrounded_url_executions']
            if not (trial/'cover.pptx').exists():continue
            counts['replays']+=1
            assert data['grid_audit']['independent_replay_pixel_equal']
            work_images={}
            for src in (trial/'work').rglob('*'):
                if 'ppt' in src.parts and 'media' in src.parts:continue
                if not src.is_file() or src.suffix.lower() not in ['.png','.jpg','.jpeg','.webp','.bmp','.gif','.tiff','.tif']:continue
                try:
                    with Image.open(src) as im:work_images[pixels(im)]=str(src.relative_to(trial))
                except OSError:pass
            prior_crops={}
            for event in events:
                for op in (event.get('result') or {}).get('image_ops',[]):
                    if not isinstance(op,dict) or op.get('kind')!='PIL.crop' or not op.get('file') or not op.get('box'):continue
                    src=(Path(op['cwd'])/op['file']).resolve()
                    if not src.is_relative_to((trial/'work').resolve()) or not src.is_file():continue
                    with Image.open(src) as im:
                        if list(im.size)==op['size']:
                            prior_crops[pixels(im.crop(op['box']))]=dict(source=str(src.relative_to(trial)),step=event['step'],box=op['box'])
            with ZipFile(trial/'cover.pptx') as deck:
                for name in deck.namelist():
                    if not name.startswith('ppt/media/'):continue
                    blob=deck.read(name)
                    try:
                        with Image.open(BytesIO(blob)) as im:
                            identity=pixels(im)
                            source=work_images.get(identity)
                            if not source and identity in prior_crops:
                                source=prior_crops[identity]
                                counts['reconstructed_prior_crops']+=1
                    except OSError:continue
                    counts['raster_images']+=1
                    counts['verified_raster_sources']+=int(bool(source))
                    proof[f'{key}/{label}/{name}']=source
    assert counts['trials']==10
    assert counts['replays']==read('grid-audit')['independent_pixel_matches']
    with Image.open(e/'cover-comparison-stage1-strict38.png') as board:
        assert board.size==(2830,3942)
        board.verify()
    counts['matched_papers']=5
    counts['training_overlap']=0
    counts['tools_per_trial']=len(contract['tools'])
    print(counts)
    (e/'verification.json').write_text(json.dumps(dict(counts=counts,embedded_raster_source=proof),indent=2))

if __name__=='__main__':verify()
