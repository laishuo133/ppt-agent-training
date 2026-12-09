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
    train=read('training-index')
    assert len(train)==305 and len(cases)==20
    for training,field in [('sha256','pdf_sha256'),('normalized','normalized')]:
        values={r[field] for r in cases.values()}
        assert len(values)==20 and not values.intersection(r[training] for r in train)
    assert Counter(r['kind'] for r in cases.values())==dict(open=8,figure=6,logo=4,text=2)
    counts=Counter()
    report=read('summary')
    complete=len(report['cases'])==20
    judge=read('blind-judge') if complete else None
    counts.update(grid_leaks=0,ungrounded_url_executions=0,verified_raster_sources=0,raster_images=0)
    old=root.parent/'qwen38-bench20-base-vs-v2'/'eval'
    base_contract=json.loads((old/'contract.json').read_text())
    assert read('contract')['tools']==base_contract['tools']
    assert read('contract')['system'].startswith(base_contract['system'])
    assert digest(old/'benchmark-20.json')==digest(e/'benchmark-20.json')
    assert json.loads((old/'protocol.json').read_text())['cases']==cases
    assert read('grid-audit')['grid_leaks']==0
    proof={}
    for key,case in cases.items():
        assert digest(root/'papers'/(key+'.pdf'))==case['pdf_sha256']
        if key not in report['cases']:continue
        item=read('paired-audit/'+key) if complete else read('phase1')['records'][key]
        valid=True
        for ix,arm in enumerate(protocol['arms']):
            label=['Base','V2'][ix]
            data=report['cases'][key][label]
            valid &= data['valid_pptx']
            trial=e/'normal'/key/arm
            trace=trial/'trajectory.jsonl'
            assert item['trajectory_hashes'][ix]==digest(trace)
            events=[json.loads(s) for s in trace.read_text().splitlines()]
            assert events[0]['initial_files']==['paper.pdf'] and events[-1]['event']=='end'
            assert not any(v['event']=='api_error' for v in events)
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
        if not complete:continue
        assert valid==(key in judge['pairs'])
        if not valid:continue
        votes=judge['pairs'][key]['assessments']
        assert votes[0]['order']==votes[1]['order'][::-1]
        images=[]
        for i,call in enumerate(votes,1):
            img=e/'judge-raw'/f'{key}-{i}.png'
            assert digest(img)==call['image_sha256']
            assert call['scores']==read(f'judge-raw/{key}-{i}')['scores']
            with Image.open(img) as im:images.append(im.convert('RGB'))
        for x in (0,1304):
            y=1304-x
            assert not ImageChops.difference(images[0].crop((x,60,x+1280,780)),images[1].crop((y,60,y+1280,780))).getbbox()
        counts['swapped_pairs']+=1
    assert counts['trials']==(40 if complete else 10)
    if complete:assert counts['swapped_pairs']==judge['eligible_pairs']
    assert counts['replays']==read('grid-audit')['independent_pixel_matches']
    for part in (1,2) if complete else ():
        with Image.open(e/f'cover-comparison-part{part}.png') as board:
            assert board.size==(2830,7772)
            board.verify()
    if not complete:
        with Image.open(e/'cover-comparison-phase1.png') as board:
            assert board.size==(2830,3942)
            board.verify()
    counts['input_files_matched']=len(cases)
    print(counts)
    (e/'verification.json').write_text(json.dumps(dict(counts=counts,embedded_raster_source=proof),indent=2))

if __name__=='__main__':verify()
