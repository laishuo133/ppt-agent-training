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
    judge=read('blind-judge')
    assert read('grid-audit')['grid_leaks']==0
    proof={}
    for key,case in cases.items():
        assert digest(root/'papers'/(key+'.pdf'))==case['pdf_sha256']
        item=read('paired-audit/'+key)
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
    assert counts['trials']==40 and counts['swapped_pairs']==judge['eligible_pairs']
    assert counts['replays']==read('grid-audit')['independent_pixel_matches']
    for part in (1,2):
        with Image.open(e/f'cover-comparison-bench20-part{part}.png') as board:
            assert board.size==(2830,7772)
            board.verify()
    print(counts)
    (e/'verification.json').write_text(json.dumps(dict(counts=counts,embedded_raster_source=proof),indent=2))
if __name__=='__main__':verify()

def annotate():
    verification=read('verification')
    grid=read('grid-audit')
    grid['source_verification']=verification
    assert grid['ppt_raster_media_checked']==verification['counts']['verified_raster_sources']
    (e/'grid-audit.json').write_text(json.dumps(grid,indent=2,ensure_ascii=False))
    summary=read('summary')
    efficiency={}
    for field in ('turns','completion_tokens'):
        delta=[row['V2'][field]-row['Base'][field] for row in summary['cases'].values()]
        efficiency[field]=dict(v2_lower=sum(v<0 for v in delta),equal=delta.count(0),base_lower=sum(v>0 for v in delta))
    summary['descriptive_efficiency']=efficiency
    summary['verification']=verification['counts']
    (e/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
    report=e/'comparison.md'
    text=report.read_text().split('\n## 轨迹复核')[0]
    text=text.replace('模型和工具预算在两臂相同；新增的两个提醒各自单列。','两臂使用相同的模型调用预算和工具预算。表中单列两种提醒的触发次数。')
    report.write_text(text+'''
## 轨迹复核

V2 多交付的两篇是 Subword 和 MIRAGE。Base 在这两篇上都生成了有效文件，最后一轮分别用于重裁与重新渲染。全部 10 次未交付都到达了 18 轮上限，其中 6 次已有有效文件，另 4 次集中在图加标识任务，均未调用首次渲染。TopoCellGen 两臂都耗尽了轮次，Mask R-CNN 是这一组中双方唯一明确交付的论文。

按同篇配对，V2 在 13 篇用更少轮次，5 篇持平，2 篇更多。平均少用 3.05 轮，输出 token 减少约 20.7%。这两个均值包含轮次耗尽的试次。盲评中 Base 获胜更多，17 对中的 11 对打平。单一评审模型和少量非平局样本限制了审美结论。

裁图沿用 Route B 的全操作口径，包括局部截取、重复裁切和标识裁切。只有能匹配到更早整页观察的操作才记合规。V2 在 FPN 上的 11 次裁切均未匹配到先前的整页观察，占该臂 12 次未确认操作中的 11 次。单篇密集重裁会放大对操作级比例的影响。

两次换位的 17 对输入均按左右区域逐像素核对。34 张嵌入位图中，33 张直接匹配工作区文件。Subword 的 Base 在最后一轮覆盖了本地裁图，按第 15 轮记录的坐标从无网格整页重裁后，与嵌入图片逐像素一致。25 次传输错误均在原轮次恢复，各轨迹的响应轮号连续，输出 token 与逐轮用量之和相符。[核验明细](verification.json)
''')
if __name__=='__main__':annotate()
