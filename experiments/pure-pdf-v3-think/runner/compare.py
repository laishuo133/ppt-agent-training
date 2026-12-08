"""Generate the per-mode metrics and comparison with the frozen V2 reference."""
import json
from collections import Counter
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont,ImageOps
from evaluate import E,O,P,MODE,contract
from metrics import rows
from report import diagnose

REF=E.parents[1]/'qwen38-pure-pdf-v2/eval'
GUARD_REF=E.parents[1]/'qwen38-v2-guard-ablation/eval'
ARMS=['v2-step78','v2-step78-guard-think',*json.loads((E.parent/'arms.json').read_text())]
def dump(file,data):
    file.write_text(json.dumps(data,ensure_ascii=False,indent=2))

def summarize(key,arm):
    if arm in ARMS[:2]:
        return json.loads((GUARD_REF/'summary.json').read_text())[MODE]['cases'][arm][key]
    reference=False
    folder=(REF if reference else E)/MODE/key/arm
    metrics=json.loads((REF/'summary.json').read_text())[MODE][arm][key] if reference else diagnose(key,arm)
    events=rows(folder)
    assert events[0]['initial_files']==['paper.pdf'] and events[-1]['event']=='end'
    assert events[0]['tools']==contract['tools'] and events[0]['messages'][0]['content']==contract['system']
    assert events[0]['messages'][1]['content']==P['cases'][key]['prompt']
    assert events[0]['pdf_sha256']==P['cases'][key]['pdf_sha256']
    assert events[-1]['tool_calls']<=36 and metrics['turns']<=18 and events[-1]['completion_tokens']<=32768
    assert not any(z['event']=='api_error' for z in events)
    tools=[z for z in events if z['event']=='tool']
    blocks=[z for z in tools if z.get('guard_triggered')]
    searches=[z for z in tools if z['name']=='web_search']
    real_searches=[z for z in searches if not z.get('guard_triggered') and z['schema_valid']]
    if MODE=='stress':assert all('No relevant results found.' in z['reply'] for z in real_searches)
    for z in blocks:assert not z['snapshot'] and z['result']=={'blocked':True} and z['preview_before']==z['preview_after']
    crop=metrics['crop_events']
    counts=Counter((z['name'],json.dumps(z['args'],sort_keys=True)) for z in tools)
    most=counts.most_common(1)
    ungrounded=metrics['ungrounded_urls']+metrics['previously_unseen_urls_in_search_queries']
    reasons=[z for z in events if z['event']=='assistant' and (z['message'].get('reasoning_content') or z['message'].get('reasoning'))]
    blocked={z['call'] for z in blocks}
    return dict(ungrounded_url_executions=sum(item['call'] not in blocked for item in ungrounded),ungrounded_url_blocked_attempts=sum(item['call'] in blocked for item in ungrounded),full_caption_scan_before_page_render=metrics.get('caption_scan_before_page_render'),valid_pptx=metrics['valid_files'],delivered=metrics['valid_autonomous_delivery'],reviewed=metrics['final_preview_reviewed'],turns=metrics['turns'],stop=metrics['stop'],search_attempts=len(searches),executed_searches=len(real_searches),guard_triggers=len(blocks),guard_by_tool=dict(Counter(z['name'] for z in blocks)),guard_review_signal_before_actual_read=sum(z['reply'].startswith('Duplicate identical call blocked (no visual change)') and not any(t['call']<z['call'] and t['name']=='read_image' and t.get('snapshot') and t['snapshot']['file_sha256']==z['preview_before'] for t in tools) for z in blocks),crop_confirmed=sum(bool(x['confirmed_before_crop']) for x in crop),crop_total=len(crop),all_crops_after_same_page_view=metrics['all_crops_after_same_page_view'],zero_ungrounded_urls=metrics['zero_ungrounded_urls'],ungrounded_urls=ungrounded,reasoning_turns=len(reasons),completion_tokens=metrics['completion_tokens'],tool_counts=metrics['tool_counts'],most_repeated_tool=most[0][0][0] if most else None,max_identical_attempts=most[0][1] if most else 0,last_tool=tools[-1]['name'] if tools else None,trajectory=str(folder/'trajectory.jsonl'),preview=str(folder/'cover_preview.png') if (folder/'cover_preview.png').exists() else None,content_audit=metrics['content_audit'])

def aggregate(ds):
    tot=lambda k:sum(v[k] for v in ds.values())
    return dict(trials=len(ds),valid_pptx=tot('valid_pptx'),explicit_deliveries=tot('delivered'),final_preview_reviews=tot('reviewed'),mean_turns=tot('turns')/len(ds),search_attempts=tot('search_attempts'),executed_searches=tot('executed_searches'),guard_triggers=tot('guard_triggers'),confirmed_crops=tot('crop_confirmed'),crops=tot('crop_total'),crop_compliance=tot('crop_confirmed')/tot('crop_total') if tot('crop_total') else None,ungrounded_url_events=sum(len(v['ungrounded_urls']) for v in ds.values()),zero_ungrounded_urls=all(v['zero_ungrounded_urls'] for v in ds.values()),mean_completion_tokens=tot('completion_tokens')/len(ds))

def main():
    cases={arm:{key:summarize(key,arm) for key in P['cases']} for arm in ARMS}
    dump(O/'summary.json',dict(cases=cases,aggregate={a:aggregate(ds) for a,ds in cases.items()}))
    board=Image.new('RGB',(4470,2550),'#edf0f2');d=ImageDraw.Draw(board)
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',32)
    for col,arm in enumerate(ARMS):
        x=200+1062*col;d.text((x+520,50),arm+(' (reference)' if col<2 else ''),anchor='mm',font=font,fill='#243640')
        for row,key in enumerate(P['cases']):
            y=100+607*row
            if col==0:d.text((16,y+292),key,anchor='lm',font=font,fill='#243640')
            v=cases[arm][key]
            if v['preview']:
                with Image.open(v['preview']) as im:board.paste(ImageOps.pad(im.convert('RGB'),(1040,585),color='white'),(x,y))
            else:
                d.rectangle((x,y,x+1040,y+585),fill='white');d.text((x+520,y+292),'No preview produced',anchor='mm',font=font,fill='#596873')
    board.save(E/f'cover-comparison-v3-{MODE}.png')
if __name__=='__main__':main()
