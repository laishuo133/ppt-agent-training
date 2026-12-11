import json,hashlib,collections,statistics,os,re
from pathlib import Path
from urllib.parse import urlsplit
from graphics import E,H,N,labels,covers,decks
from check_judging import audit,pair
from archive_audit import review,sha
from judge_v4 import save
def read(n,d=E):return json.loads((d/(n+'.json')).read_text())
def group(x):return {k:v for k,v in x.items() if k!='cases'}
def run():
 review()
 a=read('partA');b=read('partB');ref=read('partB',H);refd=read('partC',H);p=read('protocol')['cases'];j=read('blind-judge')
 assert len(a['cases'])==20 and len(b['cases'])==3
 singles={k:{**ref['cases'][k],**a['cases'][k]} for k in p}
 multi={k:{**refd['cases'][k],**v} for k,v in b['cases'].items()}
 stats={**ref['aggregate'],**a['aggregate']};statsd={**refd['aggregate'],**b['aggregate']}
 strata={k:{**ref['strata'][k],**z} for k,z in a['strata'].items()}
 marks={};failures=[];details=[];attested=0
 for arm in labels:
  marks[arm]=[];presented=[]
  for k,x in singles.items():
   tf=Path(x[arm]['trajectory'])
   ev=[json.loads(z) for z in tf.read_text().splitlines()]
   shows=[i for i,t in enumerate(ev) if t.get('name')=='present' and any(o['path'].endswith('cover.pptx') and (tf.parent/'cover.pptx').is_file() and o['size']==(tf.parent/'cover.pptx').stat().st_size for o in t['result'].get('presented',[]))]
   final_show=bool(shows) and not any(z.get('name','').startswith('mcp__officecli') and z.get('snapshot') for z in ev[shows[-1]+1:])
   if final_show:presented.append(k)
   x[arm]['present_final_file']=final_show
   for z in x[arm]['embedded_transparent_assets']:
    host=urlsplit(z['source']).hostname
    official=host in {'openaccess.thecvf.com','iccv.thecvf.com','iclr.cc','icml.cc','cvpr.thecvf.com','neurips.cc','thecvf.com','www.thecvf.com','aclweb.org','www.aclweb.org'}
    marks[arm].append(dict(paper=k,url=z['source'],sha256=z['sha256'],alpha=z['alpha'],official=official,requested=p[k]['kind']=='logo'))
  stats[arm]['present_final_file']=len(presented)
  stats[arm]['official_alpha_covers']=len(set(x['paper'] for x in marks[arm] if x['official']))
  stats[arm]['requested_alpha_covers']=len(set(x['paper'] for x in marks[arm] if x['official'] and x['requested']))
 for name,source in [('normal',singles),('decks',multi)]:
  for k,ds in source.items():
   d=E/name/k/N;r=ds[N];tr=d/'trajectory.jsonl';events=[json.loads(z) for z in tr.read_text().splitlines()]
   assert events[0]['model']==N and events[0]['initial_files']==['paper.pdf'] and events[-1]['event']=='end'
   isdeck=name=='decks';stem='deck' if isdeck else 'cover';art=d/(stem+'.pptx')
   config=read('deck-protocol' if isdeck else 'protocol')
   assert r['turns']<=config['max_turns'] and r['completion_tokens']<=config['max_completion_tokens'] and events[-1]['tool_calls']<=config['max_calls']
   assert sha(d/'work/paper.pdf')==config['cases'][k]['pdf_sha256']
   if not r['delivered']:
    failures.append(dict(kind=stem,id=k,turns=r['turns'],stop=r['stop'],crops=r.get('crop_total',r.get('crops')),present=sum(x.get('name')=='present' for x in events),final_mentions_file=any(stem+'.pptx' in (x['message'].get('content') or '') for x in [t for t in events if t['event']=='assistant'][-1:]),pages=r.get('slide_count',int(bool(r.get('valid_pptx')))),office_errors=len(r['office_errors'])))
   reviews=[z['replay_pixel_match'] for z in r['pages']] if isdeck else ([r['grid_audit']['independent_replay_pixel_equal']] if art.exists() else [])
   details.append(dict(kind=stem,id=k,trajectory_sha256=sha(tr),artifact=art.is_file(),sha256=sha(art) if art.is_file() else None,pages_replayed=len(reviews),exact=sum(x is True for x in reviews),grid=r['grid_audit'],media=r['media'],urls=r['url_audit'],transport_errors=sum(x['event']=='transport_error' for x in events)))
 media=[m for d in details for m in d['media']]
 auditinfo=dict(trials=len(details),single_trials=20,deck_trials=3,cover_files=sum(d['artifact'] and d['kind']=='cover' for d in details),deck_files=sum(d['artifact'] and d['kind']=='deck' for d in details),cover_replays=sum(d['exact'] for d in details if d['kind']=='cover'),deck_pages=statsd[N]['pages'],deck_replays=sum(d['exact'] for d in details if d['kind']=='deck'),grid_leaks=sum(d['grid']['grid_leaks'] for d in details)+sum(bool(m.get('grid_leak')) for m in media),media_items=len(media),unmatched_rasters=sum(not m.get('source') and not m.get('non_raster') for m in media),ungrounded_executions=sum(len(d['urls']['violations']) for d in details),ungrounded_blocked=sum(d['urls']['denied'] for d in details),transport_errors=sum(d['transport_errors'] for d in details))
 auditinfo['all_products_replayed']=auditinfo['cover_files']==auditinfo['cover_replays'] and auditinfo['deck_pages']==auditinfo['deck_replays'] and all(d['pages_replayed'] for d in details if d['artifact'])
 save(E/'verification.json',auditinfo);save(E/'grid-audit.json',dict(**auditinfo,items=details))
 checks=audit(j,singles)
 tests={a:{'full':pair(singles,p,a,True),'non_anchor':pair(singles,p,a,False)} for a in labels if a!=N}
 rr=read('resource-release');assert rr['job_released'] and rr['tunnel_closed']
 result=read('result');assert len(result['training_steps'])==78 and result['real_papers_consumed_per_epoch']==[305,305]
 assert read('model-smoke')['strict_render_valid']
 assert len(list((E/'normal').glob('*/*/trajectory.jsonl')))==20 and len(list((E/'decks').glob('*/*/trajectory.jsonl')))==3
 for section in (singles,multi):
  for cases in section.values():
   for arm,values in cases.items():values['origin']='new' if arm==N else 'archive'
 summary=dict(protocol=read('analysis-plan'),resource_release=rr,preflight={k:z for k,z in read('preflight').items() if k!='ordered_ids'},length={k:z for k,z in read('length-audit').items() if k!='samples'},training={k:z for k,z in result.items() if k not in ['training_steps','mask_samples']},strict_render_valid=True,partA=dict(aggregate=stats,cases=singles,strata=strata),partB=dict(aggregate=statsd,cases=multi,historical=refd['historical']),blind={a:group({k:z for k,z in val.items() if k!='pairs'}) for a,val in j['comparisons'].items()},historical_blind=read('summary',H)['blind'],pair_audit=checks,paired_delivery=tests,verification=auditinfo,logo_evidence=marks,failures=failures)
 summary['graphics']=covers(singles)+[decks(multi)]
 save(E/'summary.json',summary)
 from write_report import report
 report(summary,p)
 print('Verification',auditinfo,'\nMetrics',stats[N],statsd[N])
 assert auditinfo['all_products_replayed'] and not any(auditinfo[x] for x in ['grid_leaks','ungrounded_executions','unmatched_rasters'])
if __name__=='__main__':run()
