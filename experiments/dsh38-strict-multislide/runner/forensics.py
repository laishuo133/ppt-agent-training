from pathlib import Path
import json
for f in sorted(Path('eval/decks').glob('*/*/trajectory.jsonl')):
 r=list(map(json.loads,f.read_text().splitlines()));ts=[e for e in r if e['event']=='tool'];ss=[e for e in r if e['event']=='assistant']
 print(*f.parts[2:4],r[-1]['stop'], 'length',[(x['step'],x['usage']['completion_tokens'],x['usage']['prompt_tokens'])for x in ss if x['finish']=='length'])
 print('office',[(x['step'],x['name'].split('__')[-1][:1],(x.get('args') or {}).get('slide_index'),x['result'].get('slide_count')) for x in ts if 'officecli' in x['name']])
 print('review',[(x['step'],x['args']['file_path']) for x in ts if x['name']=='read_image' and 'deck' in x['args'].get('file_path','')])
 print('errors',[(x['step'],str(x['result']['error'])[-150:]) for x in ts if x['result'].get('error')])
 print('extra reads',set(x['args'].get('file_path') for x in ts if x['name']=='read'))
