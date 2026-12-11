from pathlib import Path
import hashlib,json,math,collections
from PIL import Image,ImageDraw,ImageOps,ImageFont
from judge_v4 import sign
from score_v4 import read,dump,sha,E,P,O
R=E.parent
def boards(cases,n,old):
 w=960;h=540;gap=20
 def font(size,b=False):return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if b else '')+'.ttf',size)
 for start in range(0,len(cases),n):
  ks=list(cases)[start:start+n];sheet=Image.new('RGB',(3*w+4*gap,100+len(ks)*(h+76)),'#ebeff4');d=ImageDraw.Draw(sheet)
  for i,lab in enumerate(['Base','V2 Step 78','V4 Slide 1']):
   x=gap+i*(w+gap)
   d.text((x,22),lab+('   /   historical' if old and i<2 else '   /   v1-frozen'),fill='#0b3246',font=font(37,True))
   for j,k in enumerate(ks):
    y=87+j*(h+76)
    r=old['cases'][k][['Base','V2'][i]] if old and i<2 else cases[k][['base','v2-step78','v4-slide1'][i]]
    status='Delivered' if r['delivered'] else 'Valid only' if r['valid_pptx'] else 'No valid file'
    d.text((x,y),k+'    /    '+status+f"    /    {r['turns']} turns",font=font(27),fill='#135e60' if r['delivered'] else '#99412b')
    if r.get('preview') and Path(r['preview']).is_file():
     with Image.open(r['preview']) as im:sheet.paste(ImageOps.pad(im.convert('RGB'),(w,h)),(x,y+41))
    else:d.rectangle((x,y+41,x+w,y+41+h),fill='#dfe5eb')
  sheet.save(E/('cover-comparison-v4-partA.png' if old else 'cover-comparison-v4-part'+str(start//n+1)+'.png'))
def check():
 rel=read(E/'resource-release.json');assert rel['job_released'] and rel['tunnel_closed']
 a=read(E/'partA.json');passed=a['gate']['passed'];info=read(E/'result.json');length=read(E/'length-audit.json')
 s=dict(training={k:info[k] for k in ('hardware','gpu_peak_MiB','selection','epochs','checkpoints','samples','images','max_tokens','modules')},resource_release=rel,partA=a,partB=None,blind=None,partC=None)
 old=read(E.parents[1]/'qwen38-dsh38-strict-multislide/eval/stage1-summary.json')
 boards(a['cases'],5,old)
 rows=[v for item in a['cases'].values() for v in item.values()]
 sel=info['selection'][0]
 lines=['# V4-Slide1 训练与对照评测','',f"共 355 篇训练论文，精品 50 篇各出现两次，每轮 405 条。模板最大 {length['max']:,} token，P99 为 {length['p99']:,}，P95 为 {length['p95']:,}，上限 {length['max_length']:,}，无截断。", '',f"{len(info['hardware']['gpu_names'])} 卡 NF4 QLoRA 共 102 步。采用第 {sel['step']} 步权重，末步损失 {sel['last_step_loss']:.4f}，最近五步均值 {sel['trailing_five_loss']:.4f}。峰值显存 {max(info['gpu_peak_MiB'].values()):,} MiB。", '', '[训练曲线](training-loss.png) · [长度明细](length-audit.json) · [资源记录](resource-release.json)','',
 '## A · 五篇快速门禁','','历史严格版与冻结版的两项 PPT 工具定义存在差异，历史行仅用于对照。','',
 '| 模型 | 有效 | 交付 | 终稿复查 | 署名忠实 | 首渲错误 | 平均轮次 | 平均输出 token |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for key in ['Base','V2']:
  t=old['aggregate'][key];lines.append(f"| {key}（历史） | {t['valid_pptx']}/5 | {t['explicit_deliveries']}/5 | {t['final_preview_reviews']}/5 | {t['faithful']}/5 | {t['first_errors']} | {t['mean_turns']:.1f} | {t['mean_completion_tokens']:.0f} |")
 def row(k,t):
  n=t['n'];return f"| {k} | {t['valid']}/{n} | {t['delivered']}/{n} | {t['reviewed']}/{n} | {t['faithful']}/{n} | {t['first_errors']} | {t['mean_turns']:.1f} | {t['mean_tokens']:.0f} |"
 lines.extend([row('V4',a['aggregate']['v4-slide1']),'','[五篇封面对照](cover-comparison-v4-partA.png)',''])
 def failures(data):
  for k,arms in data.items():
   for arm,r in arms.items():
    if r['delivered']:continue
    err=' '.join(r['office_errors'][-1]['error'].split())[:250] if r['office_errors'] else ''
    lines.append(f"- {k} · {arm}，{r['turns']} 轮，{r['failure']}，终止原因为 {r['stop']}。{err}")
 if not passed:
  lines+=['**未通过门禁，已停止。** 未运行 20 篇全量对照、双盲评审或多页回归，无法判断审美和多页增益。','','未通过的检查为 '+', '.join(k for k,v in a['gate']['checks'].items() if not v)+'。','']
  failures(a['cases'])
 else:
  b=read(E/'partB.json');c=read(E/'partC.json');judge=read(E/'blind-judge.json')
  s.update(partB=b,partC=c,blind={k:{x:v for x,v in d.items() if x!='pairs'} for k,d in judge['comparisons'].items()})
  for k,r in a['cases'].items():assert b['cases'][k]['v4-slide1']['trajectory_sha256']==r['v4-slide1']['trajectory_sha256']
  rows=[v for item in b['cases'].values() for v in item.values()]
  boards(b['cases'],10,None)
  lines+=['## B · 全部 20 篇','','三臂均使用冻结合同与相同输入。V4 复用五篇门禁原始试次。','','| 模型 | 有效 | 交付 | 终稿复查 | 署名忠实 | 首渲错误 | 平均轮次 | 平均输出 token |','|---|---:|---:|---:|---:|---:|---:|---:|']
  for k,t in b['aggregate'].items():lines.append(row(k,t))
  lines+=['','[前十篇对照](cover-comparison-v4-part1.png) · [后十篇对照](cover-comparison-v4-part2.png)','','| 模型 | 开放 | 原图 | 图与标 | 极简 | 深 / 浅底 | 透明素材嵌入 |','|---|---:|---:|---:|---:|---:|---:|']
  for k,t in b['aggregate'].items():
   lines.append('| '+k+' | '+' | '.join(str(b['strata'][g][k]['delivered'])+'/'+str(b['strata'][g][k]['n']) for g in ['open','figure','logo','text'])+f" | {t['dark']} / {t['light']} | {t['transparent_assets']} |")
  lines+=['','深浅按幻灯片背景色分类。透明素材用 fetch-asset 的文件哈希、PPTX 嵌入数据及透明通道核对，来源是否为官网另查原轨迹。','','### 换位双盲审美','','独立 Qwen3.5 35B-A3B 对有效封面配对盲评，温度为 0。两种顺序均胜才算胜，换位分歧归平。显式交付使用配对精确 McNemar 检验，审美使用排除平局的双侧符号检验。','']
  s['paired_delivery']={}
  for arm,q in s['blind'].items():
   w=sum(t['v4-slide1']['delivered'] and not t[arm]['delivered'] for t in b['cases'].values());l=sum(t[arm]['delivered'] and not t['v4-slide1']['delivered'] for t in b['cases'].values())
   s['paired_delivery'][arm]=dict(v4_only=w,other_only=l,p=sign(w,l))
   v=q['counts']['overall'];lines.append(f"- 对 {arm} 有 {q['eligible_pairs']} 对有效封面。V4 胜 / 平 / 负为 {v['v4-slide1']} / {v['Tie']} / {v[arm]}，审美 p={v['sign_p']:.4f}。仅 V4 交付 {w} 篇，仅对照臂交付 {l} 篇，交付 p={sign(w,l):.4f}。")
  lines+=['','单次运行、实时搜索和单一评审模型均可能引入波动。对照限于这批论文，不能据此断言不存在退化。','','### 未交付试次','']
  failures(b['cases'])
  lines+=['','## C · 多页回归','','[多页逐页对照](deck-comparison-v4.png)','','| 模型 | 成稿 | 交付 | 页数 | 每页几何告警 | 峰值上下文 |','|---|---:|---:|---:|---:|---:|']
  for k,t in [('V2 历史',c['historical']['v2-step78-deck-dsh38']),*c['aggregate'].items()]:
   lines.append(f"| {k} | {t['complete']}/3 | {t['delivered']}/3 | {t['pages']} | {t['issues_per_page']} | {t['peak_context']} |")
 decks=[x for v in s['partC']['cases'].values() for x in v.values()] if passed else []
 pages=[p for v in decks for p in v['pages']]
 media=[m for r in rows+decks for m in r['media']]
 proof=dict(single_trials=len(rows),cover_replays=sum(r['grid_audit']['independent_replay_pixel_equal']==True for r in rows),deck_trials=len(decks),deck_pages=len(pages),deck_replays=sum(p['replay_pixel_match']==True for p in pages),grid_leaks=sum(bool(m.get('grid_leak')) for m in media),media_items=len(media),unmatched_rasters=sum(not m.get('non_raster') and not m.get('source') for m in media),ungrounded_executions=sum(len(v['url_audit']['violations']) for v in rows+decks),ungrounded_blocked=sum(v['url_audit']['denied'] for v in rows+decks),all_products_replayed=all(r['grid_audit']['independent_replay_pixel_equal'] for r in rows if r['valid_pptx']) and all(p['replay_pixel_match'] for p in pages))
 s['verification']=proof
 dump(E/'grid-audit.json',dict(**proof,items=[v['grid_audit'] for v in rows+decks]));dump(E/'verification.json',proof)
 lines+=['','## 产物核验','',f"独立回放与终稿一致的单页文件 {proof['cover_replays']} 份、多页截图 {proof['deck_replays']}/{len(pages)} 页。网格泄漏 {proof['grid_leaks']}，无依据网址拦截 {proof['ungrounded_blocked']}，实际违规请求 {proof['ungrounded_executions']}。未匹配原图的位图 {proof['unmatched_rasters']} 张。",'','[汇总与逐项记录](summary.json) · [核验记录](verification.json)']
 dump(E/'summary.json',s);(E/'comparison.md').write_text('\n'.join(lines)+'\n');print(proof)
if __name__=='__main__':check()
