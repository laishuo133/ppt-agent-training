from graphics import E,H,N,labels
import json,re
def report(s,p):
 title=dict(zip(labels,['Base','V2 Step 78（6t）','V4-Slide1','V2-DSH38（38t）']))
 a=s['partA'];b=s['partB'];fresh=a['aggregate'][N];deck=b['aggregate'][N];train=s['training'];ck=train['selection'][0];u=s['verification'];r=s['resource_release'];nums=s['length'];check=s['pair_audit']
 md=[];put=md.append
 put('# V2-DSH38 · 纯 PDF 单页与多页评测')
 put(f"**新权重生成 {fresh['valid']}/20 份有效文件，显式交付 {fresh['delivered']}/20，完成 {deck['complete']}/3 份多页。** 冻结合同下，原 V2 同组成绩为 19/20 和 2/3。")
 put('**保留原 V2 Step 78 作为单页显式交付基线。** 原生 38 工具训练消除了合同差异，本轮平均输出比原 V2 少 54.8%，轮次少 29.0%。严格交付率下降 20 个百分点，配对检验 p=0.2188。没有证据表明审美显著改善。多页成稿篇数相同，生成页数由 10 增至 16。三篇样本不足以证明零回退。')
 put('[前十篇](cover-comparison-part1.jpg) · [后十篇](cover-comparison-part2.jpg) · [多页对照](deck-comparison-v2dsh38.png) · [四方汇总](summary.json) · [预注册](analysis-plan.json)')
 put('## A · 同一批二十篇留出论文')
 put('每模型每篇一次。仅 V2-DSH38 新跑 20 个单页和 3 个多页任务。历史数据均来自 qwen38-v4-slide1，按实际 PDF 哈希、用户指令、系统提示、38 工具合同与推理参数核对，未重跑对照臂。每次初始仅有 paper.pdf。原生思考开启，温度与 presence penalty 均为 0.2，种子 42。单页预算 24 轮、48 次调用、32,768 输出 token，多页预算 42 轮、84 次调用、65,536 输出 token。每轮上限 8,192。除传输中断续传外不重试模型作答。')
 put('有效要求可编辑文件通过验证，显式交付还要求最后正文指明目标文件名。复查针对最终像素，内容忠实按完整标题、作者顺序和机构组核验。平均轮次与 token 包含失败试次。')
 def table(h,rows):
  z=['| '+' | '.join(h)+' |','|---|'+'---:|'*(len(h)-1)]
  z+=['| '+' | '.join(map(str,y))+' |' for y in rows];put('\n'.join(z))
 table(['模型','有效','显式交付','复查','内容忠实','首渲错误/尝试','平均轮次','平均输出 token','透明官方标','深底'],[[title[k],x['valid'],f"{x['delivered']}/20（{x['delivered']*5}%）",x['reviewed'],x['faithful'],f"{x['first_errors']}/{x['first_attempts']}",f"{x['mean_turns']:.2f}",f"{x['mean_tokens']:,.2f}",x['official_alpha_covers'],x['dark']] for k,x in a['aggregate'].items()])
 put('### 展示文件与末轮交付')
 table(['模型','成功展示终稿','末轮显式交付','仅展示，未显式交付'],[[title[m],z['present_final_file'],z['delivered'],sum(t[m]['present_final_file'] and not t[m]['delivered'] for t in a['cases'].values())] for m,z in a['aggregate'].items()])
 put('展示文件是事后补充指标。核对 present 返回的文件名、大小与之后有无再渲染。新权重漏写文件名的五篇为 mobilenet、subword、paper211、paper297、paper466，均已成功展示终稿。正式交付判据保持不变。')
 put('paper396 首渲给 baseline 传入了 superscript 字符串，OfficeCLI 要求数值。模型随后修复并交付。paper112 与 paper211 分别未在可编辑文字中检出 AI for Science Institute 和 Macau University of Science and Technology。')
 put('### 分层交付与标识')
 table(['模型','开放 8','原文图 6','图与标 4','文字 2','图与标实际嵌标'],[[title[k],*[a['strata'][t][k]['delivered'] for t in ('open','figure','logo','text')],a['aggregate'][k]['requested_alpha_covers']] for k in title])
 put('透明官方标按使用 fetch-asset 的记录、官网来源、PNG 透明通道和 PPTX 嵌入哈希交叉核对，按封面计数。文字降级仍可完成交付。深色依据全页背景色判定，局部色块单列在逐篇画面中。')
 put('### 显式交付的配对比较')
 table(['对照','仅新权重交付','仅对照交付','差值（百分点）','95% 自助区间（百分点）','精确 p','去锚点 16 篇（新 / 对照）'],[[title[k],x['full']['new_only'],x['full']['other_only'],f"{100*x['full']['delta']:+.0f}",' 至 '.join(f'{100*z:+.0f}' for z in x['full']['bootstrap_95']),f"{x['full']['p']:.4f}",f"{x['non_anchor']['new']} / {x['non_anchor']['other']}"] for k,x in s['paired_delivery'].items()])
 put('按论文做双侧精确 McNemar 检验，主对照为 V2 Step 78，其他比较作探索性参考。区间来自种子 42 的 20,000 次配对自助抽样。非显著结果不能证明两臂等效。训练内容与旧 V2 的 messages、images 逐条相同。选点和训练并行度、不同时间的实时搜索仍可能影响结果。')
 put('### 匿名换位评审')
 put('本地 Qwen3.5 35B-A3B（Q4_K_M）使用温度 0、种子 42。全部双方有效预览均入评，向模型隐藏来源。每对做两次独立、左右对调的评审，三维分数相加决定单次胜负。两次一致偏向同一方才记胜，分歧计平。下表统一从左侧模型视角给出胜 / 平 / 负。V4 两行沿用历史评审，无新权重与 V4 的直接审美比较。')
 def verdict(z,x,y):return f"{z[x]} / {z['Tie']} / {z[y]}"
 vv=[]
 for nm,group in [(N,'blind'),('v4-slide1','historical_blind')]:
  for k,it in s[group].items():
   z=it['counts'];vv.append([title[nm]+' vs '+title[k],it['eligible_pairs'],*[verdict(z[t],nm,k) for t in ('composition','figure','information','overall')],z['overall']['swapped_disagreements'],f"{z['overall']['sign_p']:.4f}"])
 table(['比较','配对','构图','图或排版','信息','综合','换位分歧','符号检验 p'],vv)
 pos=check['positions']
 put(f"本轮共 {check['reversed_pairs']} 对、{check['unique_requests']} 次独立请求。左侧胜 {pos.get('left',0)} 次，右侧胜 {pos.get('right',0)} 次，单次同分 {pos.get('tie',0)} 次。每次输入均从最终预览重建并核对哈希。符号检验排除平局，换位分歧不代表两张封面美学等价。[原始评分](blind-judge.json) · [换位检查](pair-audit.json)")
 put('### 二十篇逐项记录')
 put('单元格给出交付状态、轮次、输出 token。点击打开文件，未生成文件时打开轨迹。')
 def link(k,m,d):
  ref='' if m==N else '../../qwen38-v4-slide1/eval/'
  file='normal/'+k+'/'+m+'/'
  f=file+('cover.pptx' if (E/ref/file/'cover.pptx').exists() else 'trajectory.jsonl')
  state='交付' if d['delivered'] else '仅文件' if d['valid_pptx'] else '未成稿'
  return f"[{state} · {d['turns']} · {d['completion_tokens']:,}]({ref}{f})"
 table(['论文','指令',*title.values()],[[k,dict(figure='原图',logo='图与标',open='开放',text='文字')[p[k]['kind']],*[link(k,m,z[m]) for m in title]] for k,z in a['cases'].items()])
 put('## B · 多页回归')
 put('完整成稿要求 5–6 页，每页有可编辑内容，通过 OfficeCLI 验证和逐像素回放。历史 V2 的合同有差异，仅作背景参考。归档集没有同合同的 Base 多页试次。')
 ds={'历史 V2':b['historical']['v2-step78-deck-dsh38'],**{title[k]:x for k,x in b['aggregate'].items()}}
 table(['模型','完整成稿','显式交付','总页数','已复查页','总览复查','几何告警/页','上下文峰值'],[[k,f"{x['complete']}/3",f"{x['delivered']}/3",x['pages'],x['reviewed'],x['overview_reviewed'],x['issues_per_page'],f"{x['peak_context']:,}"] for k,x in ds.items()])
 table(['论文','V2 页数','V4 页数','新权重页数','新权重轮次','复查页','停止原因'],[[f"[{k}](decks/{k}/{N}/trajectory.jsonl)",x['v2-step78']['slide_count'],x['v4-slide1']['slide_count'],x[N]['slide_count'],x[N]['turns'],x[N]['final_page_reviews'],x[N]['stop']] for k,x in b['cases'].items()])
 put('**逐篇取证**')
 put('- [MobileNetV2，4 页](decks/mobilenet/v2-dsh38/deck.pptx) 共记录 21 次裁图，第 27 轮达到单轮输出上限，第 28 轮才开始渲染，最后一轮仍在修补第 4 页。\n- [FPN，6 页](decks/fpn/v2-dsh38/deck.pptx) 第 37 轮生成第 6 页，最后两轮先引用不存在的元素 cite，随后重渲参数不完整。保存下来的版本通过验证，未在预算内交付。\n- [TopoCellGen，6 页](decks/paper370/v2-dsh38/deck.pptx) 第 36 轮生成第 6 页，查看总览并于第 42 轮完成交付。')
 put('### 新权重未显式交付的试次')
 if s['failures']:table(['任务','轮次','页数','停止信号','裁图次数','PPT 工具错误','present 次数','末轮含文件名'],[[z['kind']+' · '+z['id'],z['turns'],z['pages'],z['stop'],z['crops'],z['office_errors'],z['present'],'是' if z['final_mentions_file'] else '否'] for z in s['failures']])
 else:put('全部试次均显式交付。')
 put('## 训练复现与资源')
 put(f"训练输入 SHA-256 为 `{s['preflight']['sha256']}`。305 条仅替换工具合同的 V2 样本与 549 张图片通过校验，和留出集按哈希、题名均零重叠。种子 42，每轮 305 篇各一次，不采入 Slide-1 新样本。实测 P95 为 {nums['p95']:,}、P99 为 {nums['p99']:,}、最大 {nums['max']:,}，上限 {nums['max_length']:,}，截断 {nums['truncated']} 条。")
 put(f"作业 {train['slurm_job']} 使用 {len(train['gpu_peak_MiB'])} 张 A40，ms-swift 4.6.1、NF4 QLoRA、BF16、rank 16、alpha 32、LLM 全线性层，冻结视觉编码器与对齐器，非重入检查点和 Liger，训练关闭思考。长序列按原精度暂存部分激活至 CPU。有效批量 8，学习率 3e-5，余弦调度，预热 5%。两轮共 78 步，逐卡峰值为 "+' / '.join(f'{v:,}' for k,v in sorted(train['gpu_peak_MiB'].items()))+' MiB。')
 table(['步数','当步 loss','最近 5 步均值'],[[x['step'],f"{x['last_step_loss']:.6f}",f"{x['mean_step_loss']:.6f}"] for x in train['checkpoints']])
 put(f"按预注册规则优先取 0.18–0.25 内最接近 0.215 的近五步均值，选定 **step {ck['step']}**，五步均值 {ck['trailing_five_loss']:.6f}。适配器 SHA-256 为 `{ck['sha256']}`。严格渲染冒烟通过。")
 put(f"实际通过冒烟的评测服务有 {sum(bool(v.get('ready')) for v in r['eval_jobs'])} 个 TP=2 副本。新生成的单页文件回放 {u['cover_replays']}/{u['cover_files']}，多页逐页回放 {u['deck_replays']}/{u['deck_pages']}。网格泄漏 {u['grid_leaks']}，未匹配原图的位图 {u['unmatched_rasters']}，未接地 URL 拦截 {u['ungrounded_blocked']}，违规执行 {u['ungrounded_executions']}。本实验 Slurm 作业已释放，SSH 转发已关闭。")
 put('训练权重保存在集群 `/home/lss/qwen38-v2-dsh38/run-nf4-lr3e5/checkpoint-78`。训练作业 8226 已结束。评测作业 8228、8229、8230 在 gpu1、gpu2 上使用 6 张 A40。6 次传输异常由原请求重连恢复。复核用户队列为空，19051 至 19053 均无监听。')
 put('[预检](preflight.json) · [长度](length-audit.json) · [训练曲线](training-loss.png) · [逐步 loss](result.json) · [显存 CSV](../logs/gpu-nf4-lr3e5.csv) · [归档核对](archive-audit.json) · [独立回放](verification.json) · [网格审计](grid-audit.json) · [资源回收](resource-release.json)')
 body='\n\n'.join(md)+'\n'
 for f in re.findall(r'\]\(([^)]+)\)',body):assert (E/f).exists(),f
 (E/'comparison.md').write_text(body)
