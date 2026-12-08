"""Summarize the finished paired observations and their remaining failure modes."""
import json
from pathlib import Path
E=Path(__file__).resolve().parents[1]/'eval'
summary=json.loads((E/'summary.json').read_text())
lines=['# Step 78 防复读与思考对照', '', '四篇论文、两种搜索模式，每篇每臂各一次。历史参考来自已归档的 V2 结果，新运行使用同一 checkpoint、系统提示、六个工具和论文指令。每次开始只有 paper.pdf。两种新条件均屏蔽 FutureWarning 并启用防复读护栏，仅切换 enable_thinking。两者均限制 18 轮、36 次工具调用、每轮最多 6144 个输出 token、总计最多 32768 个输出 token。思考与最终回答共用预算。', '', '有效文件须通过 OfficeCLI 校验并含可编辑文字。自主交付还要求模型最后明确交付文件。复查要求终稿像素对应的预览经 read_image 读取，之后模型至少再回答一轮。搜索次数分别列出尝试数与实际执行数。裁图合规率以可观测裁图操作为分母。', '']
labels={'v2-step78':'原版','v2-step78-guard':'护栏','v2-step78-guard-think':'护栏＋思考'}
def why(v):
 if v['delivered']:return '已明确交付'
 if v['stop']=='length' or v['stop'].startswith('reasoning_only'):return '单轮输出到达上限' if 'length' in v['stop'] else '仅返回思考并停止'
 if v['stop']=='budget':return '耗尽总调用或输出预算'
 if v['valid_pptx']:return '已有有效文件，结束时未明确交付'
 if v['guard_triggers']>=3:return '触发护栏 '+str(v['guard_triggers'])+' 次后仍未交付'
 if v['max_identical_attempts']>=3:return f"相同 {v['most_repeated_tool']} 调用提交 {v['max_identical_attempts']} 次，未产生成品"
 if v['search_attempts']>2:return f"尝试搜索 {v['search_attempts']} 次，未产生成品"
 return '结束时无有效成品，末次工具为 '+str(v['last_tool'])
for mode,group in summary.items():
 ref=group['cases']['v2-step78']
 lines+=['## '+('正常搜索' if mode=='normal' else '差搜索压力'),'','| 条件 | 有效文件 | 自主交付 | 复查 | 平均轮次 | 搜索尝试 / 执行 | 护栏次数 | 看整页后裁图 | 未接地 URL 事件 | 平均输出 token |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for m,a in group['aggregate'].items():
  lines.append(f"| {labels[m]} | {a['valid_pptx']}/4 | {a['explicit_deliveries']}/4 | {a['final_preview_reviews']}/4 | {a['mean_turns']:.2f} | {a['search_attempts']} / {a['executed_searches']} | {a['guard_triggers']} | {a['confirmed_crops']}/{a['crops']} | {a['ungrounded_url_events']} | {a['mean_completion_tokens']:.0f} |")
 lines+=['','| 论文 | 条件 | 自主交付 | 轮数（较原版） | 搜索尝试 / 执行 | 护栏 | 结束情况 |','|---|---|---|---:|---:|---:|---|']
 for k in ref:
  for m,ds in group['cases'].items():
   v=ds[k];delta=v['turns']-ref[k]['turns']
   lines.append(f"| {k} | {labels[m]} | {'是' if v['delivered'] else '否'} | {v['turns']}（{delta:+d}） | {v['search_attempts']} / {v['executed_searches']} | {v['guard_triggers']} | {why(v)} |")
 lines+=['',f'[预览对照](cover-comparison-guard-{mode}.png)','']
lines+=['## 解释范围','','历史 V2 到护栏臂同时改变了警告输出与重复调用处理，正常搜索也有运行日期差异。两个新臂之间的差异可描述为本次固定预算下启用思考的配对观察，四篇单种子结果不足以估计总体成功率或性能上限。']
(E/'comparison.md').write_text('\n'.join(lines)+'\n')
