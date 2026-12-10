from verify_results import read,e
import json
s=read('summary')
a=s['aggregate']
ds=s['cases']
names=['Base','V2']
lines=['## 五篇汇总','','| 指标 | Base | V2 Step 78 |','|---|---:|---:|']
for k,title in [('valid_pptx','有效 PPTX'),('explicit_deliveries','显式自主交付'),('final_preview_reviews','终稿复查'),('faithful','题名、作者全序、机构齐全'),('reference_deliveries','6 工具历史交付'),('deliveries_after_18','第 19–24 轮才交付'),('mean_turns','平均轮次'),('mean_completion_tokens','每试次平均输出 token'),('total_calls','总工具调用'),('extra_tool_count','非核心工具调用'),('invalid_calls','外层 Schema 未通过'),('office_calls','渲染及修改调用'),('office_error_count','渲染及修改错误返回'),('fetch_asset_success','fetch-asset 成功'),('fetch_asset_embedded','原样嵌入 PNG'),('ungrounded_url_blocks','未接地 URL 拦截'),('ungrounded_url_executions','未接地 URL 执行'),('reference_prompt_tokens_per_turn','历史每轮平均输入 token'),('prompt_tokens_per_turn','本次每轮平均输入 token'),('prompt_tokens_per_turn_delta','每轮平均输入变化'),('schema_only_delta','同消息工具定义增量'),('peak_prompt_tokens','最高单轮输入 token'),('context_errors','上下文超限请求'),('length_stops','单轮输出截断')]:
    vals=[a[m][k] for m in names]
    if k in ['valid_pptx','explicit_deliveries','final_preview_reviews','faithful','reference_deliveries']:
        vals=[str(x)+'/5' for x in vals]
    lines.append('| '+title+' | '+' | '.join(f'{v:,.1f}' if isinstance(v,float) else str(v) for v in vals)+' |')
lines+=['','## 逐篇配对','','“文件、交付、复查、忠实”按顺序列出四个独立判据。输入变化按本试次各轮平均输入减去同论文同臂的历史均值。每条论文标识链接到原始轨迹。','','| 论文 | 臂 | 文件 / 交付 / 复查 / 忠实 | 轮次 | 平均输入 | 输入变化 | 非核心次数与名称 | OfficeCLI 错误 / 调用 | 资源转换 / 嵌入 |','|---|---|---|---:|---:|---:|---|---:|---:|']
for k,row in ds.items():
    for label,v in row.items():
        outcomes=' / '.join('是' if v[t] else '否' for t in ['valid_pptx','delivered','reviewed','faithful'])
        extras='、'.join(f'{n} × {cnt}' for n,cnt in v['extra_tool_names'].items()) or '0'
        path=v['trajectory'].split('/eval/')[-1]
        lines.append(f"| [{k}]({path}) | {label} | {outcomes} | {v['turns']} | {v['mean_prompt_tokens']:,.0f} | {v['mean_prompt_delta']:+,.0f} | {extras} | {v['office_error_count']} / {v['office_calls']} | {v['fetch_asset_success']} / {v['fetch_asset_embedded']} |")
(e/'comparison.md').write_text('\n'.join(lines)+'\n')
