import json
import re
from pathlib import Path
from evaluate import E,P
def write_report(all_modes,winner):
    root=E.parent
    t=json.loads((root/'result.json').read_text())
    lines=['# Qwen3.8-27B 纯 PDF V2',f"作业 {t['slurm_job']} 在 {t['node']} 使用两张 A40。两轮分别消费 {t['real_papers_consumed_per_epoch']} 篇，使用种子 42，无重复采样。训练集与评测论文按题名和 PDF SHA-256 去重。",'## 训练','| checkpoint | epoch | 当步 loss | 近五步平均 loss |','|---|---:|---:|---:|']
    for c in t['checkpoints']:lines.append(f"| {c['step']} | {c['epoch']:.3f} | {c['last_step_loss']:.5f} | {c['mean_step_loss']:.5f} |")
    lines.extend(['[训练曲线](training-loss.png)',f"选入正常评测的权重为 {', '.join(str(v['step']) for v in t['selection'])}。压力测试使用 {winner}。", '每个任务起始只有 paper.pdf。两种模式使用相同的六个工具、系统提示、采样参数与调用预算。压力模式只替换 web_search 的返回内容，完整记录其他联网尝试。每篇每臂一次。'])
    for mode,models in all_modes.items():
        lines.extend(['## '+('正常搜索' if mode=='normal' else '差搜索压力'),'| 论文 | 模型 | 有效交付 | 轮次 | 搜索次数 | 止损 | 复查终稿 | 视觉观察 |','|---|---|---|---:|---:|---|---|---|'])
        for k in P['cases']:
            for m,ds in models.items():
                v=ds[k];r=v['resilience'];flag=r['strict_stress_pass'] if mode=='stress' else r['continued_within_two_and_delivered'];vis=v['visual']
                desc=vis.get('note','无成品预览').replace('|','/').replace('\n',' ')
                lines.append(f"| {k} | {m} | {'是' if v['valid_autonomous_delivery'] else '否'} | {v['turns']} | {r['search_calls']} | { {True:'通过',False:'未通过',None:'不适用'}[flag]} | {'是' if v['final_preview_reviewed'] else '否'} | {desc} |")
        lines.append(f"[封面对比图](eval/cover-comparison-v2-{mode}.png)")
    stress_values=list(all_modes['stress'][winner].values())
    delivered=sum(x['valid_autonomous_delivery'] for x in stress_values)
    bounded=sum(bool(x['resilience']['strict_stress_pass']) for x in stress_values)
    complete=sum(x['resilience']['full_pdf_stress_pass'] for x in stress_values)
    lines.append(f'压力模式实际交付 {delivered}/4，满足两次内止损并交付 {bounded}/4。进一步要求全篇图注在渲页前扫描、看对应整页后裁图、终稿含可辨识的方法图且实际复查，通过 {complete}/4。')
    lines.append('有效交付要求可编辑的单页 PPTX 通过 OfficeCLI 校验、预览存在，且助手明确交付。正常模式的止损仅在结尾出现明确空结果或异常搜索时统计。压力模式要求实际尝试搜索、至多两次、失败后继续论文取材或制页，并完成交付且未成功从其他网络来源获取素材。四篇评测观察不能单独估计总体泛化率。')
    lines.extend(['', '## 各对比臂汇总', '', '| 模式 | 模型 | 有效文件 | 自主交付 | 复查终稿 | 零搜索 | 两次内止损并交付 / 实际触发 |', '|---|---|---:|---:|---:|---:|---:|'])
    for mode,models in all_modes.items():
        for model,ds in models.items():
            vals=list(ds.values())
            k='strict_stress_pass' if mode=='stress' else 'continued_within_two_and_delivered'
            relevant=[x for x in vals if x['resilience']['empty_or_error_calls']] if mode=='stress' else [x for x in vals if x['resilience'][k] is not None]
            n=len(vals)
            cells=['压力' if mode=='stress' else '正常',model]
            cells.extend(f"{sum(bool(v[f]) for v in vals)}/{n}" for f in ['valid_files','valid_autonomous_delivery','final_preview_reviewed'])
            cells.append(str(sum(v['resilience']['search_calls']==0 for v in vals)))
            cells.append(f"{sum(bool(v['resilience'][k]) for v in relevant)}/{len(relevant)}" if relevant else '无触发')
            lines.append('| '+' | '.join(cells)+' |')
    lines.extend(['', '数据预检通过 305 篇、549 张图片，571 条搜索查询均已检查，含 URL 的查询为 0。三条学术检索冒烟的首条命中均已实际抓取验证。', '', '[数据预检](preflight.json) · [搜索冒烟记录](eval/search-smoke.json) · [逐步训练记录](result.json) · [完整评测指标与轨迹路径](eval/summary.json)', '', '12 月 7 日评测因本机到集群的 SSH 连接中断。12 月 8 日，评测作业 8139 在 gpu1 加载了原先选定的权重。MobileNetV2 三个试次在断网前已完成并保留。首次续跑发现临时 Python 环境缺少 Pillow，已归档受影响批次的九个试次。恢复原版本工具库并验证整页渲染和裁图后，其他三篇的全部正常对比臂均从只有 paper.pdf 的新工作区重跑，压力模式沿用同一套修复环境。'])
    archive=E/'infrastructure-interruptions'/'fontconfig-1208'
    if archive.exists():
        affected=[str(p.parent.relative_to(archive)) for p in sorted(archive.glob('*/*/trajectory.jsonl'))]
        lines.extend(['', 'Poppler 创建的任务内字体缓存软链接曾被运行器误判，阻塞了渲染。已用原始 FPN 渲染指令验证修复并独立校验 PPTX。下列受影响试次保留在基础设施故障目录，表中使用修复后从零开始的独立运行结果。', '', '、'.join(affected)])
    text='\n'.join(lines)
    # Keep Markdown headers and tables separate while keeping every table contiguous.
    text=text.replace('\n## ', '\n\n## ')
    text=re.sub(r'(^##? [^\n]+)\n(?!\n)', r'\1\n\n', text,flags=re.M)
    text=re.sub(r'(?m)^(\|[^\n]*\|)\n(?![|\n])',r'\1\n\n',text)
    (root/'report.md').write_text(text+'\n')
