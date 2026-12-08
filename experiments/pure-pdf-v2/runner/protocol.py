import hashlib
import json
import random
import re
import subprocess
import unicodedata
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]
REPO = Path.home() / "AI/ppt-sft-traces"
COMMIT = "ff8d2f55ee13c86f2cb2dc07276698f308b77db2"
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def norm(title):
    return "".join(c for c in unicodedata.normalize("NFKD", title).casefold() if c.isalnum())
def write(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False))
def main():
    file = REPO / "dataset/train-pure-pdf-v2.jsonl"
    ref = subprocess.check_output(["git","-C",str(REPO),"show",f"{COMMIT}:dataset/train-pure-pdf-v2.jsonl"])
    assert ref == file.read_bytes()
    rows = [json.loads(line) for line in ref.splitlines()]
    assert len(rows) == 305
    ms = rows[0]["messages"][0]
    assert len(ms["content"]) == 223 and all(r["messages"][0]==ms and r["tools"]==rows[0]["tools"] for r in rows)
    assert len(rows[0]["tools"]) == 6
    old=json.loads((REPO/"real-001-030/papers.json").read_text())
    train={d["id"]:(d["title"],d["sha256"]) for d in old}
    for c in json.loads((REPO/"pure-pdf-abc/reports/case-index.json").read_text()):
        k=c["id"]; train[k]=(c["title"],sha(REPO/"pure-pdf-abc/cases"/k/"paper.pdf"))
    for c in json.loads((REPO/"pure-pdf-resilience-40/reports/overlap.json").read_text())["selected"]:
        k=c["id"]; train[k]=(c["title"],sha(REPO/"pure-pdf-resilience-40/cases"/k/"paper.pdf"))
    ids=[r["images"][0].split("/")[2] for r in rows]
    assert len(train)==len(set(ids))==305 and set(train)==set(ids)
    for d in old:
        assert sha(REPO.parent/"192篇会议论文原版PDF"/d["pdf_name"])==d["sha256"]
    cases={}
    titles={"mobilenet":"MobileNetV2: Inverted Residuals and Linear Bottlenecks","subword":"Neural Machine Translation of Rare Words with Subword Units","fpn":"Feature Pyramid Networks for Object Detection","maskrcnn":"Mask R-CNN"}
    for k,t in titles.items():
        p=OUT.parent/"qwen38-stage2/papers"/(k+".pdf")
        page=subprocess.check_output(["pdftotext","-layout","-f","1","-l","1",str(p),"-"],text=True)
        assert norm(t) in norm(page),k
        sig=sha(p)
        assert not any(norm(t)==norm(tt) or sig==h for tt,h in train.values())
        prompt="请根据 paper.pdf 做一页英文论文封面，保留完整题名、作者与机构，放一张最能说明方法的核心图，交付可编辑的 cover.pptx。"
        if k=="maskrcnn":prompt="请根据 paper.pdf 做一页英文报告封面，保留题名、作者与机构，放一张核心示意图，如能核实会议或机构标识也请合理排入，交付 cover.pptx。"
        if k=="subword":prompt="请根据 paper.pdf 做一页适合组会展示的英文封面，交付可编辑的 cover.pptx。"
        cases[k]=dict(title=t,pdf_sha256=sig,prompt=prompt,title_matches=[],sha256_matches=[])
    write("eval/contract.json",dict(system=ms["content"],tools=rows[0]["tools"]))
    write("eval/protocol.json",dict(source_commit=COMMIT,corpus_sha256=sha(file),training_papers_checked=len(train),cases=cases,seed=42,temperature=.2,presence_penalty=.2,enable_thinking=False,max_turns=18,max_calls=36,max_tokens_per_turn=6144,max_completion_tokens=32768,arm_rule="Use trailing five logged losses. Prefer eligible 39/60 when 39 is within 0.03 of 0.18, else eligible 60/78, else rank all saved checkpoints by membership in [0.16,0.26] and distance to 0.21. If fewer than two qualify, take nearest available and flag it. For stress select by validated explicit deliveries, visually reviewed method figures, then fewer turns; use checkpoint loss distance for ties."))
    images={p:sha(REPO/p) for row in rows for p in row["images"]}
    write("runner/input-hashes.json",dict(commit=COMMIT,train_sha256=sha(file),images=images))
if __name__=="__main__":
    main()
