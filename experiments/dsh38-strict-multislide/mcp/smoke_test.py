"""Exercise the real stdio server. Pass the experiment's output directory."""
import argparse,asyncio,copy,hashlib,json,os,subprocess,sys,tempfile
from pathlib import Path
from PIL import Image,ImageChops
from mcp import ClientSession,StdioServerParameters
from mcp.client.stdio import stdio_client

def pixels(p):
    with Image.open(p) as im:
        return hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()

async def smoke(root):
    root.mkdir(parents=True,exist_ok=True)
    out=root/"mcp-smoke-files"
    out.mkdir(exist_ok=True)
    env=dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parents[1]),PYTHONDONTWRITEBYTECODE="1")
    runtime=os.environ.get("OFFICECLI_MCP_PYTHON","/Users/ldsmbp/.gemini/antigravity/scratch/ppt-studio-mcp/.venv/bin/python")
    params=StdioServerParameters(command=runtime,args=["-B","-m","officecli_ppt_mcp.server"],env=env)
    async with stdio_client(params) as (rx,tx), ClientSession(rx,tx) as session:
        await session.initialize()
        tools=(await session.list_tools()).tools
        assert {t.name for t in tools}=={"render_slide","patch_commands"}
        exported=[dict(type="function",function=dict(name="mcp__officecli_ppt__"+t.name,description=t.description,parameters=t.inputSchema)) for t in tools]
        (root/"tools-list.json").write_text(json.dumps(exported,indent=2))
        def commands(i):
            return [dict(command="set",path="/",props=dict(slideWidth="960pt",slideHeight="540pt")),dict(command="add",parent="/",type="slide",props=dict(background=["#ffffff","#deeedd","#e1e6ff","#fff0df","#eedfff"][i-1])),
                    dict(command="add",parent=f"/slide[{i}]",type="shape",props=dict(name="title",x="36pt",y="68pt",width="850pt",height="90pt",size="40pt",text=f"Academic paper, page {i}"))]
        async def call(n,**kw):
            r=await session.call_tool(n,dict(workspace_dir=str(out),**kw))
            if r.isError:return dict(error=r.content[0].text)
            return json.loads(r.content[0].text)
        bad={}
        for idx,tag in enumerate(["top_level_name","missing_path","text_and_runs","invalid_unit"]):
            c=commands(1)
            if idx==0:c[-1]["name"]="bad"
            if idx==1:del c[0]["path"]
            if idx==2:c[-1]["props"]["runs"]=[{"text":"ambiguous"}]
            if idx==3:c[-1]["props"]["width"]="3cm"
            r=await call("render_slide",output_path="invalid.pptx",commands=c)
            assert r.get("error") and not (out/"invalid.pptx").exists(),r
            bad[tag]=r["error"][:350]
        c=commands(1)
        d=await call("render_slide",output_path="single.pptx",commands=c)
        assert d["ok"] and Path(d["preview_path"]).name=="single_preview.png",d
        c[-1]["props"]["height"]="5pt"
        d=await call("render_slide",output_path="single.pptx",commands=c)
        assert any(x["type"]=="text_overflow" for x in d["issues"])
        d=await call("patch_commands",output_path="single.pptx",updates=[dict(name="title",props=dict(height="90pt"))])
        assert d["ok"],d
        one_shot=await call("render_slide",output_path="together.pptx",commands=commands(1)+commands(2)[1:])
        assert one_shot["ok"] and one_shot["slide_count"]==2,one_shot
        for i in range(1,6):
            d=await call("render_slide",output_path="deck.pptx",slide_index=i,commands=commands(i))
            assert d["ok"] and d["slide_count"]==i and Path(d["preview_path"]).is_file(),d
        paths=[out/f"deck_slide{i}.png" for i in range(1,6)]
        before=[pixels(p) for p in paths]
        assert len(set(before))==5
        c=commands(3)
        c[-1]["props"]["text"]="Replaced page three"
        d=await call("render_slide",output_path="deck.pptx",slide_index=3,commands=c)
        replaced=[pixels(p) for p in paths]
        assert [i+1 for i,(a,b) in enumerate(zip(before,replaced)) if a!=b]==[3]
        d=await call("patch_commands",output_path="deck.pptx",slide_index=3,updates=[dict(name="title",props=dict(runs=[dict(text="Patched third page",color="#aa5544")]))])
        after=[pixels(p) for p in paths]
        assert d["ok"] and [i+1 for i,(a,b) in enumerate(zip(replaced,after)) if a!=b]==[3],d
        pages=json.loads((out/"deck.deck.json").read_text())["pages"]
        assert "text" not in pages[2][1]["props"] and "runs" in pages[2][1]["props"]
        for i,p in enumerate(paths,1):
            target=out/f"replay{i}.png"
            subprocess.run([str(Path.home()/".dsh/bin/officecli"),"view",str(out/"deck.pptx"),"screenshot","--page",str(i),"-o",str(target)],check=True,capture_output=True)
            assert pixels(target)==pixels(p)
        assert Path(d["overview_path"]).stat().st_size>100
        report=dict(passed=True,tools=[t.name for t in tools],invalid_rejections=bad,single_compatible=True,overflow_detected_and_patched=True,one_shot_pages=2,pages=5,replaced_pages=[3],patched_pages=[3],independent_page_matches=5,page_pixel_hashes=after,overview=d["overview_path"],renderer="OfficeCLI screenshot --page k")
        (root/"mcp-smoke.json").write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2))
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    asyncio.run(smoke(parser.parse_args().output.resolve()))
