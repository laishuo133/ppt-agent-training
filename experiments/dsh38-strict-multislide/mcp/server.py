"""Minimal 2-tool generic OfficeCLI MCP server (`render_slide` & `patch_commands`)."""
from __future__ import annotations

import copy
import fcntl
import json
import shutil
import tempfile
import os
import re
import subprocess
from pathlib import Path
from typing import Annotated, Any, Literal
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter, model_validator, validate_call

from PIL import Image, ImageDraw, ImageFont, ImageOps

try:
    from mcp.server.mcpserver import MCPServer as _MCPServerClass
except ImportError:  # Fallback for mcp 1.x
    from mcp.server.fastmcp import FastMCP as _MCPServerClass

OFFICECLI = os.environ.get("OFFICECLI_BIN", str(Path.home() / ".dsh/bin/officecli"))
CANVAS_W, CANVAS_H = 960.0, 540.0

_FONT_FILES = {
    ("Arial", False): "/System/Library/Fonts/Supplemental/Arial.ttf",
    ("Arial", True): "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
}

mcp = _MCPServerClass(
    "officecli_ppt",
    instructions=(
        "Generic OfficeCLI PPTX builder & geometric checker. "
        "Use `render_slide` to build a presentation from an officecli batch JSON array and inspect geometric issues; "
        "use `patch_commands` to apply targeted property updates by element name and re-verify."
    ),
)


def _pt(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    m = re.match(r"^(-?\d+(?:\.\d+)?)\s*(emu|cm|mm|in|pt|px)?$", s, re.I)
    if not m:
        return default
    num = float(m.group(1))
    unit = (m.group(2) or "pt").lower()
    factors = {"emu": 1.0 / 12700.0, "cm": 72.0 / 2.54, "mm": 72.0 / 25.4, "in": 72.0, "px": 0.75, "pt": 1.0}
    return num * factors[unit]


def _text_width(text: str, size: float, bold: bool) -> float:
    path = _FONT_FILES[("Arial", bold)]
    font = ImageFont.truetype(path, size=max(10, int(size * 10)))
    return font.getlength(text) / 10.0


def _wrap_lines(text: str, size: float, bold: bool, box_w: float) -> list[str]:
    lines: list[str] = []
    cur = ""
    for word in text.split():
        trial = (cur + " " + word).strip()
        if _text_width(trial, size, bold) <= box_w * 0.95 or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def _expand_commands(commands: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expand inline shape `props.runs` and `@name` run parents into positional officecli paths."""
    expanded: list[dict[str, Any]] = []
    shape_idx = 0
    name_to_shape_idx: dict[str, int] = {}

    for orig in commands:
        cmd = copy.deepcopy(orig)
        ctype = cmd.get("type")
        if ctype == "shape":
            shape_idx += 1
            props = cmd.get("props")
            if isinstance(props, dict):
                sname = props.get("name")
                if isinstance(sname, str) and sname:
                    name_to_shape_idx[sname] = shape_idx
                inline_runs = props.pop("runs", None)
            else:
                inline_runs = None
            expanded.append(cmd)
            if isinstance(inline_runs, list):
                parent_path = f"{cmd['parent']}/shape[{shape_idx}]/paragraph[1]"
                for run_props in inline_runs:
                    if isinstance(run_props, dict):
                        expanded.append(
                            {
                                "command": "add",
                                "parent": parent_path,
                                "type": "run",
                                "props": run_props,
                            }
                        )
            continue

        if ctype == "run" and isinstance(cmd.get("parent"), str):
            parent = cmd["parent"]
            cmd["parent"] = re.sub(
                r"@([A-Za-z0-9_.\-]+)",
                lambda m: f"shape[{name_to_shape_idx[m.group(1)]}]" if m.group(1) in name_to_shape_idx else m.group(0),
                parent,
            )
        expanded.append(cmd)

    return expanded


def geometry_report(commands: list[dict[str, Any]], canvas=(CANVAS_W, CANVAS_H)) -> dict[str, Any]:
    """Check out-of-canvas bounds, text overflow, and element overlap."""
    commands = _expand_commands(commands)
    runs: dict[str, list[dict[str, Any]]] = {}
    for c in commands:
        if c.get("type") == "run" and "parent" in c:
            shape_path = c["parent"].split("/paragraph")[0]
            runs.setdefault(shape_path, []).append(c.get("props", {}))

    elems: list[dict[str, Any]] = []
    shape_idx = 0
    for c in commands:
        ctype = c.get("type")
        if ctype not in ("shape", "picture", "image"):
            continue
        p = c.get("props", {})
        x = _pt(p.get("x"), 0.0)
        y = _pt(p.get("y"), 0.0)
        w = _pt(p.get("width"), 100.0)
        h = _pt(p.get("height"), 30.0)
        elem_id = p.get("name") or f"{ctype}[{len(elems) + 1}]"
        e: dict[str, Any] = {"id": elem_id, "box": [x, y, w, h], "kind": ctype}

        if ctype == "shape":
            shape_idx += 1
            sid = f"{c['parent']}/shape[{shape_idx}]"
            text = p.get("text") or "".join(str(r.get("text", "")) for r in runs.get(sid, []))
            if text:
                size = _pt(p.get("size") or p.get("fontSize"), 18.0)
                bold = str(p.get("bold", "false")) == "true"
                wrap = str(p.get("wrap", "true")) == "true"
                lines = _wrap_lines(text, size, bold, w) if wrap else [text]
                ink_w = max((_text_width(ln, size, bold) for ln in lines), default=0)
                ink_h = len(lines) * size * 1.2
                ink_x = x + (w - ink_w) / 2.0 if p.get("align") == "center" else x
                e.update(lines=len(lines), ink=[ink_x, y, ink_w, ink_h])
                if not p.get("name"):
                    e["id"] = f"text({text[:18]})"
                e["overflow_x"] = round(ink_w - w, 1) if not wrap and ink_w > w * 1.02 else 0.0
                e["overflow_y"] = round(ink_h - h, 1) if ink_h > h + 2.0 else 0.0

        elems.append(e)

    issues: list[dict[str, Any]] = []
    for e in elems:
        x, y, w, h = e.get("ink", e["box"])
        if x < -1 or y < -1 or x + w > canvas[0] + 1 or y + h > canvas[1] + 1:
            issues.append({"type": "out_of_canvas", "id": e["id"]})
        if e.get("overflow_y"):
            issues.append({
                "type": "text_overflow",
                "id": e["id"],
                "lines": e["lines"],
                "by": f"{e['overflow_y']}pt",
                "box_h": f"{round(e['box'][3], 1)}pt",
            })
        if e.get("overflow_x"):
            issues.append({"type": "text_overflow", "id": e["id"], "by": f"{e['overflow_x']}pt(horizontal)"})

    tol = 4.0
    for i, a in enumerate(elems):
        # Textless shapes earlier in z-order act as backing cards/panels/badges for later elements.
        if a["kind"] == "shape" and "ink" not in a:
            continue
        for b in elems[i + 1:]:
            if b["kind"] == "shape" and "ink" not in b and b["box"][2] >= 940 and b["box"][3] >= 520:
                continue
            ax, ay, aw, ah = a.get("ink", a["box"])
            bx, by, bw, bh = b.get("ink", b["box"])
            ox = min(ax + aw, bx + bw) - max(ax, bx)
            oy = min(ay + ah, by + bh) - max(ay, by)
            if ox > tol and oy > tol:
                issues.append({"type": "overlap", "a": a["id"], "b": b["id"], "area": f"{round(ox)}x{round(oy)}pt"})

    return {"ok": not issues, "issues": issues, "elements": len(elems)}


def _resolve_paths(output_path: str, workspace_dir: str) -> tuple[Path, Path]:
    p = Path(output_path)
    if p.is_absolute():
        out_pptx = p.resolve()
        cwd = out_pptx.parent
    else:
        cwd = Path(workspace_dir).resolve()
        out_pptx = (cwd / p).resolve()
    out_pptx.parent.mkdir(parents=True, exist_ok=True)
    return out_pptx, cwd



Pt = Annotated[str, StringConstraints(pattern=r"^-?(?:\d+(?:\.\d+)?|\.\d+)pt$")]
Name = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z][a-zA-Z0-9_-]*$")]
SlidePath = Annotated[str, StringConstraints(pattern=r"^/slide\[[1-9]\d*\]$")]
PageNumber = Annotated[int, Field(ge=1, strict=True)]

class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

class Canvas(Strict):
    slideWidth: Pt
    slideHeight: Pt

class SetCanvas(Strict):
    command: Literal["set"]
    path: Literal["/"]
    props: Canvas

class SlideProps(Strict):
    background: str = Field(default=None, description="Page color, e.g. #FFFFFF.")

class AddSlide(Strict):
    command: Literal["add"]
    parent: Literal["/"]
    type: Literal["slide"]
    props: SlideProps

class Run(Strict):
    text: str
    font: str = None
    color: str = None
    bold: str = None
    italic: str = None
    baseline: str = None
    underline: str = None
    strike: str = None
    size: Pt = None

class TextStyle(Strict):
    model_config = ConfigDict(json_schema_extra={"not": {"required": ["text", "runs"]}})
    text: str = None
    runs: Annotated[list[Run], Field(min_length=1)] = None
    font: str = None
    color: str = None
    bold: str = None
    italic: str = None
    geometry: str = None
    fill: str = None
    line: str = None
    wrap: str = None
    valign: str = None
    align: str = None
    opacity: str = None
    margin: str = None
    radius: str = None
    rotation: str = None
    size: Pt = None

    @model_validator(mode="after")
    def validate_text(self):
        if self.text is not None and self.runs is not None:
            raise ValueError("Specify one of text and runs.")
        return self

class Box(Strict):
    name: Name = Field(description="Unique element name on this slide.")
    x: Pt
    y: Pt
    width: Pt
    height: Pt

class Shape(Box, TextStyle):
    pass

class Picture(Box):
    src: str = Field(description="Existing image path relative to workspace_dir.")
    crop: str = None

class AddShape(Strict):
    command: Literal["add"]
    parent: SlidePath
    type: Literal["shape"]
    props: Shape

class AddPicture(Strict):
    command: Literal["add"]
    parent: SlidePath
    type: Literal["picture"]
    props: Picture

class Changes(TextStyle):
    model_config = ConfigDict(json_schema_extra={"not":{"required":["text","runs"]},"minProperties":1})
    x: Pt = None
    y: Pt = None
    width: Pt = None
    height: Pt = None
    src: str = None
    crop: str = None

    @model_validator(mode="after")
    def nonempty(self):
        if not self.model_fields_set:
            raise ValueError("Patch props must contain an update.")
        return self

class Update(Strict):
    name: Name
    props: Changes

Command = SetCanvas | AddSlide | AddShape | AddPicture
Commands = Annotated[list[Command], Field(min_length=2)]
Updates = Annotated[list[Update], Field(min_length=1)]

def partition(cmds):
    if cmds[0]["command"]!="set":
        raise ValueError("Begin with set at / and then add a slide at /.")
    pages=[]
    for c in cmds[1:]:
        if c.get("type")=="slide":
            pages.append([c])
        elif c.get("type") in ("shape","picture") and pages:
            idx=int(c["parent"][7:-1])
            if idx>len(pages):
                raise ValueError(f"Add slide {idx} before its elements.")
            pages[idx-1].append(c)
        else:
            raise ValueError("Expected add slide, shape or picture after setting the canvas.")
    if not pages:
        raise ValueError("At least one slide is required.")
    return {"canvas":cmds[0],"pages":pages}

def existing(out):
    manifest=out.with_suffix(".deck.json")
    if manifest.is_file():
        return json.loads(manifest.read_text())
    legacy=out.with_suffix(".commands.json")
    if legacy.is_file():
        return partition(json.loads(legacy.read_text()))
    if out.exists():
        raise ValueError("Existing PPTX has no saved command manifest.")
    return None

def overview(paths, target):
    cols=min(3,len(paths))
    size=(420,238)
    rows=(len(paths)+cols-1)//cols
    sheet=Image.new("RGB",(cols*440,rows*280),"#e8edf2")
    draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype(_FONT_FILES[("Arial",True)],17)
    for i,p in enumerate(paths):
        with Image.open(p) as im:
            thumb=ImageOps.contain(im.convert("RGB"),size)
        x=(i%cols)*440+10
        y=(i//cols)*280+8
        sheet.paste(thumb,(x+(420-thumb.width)//2,y))
        draw.text((x,y+241),f"Slide {i+1}",font=font,fill="#172a3d")
    sheet.save(target)

def build(out,cwd,deck,index):
    pages=deck["pages"]
    selected=index or 1
    size=deck["canvas"]["props"]
    canvas=(_pt(size["slideWidth"]),_pt(size["slideHeight"]))
    SetCanvas.model_validate(deck["canvas"])
    expanded=[deck["canvas"]]
    reports=[]
    for i,page in enumerate(pages,1):
        AddSlide.model_validate(page[0])
        for c in page[1:]:
            TypeAdapter(AddShape | AddPicture).validate_python(c)
            if c["parent"]!=f"/slide[{i}]":raise ValueError("Element parent and page disagree.")
        names=[c["props"]["name"] for c in page[1:]]
        if len(set(names))!=len(names):raise ValueError(f"Duplicate element name on slide {i}.")
        expanded.extend(_expand_commands(page))
        report=geometry_report(page,canvas)
        for issue in report["issues"]:issue["slide_index"]=i
        reports.append(report)
    def run(*argv):
        proc=subprocess.run([OFFICECLI,*map(str,argv)],cwd=cwd,capture_output=True,text=True,
                            env={**os.environ,"OFFICECLI_RESIDENT_FLUSH":"each"},timeout=120)
        if proc.returncode:
            raise ValueError((proc.stdout+"\n"+proc.stderr).strip()[:9000])
        return proc.stdout
    with tempfile.TemporaryDirectory(dir=out.parent) as td:
        tmp=Path(td)
        draft=tmp/out.name
        batch=tmp/(out.stem+".batch.json")
        # OfficeCLI resolves pictures relative to its document directory.
        payload=copy.deepcopy(expanded)
        for c in payload:
            if c.get("type")=="picture":c["props"]["src"]=str((cwd/c["props"]["src"]).resolve())
        batch.write_text(json.dumps(payload,ensure_ascii=False))
        run("create",draft,"--force","--locale","en-US")
        try:
            # Fresh OfficeCLI presentations have no slides in the installed build.
            # Other builds start with a single blank slide.
            import zipfile
            with zipfile.ZipFile(draft) as package:
                initial="ppt/slides/slide1.xml" in package.namelist()
            if initial:run("remove",draft,"/slide[1]")
            stdout=run("batch",draft,"--input",batch)
            if re.search(r"\b[1-9]\d* failed",stdout):raise ValueError(stdout[:9000])
        finally:run("close",draft)
        previews=[]
        for i in range(1,len(pages)+1):
            preview=tmp/f"{out.stem}_slide{i}.png"
            run("view",draft,"screenshot","--page",i,"-o",preview)
            with Image.open(preview) as im:im.verify()
            previews.append(preview)
        compat=tmp/(out.stem+"_preview.png")
        shutil.copyfile(previews[selected-1],compat)
        grid=tmp/(out.stem+"_overview.png")
        if len(pages)>1:overview(previews,grid)
        manifest=tmp/(out.stem+".deck.json")
        manifest.write_text(json.dumps(deck,ensure_ascii=False,indent=2))
        commands=tmp/(out.stem+".commands.json")
        commands.write_text(json.dumps(expanded,ensure_ascii=False,indent=2))
        files=[draft,manifest,commands,compat,*previews]
        if grid.exists():files.append(grid)
        for f in files:f.replace(out.parent/f.name)
        for f in out.parent.glob(out.stem+"_slide*.png"):
            if re.fullmatch(re.escape(out.stem)+r"_slide[1-9]\d*\.png",f.name) and f.name not in {p.name for p in previews}:f.unlink()
        if len(pages)==1:(out.parent/grid.name).unlink(missing_ok=True)
    issues=[v for r in reports for v in r["issues"]]
    return dict(ok=not issues,issues=issues,elements=sum(r["elements"] for r in reports),commands_failed=0,
                slide_count=len(pages),slide_index=index,output_path=str(out),commands_path=str(out.with_suffix(".commands.json")),
                preview_path=str(out.parent/(previews[selected-1].name if index else compat.name)),
                overview_path=str(out.parent/grid.name) if len(pages)>1 else None,page_reports=reports)

def transaction(output_path,workspace_dir,index,operation):
    out,cwd=_resolve_paths(output_path,workspace_dir)
    lock=os.open(out.parent,os.O_RDONLY)
    try:
        fcntl.flock(lock,fcntl.LOCK_EX)
        deck=operation(out)
        return build(out,cwd,deck,index)
    except (ValueError,OSError,subprocess.SubprocessError) as exc:
        return {"ok":False,"error":str(exc)}
    finally:os.close(lock)

@mcp.tool()
@validate_call
def render_slide(output_path: str, commands: Commands, workspace_dir: str=".", slide_index: PageNumber | None=None) -> dict[str,Any]:
    """Build editable PPTX. Start with set path / (slideWidth, slideHeight in pt), add slide under /, then named shapes/pictures under /slide[k]. Put coordinates, name and text OR runs in props. For slide_index=k supply one complete slide to append/replace; other slides persist. Inspect preview_path and overview_path."""
    cmds=[c.model_dump(exclude_none=True) for c in commands]
    def update(out):
        if slide_index is None:return partition(cmds)
        local=copy.deepcopy(cmds)
        for c in local:
            if c.get("type") in ("shape","picture"):
                if c["parent"] not in ("/slide[1]",f"/slide[{slide_index}]"):
                    raise ValueError("Element parent must identify the selected slide.")
                c["parent"]="/slide[1]"
        new=partition(local)
        if len(new["pages"])!=1:raise ValueError("Indexed calls accept one slide.")
        deck=existing(out) or {"canvas":new["canvas"],"pages":[]}
        if slide_index>len(deck["pages"])+1:raise ValueError("Append slides in order.")
        if deck["canvas"]!=new["canvas"]:raise ValueError("Deck dimensions must stay consistent.")
        page=new["pages"][0]
        for c in page[1:]:c["parent"]=f"/slide[{slide_index}]"
        deck["pages"][slide_index-1:slide_index]=[page]
        return deck
    return transaction(output_path,workspace_dir,slide_index,update)

@mcp.tool()
@validate_call
def patch_commands(output_path: str, updates: Updates, workspace_dir: str=".", slide_index: PageNumber | None=None) -> dict[str,Any]:
    """Merge props into named elements on slide_index (default first slide). Keep other slides intact. Use pt and text OR runs. Review the refreshed page and overview."""
    patched=[]
    def update(out):
        deck=existing(out)
        idx=slide_index or 1
        if not deck or idx>len(deck["pages"]):raise ValueError("Selected slide does not exist.")
        elements={c["props"]["name"]:c for c in deck["pages"][idx-1][1:]}
        for u in updates:
            if u.name not in elements:raise ValueError(f"Unknown element {u.name} on slide {idx}.")
            c=elements[u.name]
            changes=u.props.model_dump(exclude_none=True)
            for field,opposite in [("text","runs"),("runs","text")]:
                if field in changes:c["props"].pop(opposite,None)
            c["props"].update(changes)
            TypeAdapter(Command).validate_python(c)
            patched.append(u.name)
        return deck
    result=transaction(output_path,workspace_dir,slide_index,update)
    if "error" not in result:result["patched_names"]=patched
    return result

def publish_strict_inputs():
    # Keep each parameter self-contained for clients that serialize only properties.
    for name in ("render_slide","patch_commands"):
        tool=mcp._tool_manager.get_tool(name)
        schema=tool.parameters
        defs=schema.get("$defs",{})
        def inline(value):
            if isinstance(value,list):return [inline(v) for v in value]
            if not isinstance(value,dict):return value
            if "$ref" in value:return inline(defs[value["$ref"].rsplit("/",1)[-1]])
            return {k:inline(v) for k,v in value.items() if k not in ("$defs","title") and not (k=="default" and v is None)}
        tool.parameters=inline(schema)
        tool.parameters["additionalProperties"]=False
        if name=="render_slide":
            union=tool.parameters["properties"]["commands"]["items"]
            if "anyOf" in union:union["oneOf"]=union.pop("anyOf")

publish_strict_inputs()

if __name__=="__main__":
    mcp.run(transport="stdio")
