#!/usr/bin/env python3
"""Generate an editable paper cover and its model-reviewed OfficeCLI preview.

The served winner is selected in eval-final/winner.json. Set COVER_BASE_URL
to an OpenAI-compatible vLLM /v1 endpoint, COVER_API_KEY or COVER_API_KEY_FILE
for authentication, and OFFICECLI_BIN / OFFICECLI_MCP_ROOT for the renderer.
For the running gpu1 service, reopen a closed local tunnel with:
  ssh -N -L 127.0.0.1:18785:gpu1:18785 lss@10.15.89.244
The cluster service is available for the lifetime of its Slurm allocation.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_ENDPOINT = "http://127.0.0.1:18785/v1"

def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("cover.pptx"))
    parser.add_argument("--fetch-web", action="store_true", help="Retrieve optional conference and institution marks")
    parser.add_argument("--model", help="vLLM served model name or registered adapter path")
    parser.add_argument("--work-dir", type=Path, help="Keep prepared assets, observations and the full trajectory here")
    args = parser.parse_args()
    venv = Path.home()/".local/share/qwen38-cover/venv"
    if venv.is_dir() and Path(sys.prefix) != venv and not os.getenv("COVER_USE_CURRENT_PYTHON"):
        python = str(venv/"bin/python")
        os.execv(python, [python, str(Path(__file__).resolve()), *sys.argv[1:]])
    import requests
    from stage1_prepare import prepare
    sys.path.insert(0, str(ROOT/"runner"))
    from evaluate import trial, server
    if not args.pdf.is_file():
        parser.error("PDF file does not exist")
    output = args.output.resolve()
    if output.suffix.lower() != ".pptx":
        parser.error("output must have the .pptx extension")
    preview = output.with_name(output.stem+"_preview.png")
    if output.exists() or preview.exists():
        parser.error("Output exists. Choose a new output name for this run.")
    if args.work_dir and args.work_dir.exists() and any(args.work_dir.iterdir()):
        parser.error("--work-dir must be empty or new")
    if not args.model:
        selection = ROOT/"eval-final/winner.json"
        if not selection.is_file():
            parser.error("Use --model until the winner is selected.")
        model = json.loads(selection.read_text())["winner_served_name"]
    else:
        model = args.model
    endpoint = os.getenv("COVER_BASE_URL",DEFAULT_ENDPOINT).rstrip("/")
    key = os.getenv("COVER_API_KEY","")
    keyfile = os.getenv("COVER_API_KEY_FILE")
    if not keyfile and endpoint == DEFAULT_ENDPOINT:
        keyfile = str(Path.home()/".config/qwen38-cover/api-key")
    if not key and keyfile:
        key = Path(keyfile).expanduser().read_text().strip()
    session = requests.Session()
    session.trust_env = False
    if key:session.headers["Authorization"] = "Bearer "+key
    try:
        res = session.get(endpoint+"/models",timeout=8)
        res.raise_for_status()
        models = {m["id"]:m for m in res.json()["data"]}
    except (requests.RequestException, ValueError, KeyError) as exc:
        parser.exit(2, f"Cannot reach vLLM at {endpoint}. Check the service and SSH tunnel. {exc}\n")
    if model not in models:
        model = next((name for name, m in models.items() if m.get("root")==model), model)
    if model not in models:
        parser.error(f"Unknown model. Loaded models: {', '.join(models)}")
    if not shutil.which(server.OFFICECLI):
        parser.error("Cannot find OfficeCLI. Set OFFICECLI_BIN.")
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.work_dir:
        work = args.work_dir.resolve()
        work.mkdir(parents=True,exist_ok=True)
    else:
        work = Path(tempfile.mkdtemp(prefix="qwen38-cover-"))
    print(f"Workspace: {work}",file=sys.stderr,flush=True)
    prepared, run = work/"prepared", work/"run"
    prepare(args.pdf,prepared,fetch_web=args.fetch_web)
    trial("cover",model,source=prepared,destination=run,endpoint=endpoint,api_key=key)
    deck, png = run/"cover.pptx", run/"cover_preview.png"
    if not deck.is_file() or not png.is_file():
        parser.exit(1,f"No complete output within the model budget. See {run/'trajectory.jsonl'}\n")
    digest = hashlib.sha256(png.read_bytes()).hexdigest()
    events = [json.loads(line) for line in (run/"trajectory.jsonl").read_text().splitlines()]
    # A read_image on turn 12 may queue pixels that the model never receives.
    last_assistant = max(i for i,e in enumerate(events) if e["event"]=="assistant")
    reviewed_images = (image for e in events[:last_assistant] if e["event"]=="image_input" for image in e["images"])
    if not any(image.get("path")=="cover_preview.png" and image.get("file_sha256")==digest for image in reviewed_images):
        parser.exit(1,f"The model did not inspect this final preview. See {run/'trajectory.jsonl'}\n")
    validation = subprocess.run([server.OFFICECLI,"validate",str(deck),"--json"],capture_output=True,text=True)
    if validation.returncode or not json.loads(validation.stdout).get("success"):
        parser.exit(1,f"OfficeCLI validation failed. Inspect {deck}\n")
    # Stage both files on the destination volume and use no-clobber links. If
    # another caller wins the same output name, roll back this run's first link.
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        a,b = Path(staging)/"slide",Path(staging)/"preview"
        shutil.copyfile(deck,a)
        shutil.copyfile(png,b)
        os.link(a,output)
        try:
            os.link(b,preview)
        except OSError:
            if os.path.samefile(a,output):output.unlink()
            raise
    print(output)
    print(preview)
    if not args.work_dir:
        shutil.rmtree(work)

if __name__=="__main__":
    main()
