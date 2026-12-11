import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path

from PIL import Image,ImageChops
from controls import sha

def visual_hash(im):
    return (im.size,sha(im.convert('RGB').tobytes()))

def verify(folder,events):
    grids=set()
    count=pages=previews=0
    for e in events:
        if e['event']!='tool' or e['name']!='read_image' or not e.get('snapshot'):
            continue
        s=e['snapshot']
        raw=(folder/s['clean_observation']).read_bytes()
        assert sha(raw)==s['file_sha256']
        path=folder/s['observation'];assert sha(path.read_bytes())==path.stem
        with Image.open(io.BytesIO(raw)) as image:
            plain=image.convert('RGB')
            plain.thumbnail((1400,1400))
        with Image.open(path) as obs:
            changed=ImageChops.difference(plain,obs.convert('RGB')).getbbox() is not None
            assert bool(s['grid'])==changed
            if changed:
                assert s['page'] and not Path(s['path']).name.endswith('_preview.png')
                grids.add(visual_hash(obs))
        count+=1;pages+=bool(s['grid'])
        if Path(s['path']).name.endswith('_preview.png'):
            assert not s['grid'];previews+=1
    pptx=folder/'cover.pptx';png=folder/'cover_preview.png'
    pixels=None;media=0
    if png.exists():
        assert pptx.is_file()
        target=folder/'observations'/'audit-independent-preview.png'
        subprocess.run([str(Path.home()/'.dsh/bin/officecli'),'view',str(pptx),'screenshot','-o',str(target)],capture_output=True,check=True,timeout=100)
        with Image.open(png) as left,Image.open(target) as right:
            pixels=visual_hash(left)==visual_hash(right)
            assert pixels and visual_hash(left) not in grids
        with zipfile.ZipFile(pptx) as z:
            for n in z.namelist():
                if not n.startswith('ppt/media/'):continue
                data=z.read(n)
                try:im=Image.open(io.BytesIO(data))
                except OSError:continue
                with im:
                    assert visual_hash(im) not in grids;media+=1
    return dict(image_reads=count,grid_observations=pages,clean_preview_reads=previews,ppt_raster_media_checked=media,independent_replay_pixel_equal=pixels,grid_leaks=0)
