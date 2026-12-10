import base64, io, json, os, sys, zlib
from PIL import Image
def emit(kind,**kw):
    print('@@OBS@@'+json.dumps(dict(kind=kind,cwd=os.getcwd(),**kw)),file=sys.stderr,flush=True)
old=Image.Image.crop
def crop(im,box=None):
    result=old(im,box)
    thumb=im.convert('L').resize((64,80),Image.Resampling.LANCZOS)
    fp=base64.b64encode(zlib.compress(thumb.tobytes())).decode()
    emit('PIL.crop',file=str(getattr(im,'filename','')),size=im.size,box=list(box) if box is not None else None,source_fingerprint_64x80=fp)
    result._task_cropped=True
    return result
Image.Image.crop=crop
try:
    import pymupdf
    original=pymupdf.Page.get_pixmap
    def render(page,*args,**kwargs):
        pix=original(page,*args,**kwargs);clip=kwargs.get('clip');pix._evalpage=(page.number+1,str(page.parent.name),list(clip) if clip is not None else None)
        if clip is None:emit('pdf.render',page=page.number+1,pdf=str(page.parent.name))
        if clip is not None:emit('pdf.clip',page=page.number+1,pdf=str(page.parent.name),clip=list(clip))
        return pix
    save=pymupdf.Pixmap.save
    def save_pix(pix,file,*args,**kwargs):
        result=save(pix,file,*args,**kwargs)
        if hasattr(pix,'_evalpage'):emit('pdf.save',file=str(file),page=pix._evalpage[0],pdf=pix._evalpage[1],clip=pix._evalpage[2])
        return result
    pymupdf.Page.get_pixmap=render;pymupdf.Pixmap.save=save_pix
except ImportError: pass
if 'pymupdf' in globals():
    import atexit
    pages={}
    old_text=pymupdf.Page.get_text
    def get_text(page,*args,**kwargs):
        result=old_text(page,*args,**kwargs)
        key=(str(page.parent.name),len(page.parent))
        pages.setdefault(key,set()).add(page.number+1)
        if len(pages[key])==key[1]:emit('pdf.full_text',file=key[0],total=key[1])
        return result
    pymupdf.Page.get_text=get_text
    @atexit.register
    def report_text():
        for (name,total),seen in pages.items():
            emit('pdf.text',file=name,total=total,pages=sorted(seen))

old_pil_save=Image.Image.save
def save_image(im,fp,*args,**kwargs):
    value=old_pil_save(im,fp,*args,**kwargs)
    if getattr(im,'_task_cropped',False) and isinstance(fp,(str,os.PathLike)):
        emit('crop.save',file=str(fp))
    return value
Image.Image.save=save_image

# Both libraries use the task-scoped broker; the sandbox permits no other outbound socket.
if os.environ.get('TASK_WEB_BROKER'):
    from urllib.parse import quote,urlsplit
    import urllib.request,requests
    broker=os.environ['TASK_WEB_BROKER']
    def broker_url(url):
        if url.startswith(broker+'?url='):
            return url
        return broker+'?url='+quote(url,safe='')
    old_open=urllib.request.OpenerDirector.open
    def open_url(self,request,*args,**kwargs):
        url=request if isinstance(request,str) else request.full_url
        if urlsplit(url).scheme in ('https','http'):
            method='GET' if isinstance(request,str) else request.get_method()
            if method not in ('GET','HEAD'):raise ValueError('Only GET and HEAD are supported')
            request=urllib.request.Request(broker_url(url),method=method)
        return old_open(self,request,*args,**kwargs)
    urllib.request.OpenerDirector.open=open_url
    old_send=requests.adapters.HTTPAdapter.send
    def send(self,request,*args,**kwargs):
        if request.method not in ('GET','HEAD'):raise ValueError('Only GET and HEAD are supported')
        original=request.url
        request.url=broker_url(original)
        try:
            response=old_send(self,request,*args,**kwargs)
            response.url=original
            return response
        finally:
            request.url=original
    requests.adapters.HTTPAdapter.send=send
