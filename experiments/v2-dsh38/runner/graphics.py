from pathlib import Path
from PIL import Image,ImageOps,ImageDraw,ImageFont
import io
E=Path(__file__).resolve().parents[1]/'eval';H=E.parents[1]/'qwen38-v4-slide1/eval'
N='v2-dsh38'
labels={'base':'Base','v2-step78':'V2 Step 78   /   6t','v4-slide1':'V4 Slide 1','v2-dsh38':'V2-DSH38   /   38t'}
def font(sz,b=False):return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if b else '')+'.ttf',sz)
def thumb(im,file,x,y,w,h):
 if file and Path(file).is_file():
  with Image.open(file) as pic:im.paste(ImageOps.pad(pic.convert('RGB'),(w,h),color='white'),(x,y))
 else:
  dr=ImageDraw.Draw(im);dr.rectangle([x,y,x+w-1,y+h-1],fill='#e1e7ee');dr.text((x+w//2,y+h//2),'No page',font=font(22),fill='#718193',anchor='mm')
def covers(rows):
 out=[]
 for part in range(2):
  w=1024;h=576;gap=24;row=h+72
  board=Image.new('RGB',(4*w+gap*5,138+row*10),'#eaf0f5');d=ImageDraw.Draw(board)
  d.rectangle((0,0,board.width,116),fill='#0e2439')
  for i,(a,title) in enumerate(labels.items()):
   x=gap+i*(w+gap)
   d.text((x,17),title,font=font(38,True),fill='#72e7d0' if a==N else 'white')
   d.text((x,72),f'BENCH 20    /    FROZEN 38 TOOLS    /    {part*10+1:02d} - {10*(part+1):02d}',font=font(21),fill='#b9c9d6')
   for j,k in enumerate(list(rows)[part*10:part*10+10]):
    y=130+j*row;v=rows[k][a];status='Delivered' if v['delivered'] else 'File only' if v['valid_pptx'] else 'No valid file'
    d.text((x,y+5),f'{j+part*10+1:02d}   {k}',font=font(27,True),fill='#112d44')
    d.text((x+w,y+8),f"{status}    /    {v['turns']} turns    /    {v['completion_tokens']:,} tokens",font=font(24),anchor='ra',fill='#116c60' if v['delivered'] else '#a03d28')
    thumb(board,v.get('preview'),x,y+46,w,h)
  file=E/f'cover-comparison-part{part+1}.jpg'
  for q in (94,92,90,88,85,82,78,74,70):
   raw=io.BytesIO();board.save(raw,format='JPEG',quality=q,subsampling=0,optimize=True)
   if raw.tell()<4_000_000:break
  assert raw.tell()<4_000_000
  file.write_bytes(raw.getvalue());out.append(dict(name=file.name,dimensions=board.size,bytes=file.stat().st_size,quality=q))
  with Image.open(file) as pic:pic.verify()
 return out
def decks(rows):
 w=544;h=306;gap=12;span=2*w+gap*3;cap=100
 board=Image.new('RGB',(span*3,cap+3*(3*(h+32)+98)),'#e8eef4');d=ImageDraw.Draw(board)
 d.rectangle((0,0,board.width,cap-1),fill='#0e2439')
 for i,a in enumerate(list(labels)[1:]):
  x=i*span+gap
  d.text((x,26),labels[a],font=font(36,True),fill='#72e7d0' if a==N else 'white')
  for j,(k,items) in enumerate(rows.items()):
   v=items[a];y=cap+j*(3*(h+32)+98)
   status='Delivered' if v['delivered'] else 'Complete' if v['complete'] else 'Incomplete'
   d.text((x,y+22),k,font=font(31,True),fill='#153149')
   d.text((x+span-2*gap,y+25),f"{status}    /    {v['slide_count']} pages    /    {v['turns']} turns",font=font(25),anchor='ra',fill='#146a60' if v['complete'] else '#a33d26')
   for n in range(6):
    tx=x+(n%2)*(w+gap);ty=y+74+(n//2)*(h+32)
    thumb(board,v['pages'][n]['replay'] if n<len(v['pages']) else None,tx,ty,w,h)
    d.text((tx,ty+h+3),f'PAGE  {n+1:02d}',font=font(16),fill='#415f78')
 file=E/'deck-comparison-v2dsh38.png';board.save(file)
 with Image.open(file) as pic:pic.verify()
 return dict(name=file.name,dimensions=board.size,bytes=file.stat().st_size)
