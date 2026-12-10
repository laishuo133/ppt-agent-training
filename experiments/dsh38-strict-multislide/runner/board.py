from PIL import Image,ImageOps,ImageDraw,ImageFont
from evaluate import P,E
keys=list(P['cases'])
names=['Base','V2']
def board(part,group,ds):
    width=2830;row_height=766
    b=Image.new('RGB',(width,112+row_height*len(group)),'#e7ebf1');d=ImageDraw.Draw(b)
    def font(sz,bold=False):return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf',sz)
    d.rectangle((0,0,width,90),fill='#14283e')
    d.text((24,45),'Strict DSH 38',font=font(31,True),fill='white',anchor='lm')
    for col,title in enumerate(['Base  /  38 tools','V2 Step 78  /  38 tools']):d.text((856+col*1300,45),title,font=font(39,True),fill='white',anchor='mm')
    for j,k in enumerate(group):
        info=P['cases'][k];y=106+j*row_height
        d.text((18,y+268),f"{keys.index(k)+1:02}",font=font(42,True),fill='#1a5162')
        d.text((18,y+335),k,font=font(24),fill='#1e324b')
        d.text((18,y+381),info['venue'],font=font(21,True),fill='#405265')
        d.text((18,y+417),str(info['year']),font=font(22),fill='#405265')
        for col,arm in enumerate(names):
            x=218+col*1300;v=ds[k][arm]
            if v['preview']:
                with Image.open(v['preview']) as im:b.paste(ImageOps.pad(im.convert('RGB'),(1280,720),color='white'),(x,y))
            else:
                d.rectangle((x,y,x+1279,y+719),fill='#f8fafb')
                d.text((x+640,y+360),'No preview produced',font=font(34),anchor='mm',fill='#52677c')
            label='Delivered' if v['delivered'] else ('Valid file only' if v['valid_pptx'] else 'No valid file')
            d.text((x+3,y+739),f"{label}   /   {v['turns']} turns",font=font(20,True),fill='#205d55' if v['delivered'] else '#804634',anchor='lm')
    b.save(E/'cover-comparison-stage1-strict38.png')
