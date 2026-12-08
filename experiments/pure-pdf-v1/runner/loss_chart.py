import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
def plot(root):
    result=json.loads((root/'result.json').read_text())
    pts=[(int(k),float(v['loss'])) for k,v in result['training_steps'].items()]
    pts.sort()
    epochs=result['epochs']
    w,h=1640,740;left,right,top,bottom=115,45,100,100
    im=Image.new('RGB',(w,h),'#ffffff');d=ImageDraw.Draw(im)
    def font(px):return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',px)
    x=lambda step:left+(w-left-right)*(step-1)/(pts[-1][0]-1)
    ymax=max(y for _,y in pts)*1.08
    y=lambda loss:h-bottom-(h-top-bottom)*loss/ymax
    d.text((left,22),'Qwen3.8-27B V1   ·   Training loss',font=font(38),fill='#183443')
    for i in range(6):
        v=ymax*i/5;yy=y(v)
        d.line((left,yy,w-right,yy),fill='#dce4e7',width=1);d.text((left-16,yy),f'{v:.2f}',anchor='rm',font=font(22),fill='#486370')
    d.line([(x(s),y(v)) for s,v in pts],fill='#16789b',width=3)
    for ep in epochs:
        xx=x(ep['step']);d.line((xx,top,xx,h-bottom),fill='#9dabb1',width=1)
        start=ep['step']-len(ep['losses'])+1;mid=(x(start)+xx)/2
        d.text((mid,h-bottom+18),f"Epoch {ep['epoch']}  ·  mean {ep['mean_step_loss']:.3f}",anchor='ma',font=font(22),fill='#224758')
    d.text((w//2,h-35),'Optimizer step (34 per epoch)',anchor='mm',font=font(22),fill='#486370')
    im.save(root/'training-loss.png')
if __name__=='__main__':plot(Path(__file__).resolve().parents[1])
