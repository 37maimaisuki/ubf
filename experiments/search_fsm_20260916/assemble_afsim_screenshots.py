"""Crop and tile actual AFSIM screenshots without redrawing scene content."""
from pathlib import Path
import json
import hashlib
from PIL import Image, ImageDraw, ImageFont

root=Path(__file__).resolve().parent
folder=root/'afsim_screenshots'
frames=[
    ('01_0000s.jpg',.01,'初始态势','20 架无人机尚未分配目标'),
    ('02_0700s.jpg',700,'分组机动与中继建立','UAV_03 已到达中继位置'),
    ('03_0800s.jpg',800,'损毁后的任务调整','UAV_04 损毁，UAV_15 接替任务'),
    ('04_1355s.jpg',1355,'T2 抵近任务完成','其余目标任务继续执行'),
    ('05_1980s.jpg',1980,'T1 抵近任务完成','T3 任务组继续向北推进'),
    ('06_2882s.jpg',2882.065212,'三个目标任务完成','任务结束，存活 19 架无人机'),
]
# The same observed map extent is used for every panel. Original files are retained.
box=(650,105,1150,760)
width,height=box[2]-box[0],box[3]-box[1]
gap,pad,caption,header=24,32,94,80
sheet=Image.new('RGB',(pad*2+width*3+gap*2,header+2*(height+caption)+gap+pad),'white')
draw=ImageDraw.Draw(sheet)
font=lambda n:ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n)
draw.text((pad,22),'FSM 基线任务过程：AFSIM 原始截图拼接',font=font(29),fill='#202830')
evidence=[]
for i,(file,t,title,note) in enumerate(frames):
    original=Image.open(folder/file).convert('RGB')
    assert original.size==(1536,816)
    crop=original.crop(box)
    x=pad+(i%3)*(width+gap);y=header+(i//3)*(height+caption+gap)
    sheet.paste(crop,(x,y))
    draw.text((x,y+height+10),f'({chr(97+i)})  t = {t:.2f} s  |  {title}',font=font(20),fill='#202830')
    draw.text((x,y+height+43),note,font=font(19),fill='#49555D')
    if i==0: crop.save(root/'AFSIM_初始态势_论文.png')
    evidence.append({'source':file,'time_s':t,'event_note_source':'events.csv',
                     'sha256':hashlib.sha256((folder/file).read_bytes()).hexdigest()})
sheet.save(root/'AFSIM_全过程截图拼接.png',dpi=(200,200))
sheet.save(root/'AFSIM_全过程截图拼接.pdf',resolution=200)
(folder/'截图来源.json').write_text(json.dumps({'source_aer':'../replay.aer','crop_box_px':box,
    'operation':'uniform crop and tiling; captions outside map; no scene repainting',
    'native_size_px':[1536,816],'frames':evidence},ensure_ascii=False,indent=2),encoding='utf-8')
print('Saved AFSIM screenshot montage:',sheet.size)
