"""Only crop and tile original AFSIM captures; never redraw scenario geometry."""
from pathlib import Path
import hashlib,json
from PIL import Image,ImageDraw,ImageFont
root=Path(__file__).resolve().parent
folder=root/'afsim_screenshots'
frames=[
 ('01_0000s.jpg',0.01,'初始部署','20 架无人机，18 个搜索子区，8 处障碍'),
 ('02_0600s.jpg',600,'分组机动','自主分区后，沿规划航路绕过南侧障碍'),
 ('03_1100s.jpg',1100,'搜索展开','搜索机进入子区，中继机持续飞行'),
 ('04_1367s.jpg',1367,'抵近与避让恢复','T2 已完成；UAV_02 避让后恢复中继机动'),
 ('05_2000s.jpg',2000,'持续搜索与中继调整','往返覆盖航迹、盘旋和中继迁移逐步形成'),
 ('06_2519s.jpg',2519.065212,'任务结束','3 个目标均完成抵近，20 架无人机存活'),
]
box=(600,70,1200,760)
w,h=box[2]-box[0],box[3]-box[1]
pad,gap,header,caption,footer=30,24,108,90,52
sheet=Image.new('RGB',(pad*2+w*3+gap*2,header+2*(h+caption)+gap+footer),'white')
d=ImageDraw.Draw(sheet)
font=lambda n:ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n)
d.text((pad,17),'多无人机搜索与抵近任务：UBF 全过程',font=font(30),fill='#1f2b34')
d.text((pad,63),'AFSIM Mystic 原始截图拼接  |  黄色：硬障碍  红色：10% 损毁风险区  绿色网格：搜索子区',font=font(22),fill='#4b5760')
evidence=[]
for i,(name,t,title,note) in enumerate(frames):
    original=Image.open(folder/name).convert('RGB')
    assert original.size==(1536,816)
    crop=original.crop(box)
    x=pad+(i%3)*(w+gap);y=header+(i//3)*(h+caption+gap)
    sheet.paste(crop,(x,y))
    label=f'({chr(97+i)}) {title}  |  t = {t:.2f} s'
    assert d.textbbox((0,0),label,font=font(24))[2]<w
    assert d.textbbox((0,0),note,font=font(21))[2]<w
    d.text((x,y+h+12),label,font=font(24),fill='#1f2b34')
    d.text((x,y+h+48),note,font=font(21),fill='#4b5760')
    if i==0:crop.save(root/'UBF_AFSIM_初始态势.png',dpi=(200,200))
    if i==5:crop.save(root/'UBF_AFSIM_最终态势.png',dpi=(200,200))
    evidence.append({'source':name,'time_s':t,'sha256':hashlib.sha256((folder/name).read_bytes()).hexdigest(),'caption_evidence':'../events.csv'})
d.text((pad,sheet.height-39),'同一自然随机运行；只做统一裁剪和图外标注，未重绘轨迹。目标符号为仿真观察者可见的真值。',font=font(21),fill='#4b5760')
sheet.save(root/'UBF_AFSIM_全过程截图拼接.png',dpi=(200,200))
sheet.save(root/'UBF_AFSIM_全过程截图拼接.pdf',resolution=200)
(folder/'截图来源.json').write_text(json.dumps({'source_aer':'../replay.aer','source_aer_sha256':hashlib.sha256((root/'replay.aer').read_bytes()).hexdigest(),'native_size_px':[1536,816],'crop_box_px':box,'operation':'uniform crop and tiling; captions outside scene; no scene repainting','frames':evidence},ensure_ascii=False,indent=2),encoding='utf-8')
print('Saved montage',sheet.size)
