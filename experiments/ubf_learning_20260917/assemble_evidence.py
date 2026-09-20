"""Crop and tile real AFSIM captures without changing the scene content."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import hashlib,json

ROOT=Path(__file__).resolve().parent
folder=ROOT/'afsim_screenshots'
box=(600,70,1200,760)
font=lambda n:ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n)
sheet=Image.new('RGB',(1272,962),'white')
draw=ImageDraw.Draw(sheet)
draw.text((24,18),'UBF 学习后的航路选择变化',font=font(30),fill='#182b3a')
draw.text((24,62),'AFSIM Mystic 原始截图   测试种子 800004   同一时刻 t = 1100 s',font=font(22),fill='#405464')
frames=[('initial_1100s.jpg','初始参数','BALANCED','illustration_initial_800004',8),
        ('learned_1100s.jpg','训练后，训练链 2','CAUTIOUS','illustration_c2_800004',6)]
metadata=[]
for index,(name,label,policy,run,entries) in enumerate(frames):
    picture=Image.open(folder/name).convert('RGB')
    assert picture.size==(1536,816)
    crop=picture.crop(box)
    x=24+index*624
    sheet.paste(crop,(x,106))
    draw.text((x,808),f'({chr(97+index)}) {label}：{policy}',font=font(22),fill='#182b3a')
    draw.text((x,846),f'本回合累计风险区进入 {entries} 次，损毁 2 架',font=font(21),fill='#405464')
    metadata.append(dict(source=name,run=run,time_s=1100,
                         source_sha256=hashlib.sha256((folder/name).read_bytes()).hexdigest(),
                         replay_sha256=hashlib.sha256((ROOT/'runs'/run/'replay.aer').read_bytes()).hexdigest()))
draw.text((24,898),'两次任务均完成 3 个目标，耗时均为 2699.149 s。统计至任务结束。',font=font(21),fill='#405464')
draw.text((24,931),'黄色为硬障碍，红色为风险区。仅作同范围裁剪与拼接，未重绘轨迹。',font=font(19),fill='#405464')
sheet.save(ROOT/'学习效果_AFSIM态势.png',dpi=(200,200))
sheet.save(ROOT/'学习效果_AFSIM态势.pdf',resolution=200)
evidence={'crop_box':box,'operation':'crop and tile; no scene repainting',
          'case_selection':'First test seed with a changed trajectory among the sequentially completed paired test cases. This is a mechanism illustration; aggregate results include all seeds and training chains.',
          'frames':metadata}
for stage in ['initial','c2']:
    original=ROOT/'runs'/f'test_{stage}_800004'
    replay=ROOT/'runs'/f'illustration_{stage}_800004'
    checks={name:hashlib.sha256((original/name).read_bytes()).digest()==hashlib.sha256((replay/name).read_bytes()).digest()
            for name in ['events.csv','trajectory.csv','plans.csv']}
    assert all(checks.values())
    evidence[stage+'_replay_matches_test']=checks
(folder/'截图来源.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
print('Saved real AFSIM evidence montage')
