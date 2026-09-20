"""Verify native run records, then render paper figures and a complete 2D replay."""
from pathlib import Path
import json
import hashlib
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
from matplotlib.font_manager import fontManager
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parent
layout = json.loads((ROOT/'layout.json').read_text(encoding='utf-8'))
d = pd.read_csv(ROOT/'trajectory.csv')
e = pd.read_csv(ROOT/'events.csv')
m = pd.read_csv(ROOT/'messages.csv')

def xyz(lat, lon, alt=0):
    lat, lon = np.radians(lat), np.radians(lon)
    a, es = 6378137., 6.69437999014e-3
    n = a/np.sqrt(1-es*np.sin(lat)**2)
    return np.array([(n+alt)*np.cos(lat)*np.cos(lon),
                     (n+alt)*np.cos(lat)*np.sin(lon), (n*(1-es)+alt)*np.sin(lat)])

origin = xyz(*layout['origin'])
la, lo = np.radians(layout['origin'])
rotation = np.array([[-np.sin(lo),np.cos(lo),0],
    [-np.sin(la)*np.cos(lo),-np.sin(la)*np.sin(lo),np.cos(la)]])

def xy(lat,lon):
    p = xyz(lat,lon)
    return rotation @ (p-origin[:,None] if p.ndim==2 else p-origin)/1000

d['x'],d['y'] = xy(d.latitude.values,d.longitude.values)
initial = d[d.time_s==d.time_s.min()].copy()
last = d[d.time_s==d.time_s.max()]
assert len(initial)==20 and initial.agent.nunique()==20
assert d.groupby('time_s').size().eq(20).all()
assert not d.duplicated(['time_s','agent']).any()
assert initial[['altitude_m','speed_mps','heading_deg','state','target','alive']].nunique().eq(1).all()
assert initial.target.eq('UNASSIGNED').all()
assert max(abs(v-50000) for v in layout['target_pair_distances_m'])<.001
for p in layout['agents']:
    r=initial[initial.agent==p['id']].iloc[0]
    assert abs(r.latitude-p['lat'])<1e-9 and abs(r.longitude-p['lon'])<1e-9
speed_max=0
for _,g in d.groupby('agent'):
    p=xyz(g.latitude.values,g.longitude.values,g.altitude_m.values)
    speed=np.linalg.norm(np.diff(p,axis=1),axis=0)/np.diff(g.time_s)
    speed_max=max(speed_max,float(speed.max()))
assert speed_max<51, speed_max
done=d[d.state=='TARGET_COMPLETE']
assert set(done.target)=={'T1','T2','T3'} and len(done)==3
assert done.target_slant_range_m.le(200).all() and done.detected.eq(1).all()
for r in done.itertuples():
    target=next(p for p in layout['targets'] if p['id']==r.target)
    actual=float(np.linalg.norm(xyz(r.latitude,r.longitude,r.altitude_m)-xyz(target['lat'],target['lon'])))
    assert abs(actual-r.target_slant_range_m)<1, (actual,r)
    assert ((e.agent==r.agent)&(e.event=='DETECT_TARGET')&(e.time_s<r.time_s)).any()
loss=e[e.event=='DESTROYED']
entry=e[e.event=='RISK_ENTRY']
for r in entry.itertuples():
    u=float(re.search(r'u=([0-9.]+)',r.detail)[1])
    destroyed=((loss.agent==r.agent)&(abs(loss.time_s-r.time_s)<.01)).any()
    assert destroyed == (u<.1)
assert len(loss)==20-int(last.alive.sum())
assert ((e.event=='FINISHED') & (abs(e.time_s-d.time_s.max())<.01)).any()
sent=set(m[m.event.str.startswith('SENT_TO_')].message_id)
received=set(m[(m.platform=='BASE')&(m.event=='RECEIVED')].message_id)
forwarded=set(m[m.event.str.startswith('FORWARDED_TO_')].message_id)
assert received<=sent and forwarded<=sent and forwarded&received
summary={'engine':'AFSIM 2.9.0 mission.exe','controller':'native fixed-rule FSM',
    'seed':layout['seed'],'trajectory_rows':len(d),'snapshot_count':d.time_s.nunique(),
    'duration_s':float(d.time_s.max()),'survivors':int(last.alive.sum()),
    'risk_entries':len(entry),'losses':len(loss),'max_reconstructed_speed_mps':speed_max,
    'completion':done[['time_s','agent','target','target_slant_range_m']].to_dict('records'),
    'status_messages_sent':len(sent),'status_messages_received_at_base':len(received),
    'forwarded_messages_received_at_base':len(forwarded&received),
    'relay_stations':e[e.event=='RELAY_DATA'][['time_s','agent']].to_dict('records'),
    'event_counts':e.event.value_counts().to_dict(),'verification':'passed'}
(ROOT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)

# Keep numerical verification available independently of the retired redraw exports.
import sys
if '--verify-only' in sys.argv:
    raise SystemExit(0)

fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.unicode_minus':False,
    'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
colors={'T1':'#477CA8','T2':'#47938B','T3':'#8177AF','UNASSIGNED':'#477CA8'}
groups={r.agent:r.detail for r in e[e.event=='ASSIGN_TASK_TARGET'].itertuples()}
print('Initial task details:',groups,flush=True)
# Assignment detail is the target ID, optionally followed by additional metadata.
groups={k:re.search(r'T[123]',v)[0] for k,v in groups.items()}

def scene(title):
    fig,ax=plt.subplots(figsize=(8.6,8.6))
    fig.subplots_adjust(left=.11,right=.96,bottom=.1,top=.9)
    ax.set(xlim=(-43,43),ylim=(-6,110),xlabel='相对起点向东 / km',ylabel='相对起点向北 / km')
    ax.set_aspect('equal');ax.grid(color='#E4E8EB',lw=.6,zorder=0)
    ax.set_title(title,loc='left',fontsize=15,pad=17)
    for p in layout['risks']:
        x,y=xy(p['lat'],p['lon'])
        ax.add_patch(Circle((x,y),7,facecolor='#F5D6C8',edgecolor='#BA6950',lw=1.1,alpha=.75,zorder=1))
        ax.text(x,y+3.8,p['id']+' / 10%',ha='center',va='center',fontsize=8,color='#8B4634')
    for p in layout['targets']:
        x,y=xy(p['lat'],p['lon'])
        ax.scatter(x,y,marker='*',s=160,color='#B47C32',edgecolor='white',zorder=8)
        ax.annotate(p['id'],(x,y),xytext=(7,7),textcoords='offset points',weight='bold')
    ax.scatter([0],[0],marker='s',s=36,color='#263746',zorder=9)
    ax.annotate('起点 / 基站',(0,0),xytext=(7,-11),textcoords='offset points',fontsize=9)
    fig.text(.13,.025,'AFSIM 实际运行记录 | 高风险区每次进入独立判定，损毁概率 10%',fontsize=9,color='#5D6870')
    return fig,ax

def save(fig,name):
    for suffix in ['png','svg','pdf']:
        fig.savefig(ROOT/f'{name}.{suffix}',dpi=240,facecolor='white')

fig,ax=scene('20 架无人机搜索与抵近任务：初始态势')
ax.scatter(initial.x,initial.y,s=11,color='#477CA8',zorder=10)
for i,j in [(0,1),(0,2),(1,2)]:
    p,q=layout['targets'][i],layout['targets'][j]
    xp,yp=xy(p['lat'],p['lon']);xq,yq=xy(q['lat'],q['lon'])
    ax.plot([xp,xq],[yp,yq],ls='--',lw=.8,color='#9BA5AD',zorder=0)
    ax.text((xp+xq)/2,(yp+yq)/2+1.6,'50 km',ha='center',fontsize=9,color='#56636F',bbox=dict(facecolor='white',edgecolor='none',pad=1))
inset=ax.inset_axes([.025,.055,.29,.16])
inset.scatter(initial.x,initial.y,s=18,color='#477CA8')
for r in initial.itertuples(): inset.text(r.x,r.y+.09,r.agent[-2:],ha='center',fontsize=7)
inset.set(xlim=(-1.35,1.35),ylim=(-.2,1.85),xticks=[],yticks=[])
inset.set_title('初始位置放大：编号 01—20',fontsize=8)
ax.text(40,3,'同型平台\n高度 150 m\n速度 50 m/s\n初始航向 0°',ha='right',fontsize=9)
save(fig,'初始二维态势');plt.close(fig)

fig,ax=scene('FSM 基线：全过程二维轨迹')
for name,g in d.groupby('agent'):
    ax.plot(g.x,g.y,color=colors[groups[name]],lw=.7,alpha=.65,zorder=3)
reassigned=d[d.agent=='UAV_15'];ax.plot(reassigned.x,reassigned.y,color='#D18A2F',lw=1.5,zorder=4)
def at_event(row):
    g=d[d.agent==row.agent]
    return g.iloc[np.argmin(abs(g.time_s.values-row.time_s))]
for r in loss.itertuples():
    p=at_event(r);ax.scatter(p.x,p.y,marker='x',s=80,lw=2,color='#B74340',zorder=9)
    ax.annotate(f'{r.agent} 损毁\n{r.time_s/60:.1f} min',(p.x,p.y),xytext=(20,-20),textcoords='offset points',fontsize=8,arrowprops=dict(arrowstyle='-',color='#B74340'))
for r in e[e.event=='RELAY_DATA'].itertuples():
    p=at_event(r);ax.scatter(p.x,p.y,marker='D',s=38,color='#805A8C',edgecolor='white',zorder=9)
    ax.annotate(r.agent[-2:],(p.x,p.y),xytext=(-13,5),textcoords='offset points',fontsize=7,color='#684372')
for r in done.itertuples():
    p=next(p for p in layout['targets'] if p['id']==r.target);x,y=xy(p['lat'],p['lon'])
    ax.annotate(f'{r.time_s/60:.1f} min\n{r.target_slant_range_m:.1f} m',(x,y),xytext=(-10,18) if r.target=='T1' else (5,-28),textcoords='offset points',ha='center' if r.target=='T1' else 'left',fontsize=8)
handles=[Line2D([0],[0],color=c,lw=1.7,label=f'{t} 初始任务组') for t,c in colors.items() if t!='UNASSIGNED']
handles+=[Line2D([0],[0],color='#D18A2F',lw=1.7,label='UAV_15 任务接替'),Line2D([0],[0],marker='D',ls='',color='#805A8C',label='中继驻留位置')]
ax.legend(handles=handles,loc='upper left',fontsize=8)
ax.text(40,3,f'完成目标 3/3\n剩余平台 19/20\n任务历时 {d.time_s.max()/60:.2f} min',ha='right',fontsize=9)
save(fig,'全过程二维态势');plt.close(fig)

fig,ax=scene('FSM 基线：AFSIM 轨迹回放')
tracks={name:g.reset_index(drop=True) for name,g in d.groupby('agent')}
lines={name:ax.plot([],[],lw=.75,color=colors[groups[name]],alpha=.5)[0] for name in tracks}
points=ax.scatter([],[],s=27,zorder=10,edgecolor='white',linewidth=.4)
dead=ax.scatter([],[],marker='x',s=55,color='#B74340',zorder=12)
relay=ax.scatter([],[],marker='D',s=48,color='#805A8C',edgecolor='white',zorder=11)
clock=ax.text(.02,.985,'',transform=ax.transAxes,va='top',fontsize=11)
label=ax.text(.98,.04,'',transform=ax.transAxes,ha='right',va='bottom',fontsize=9)
fig.set_size_inches(8,8);fig.set_dpi(120)
fig.canvas.draw();width,height=fig.canvas.get_width_height()
writer=imageio_ffmpeg.write_frames(str(ROOT/'全过程二维回放.mp4'),(width,height),fps=12,codec='libx264',pix_fmt_in='rgb24',output_params=['-crf','19'])
writer.send(None)
times=np.unique(np.r_[np.linspace(0,d.time_s.max(),360),done.time_s,loss.time_s])
for frame,t in enumerate(times):
    rows=[]
    for name,g in tracks.items():
        k=max(0,np.searchsorted(g.time_s.values,t,side='right')-1)
        lines[name].set_data(g.x.iloc[:k+1],g.y.iloc[:k+1]);rows.append(g.iloc[k])
    current=pd.DataFrame(rows);live=current[current.alive==1]
    points.set_offsets(live[['x','y']]);points.set_facecolors([colors.get(x,'#477CA8') for x in live.target])
    dead.set_offsets(current.loc[current.alive==0,['x','y']].to_numpy().reshape(-1,2))
    relay.set_offsets(current.loc[current.state=='RELAY',['x','y']].to_numpy().reshape(-1,2))
    n=int((done.time_s<=t).sum());clock.set_text(f't = {t:7.1f} s  |  {t/60:5.1f} min')
    label.set_text(f'目标完成 {n}/3\n存活平台 {len(live)}/20\n紫色菱形：中继驻留\n红色叉号：损毁位置')
    fig.canvas.draw();writer.send(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy())
    if frame in [0,len(times)//2,len(times)-1]: fig.savefig(ROOT/f'回放核对帧_{frame:03}.png')
writer.close();plt.close(fig)
manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.iterdir() if p.is_file() and p.suffix in ['.csv','.json','.txt','.aer','.py'] and p.name!='manifest.json'}
(ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print('Figures, replay, and evidence verification complete.',flush=True)
