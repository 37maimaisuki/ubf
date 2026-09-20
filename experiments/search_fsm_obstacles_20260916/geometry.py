from pathlib import Path
import math, json, csv
from scipy.optimize import brentq
OUT=Path(__file__).resolve().parent
ORIGIN=(35.0,-117.0)
def distance(a, b):
    # Vincenty inverse on WGS84; adequate for these short non-antipodal baselines.
    major, f = 6378137.0, 1 / 298.257223563
    minor = major * (1-f)
    u1,u2 = [math.atan((1-f)*math.tan(math.radians(p[0]))) for p in (a,b)]
    L = math.radians(b[1]-a[1]); lam = L
    for _ in range(100):
        sl,cl = math.sin(lam),math.cos(lam)
        ss = math.hypot(math.cos(u2)*sl, math.cos(u1)*math.sin(u2)-math.sin(u1)*math.cos(u2)*cl)
        if ss == 0: return 0.0
        cs = math.sin(u1)*math.sin(u2)+math.cos(u1)*math.cos(u2)*cl
        sigma = math.atan2(ss,cs)
        sa = math.cos(u1)*math.cos(u2)*sl/ss; c2a=1-sa*sa
        c2m = cs-2*math.sin(u1)*math.sin(u2)/c2a if c2a else 0
        C=f/16*c2a*(4+f*(4-3*c2a)); old=lam
        lam=L+(1-C)*f*sa*(sigma+C*ss*(c2m+C*cs*(-1+2*c2m*c2m)))
        if abs(lam-old)<1e-13: break
    us=c2a*(major*major-minor*minor)/(minor*minor)
    A=1+us/16384*(4096+us*(-768+us*(320-175*us)))
    B=us/1024*(256+us*(-128+us*(74-47*us)))
    ds=B*ss*(c2m+B/4*(cs*(-1+2*c2m*c2m)-B/6*c2m*(-3+4*ss*ss)*(-3+4*c2m*c2m)))
    return minor*A*(sigma-ds)

lat12=35.5
dx=brentq(lambda x:distance((lat12,-117-x),(lat12,-117+x))-50000,.1,.5)
lat3=brentq(lambda x:distance((lat12,-117-dx),(x,-117))-50000,35.6,36.1)
targets=[(lat12,-117-dx),(lat12,-117+dx),(lat3,-117)]
risks=[(35.25,-117-dx/2),(35.25,-117+dx/2),(35.55,-117)]
agents=[(35+(i//5)*.0045,-117+(i%5-2)*.006) for i in range(20)]
layout={'origin':ORIGIN,'targets':[{'id':f'T{j+1}','lat':a,'lon':b,'alt_m':0} for j,(a,b) in enumerate(targets)],
        'agents':[{'id':f'UAV_{i+1:02}','lat':a,'lon':b,'alt_m':150,'speed_mps':50,'heading_deg':0} for i,(a,b) in enumerate(agents)],
        'risks':[{'id':f'R{j+1}','lat':a,'lon':b,'radius_m':7000,'loss_probability_per_entry':.1} for j,(a,b) in enumerate(risks)],
        'target_pair_distances_m':[distance(targets[i],targets[j]) for i,j in [(0,1),(0,2),(1,2)]],
        'seed':20260916,'sensor_range_m':10000,'communication_hop_range_m':40000,
        'completion_slant_range_m':200,'controller_interval_s':1,'fixed_end_time':None}
assert max(abs(v-50000) for v in layout['target_pair_distances_m']) < .001

