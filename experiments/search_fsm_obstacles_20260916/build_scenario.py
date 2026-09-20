"""Build a native AFSIM FSM scene. Truth positions never enter controller arrays."""
from pathlib import Path
import json, random, math, csv
import geometry as geo

OUT=Path(__file__).resolve().parent
# Local scene coordinates are only a convenient authoring convention, in km.
def ll(x,y):
    return 35+y/110.94, -117+x/(111.32*math.cos(math.radians(35)))

obstacles=[(-8,14,3), (10,17,3.2), (-24,38,3), (26,38,3.2),
           (-4,47,4), (7,76,4), (-10,89,3), (11,101,3)]
areas=[(-44,-8,32,72),(8,44,32,72),(-18,18,68,108)]
layout=geo.layout
layout.update({'sensor_range_m':5000,'obstacle_buffer_m':3200,'orbit_radius_m':2000,
 'max_radial_acceleration_mps2':2.5,'turn_rate_limit_degps':3,
 'risk_penalty_m_per_entry':5000,'target_information':'sensor reports only',
 'search_areas':[{'id':f'S{i+1}','bounds_xy_km':list(a),'corners_lla':[ll(x,y) for x,y in [(a[0],a[2]),(a[1],a[2]),(a[1],a[3]),(a[0],a[3])]]} for i,a in enumerate(areas)],
 'obstacles':[{'id':f'O{i+1}','lat':ll(x,y)[0],'lon':ll(x,y)[1],'radius_m':r*1000,'xy_km':[x,y]} for i,(x,y,r) in enumerate(obstacles)]})
parts=['''simulation_name "FSM Area Search - 20 UAVs - 8 Obstacles"
random_seed 20260916
event_pipe
 file replay.aer
 use_preset full
 entity_state_maximum_interval 1 sec
end_event_pipe
include controller.txt
include platforms.txt
''']
for i,(lat,lon) in enumerate(geo.agents):
    parts.append(f'platform UAV_{i+1:02} FSM_UAV\n heading 0 deg\n route\n position {lat:.10f}n {-lon:.10f}w altitude 150 m speed 50 m/sec\n position {lat+.01:.10f}n {-lon:.10f}w altitude 150 m speed 50 m/sec\n end_route\nend_platform')
for j,(lat,lon) in enumerate(geo.targets):
    parts.append(f'platform T{j+1} OBJECTIVE\n position {lat:.10f}n {-lon:.10f}w altitude 0 m\nend_platform')
init=['on_initialize',' WsfSimulation.SetEndTime(120);',
 ' gData.Open("trajectory.csv","out");gEvents.Open("events.csv","out");gMessages.Open("messages.csv","out");gPlans.Open("plans.csv","out");gCoverage.Open("coverage.csv","out");',
 ' gCoverage.Writeln("time_s,area,seen_grid_points,total_grid_points");',
 ' gData.Writeln("time_s,agent,alive,state,area,latitude,longitude,altitude_m,speed_mps,heading_deg,cell,search_step,role,known_target,target_slant_range_m,next_hop,nearest_obstacle_clearance_m");',
 ' gEvents.Writeln("time_s,agent,event,detail");gMessages.Writeln("time_s,message_id,platform,event");',
 ' gPlans.Writeln("time_s,agent,reason,length_m,cost_m,risk_entries,waypoints,avoid_risks");']
for p in layout['obstacles']:
    init.append(f' gObstacles.PushBack(WsfGeoPoint.Construct({p["lat"]},{p["lon"]},0));gRadius.PushBack({p["radius_m"]});')
for lat,lon in geo.risks:init.append(f' gRisks.PushBack(WsfGeoPoint.Construct({lat},{lon},0));')
layout['cells']=[]
for j,a in enumerate(areas):
    lat,lon=ll((a[0]+a[1])/2,(a[2]+a[3])/2)
    init.append(f' gAreas.PushBack(WsfGeoPoint.Construct({lat},{lon},150));gDone.PushBack(false);gFound.PushBack(false);gKnown.PushBack(WsfGeoPoint());gLoad.PushBack(0);gApproacher.PushBack(-1);')
    for row in range(2):
        for col in range(3):
            cell=j*6+row*3+col
            x0=a[0]+col*12; y0=a[2]+row*20
            low=ll(x0,y0); high=ll(x0+12,y0+20)
            init.append(f' gCellLo.PushBack(WsfGeoPoint.Construct({low[0]},{low[1]},0));gCellHi.PushBack(WsfGeoPoint.Construct({high[0]},{high[1]},0));')
            points=[]
            for lane in range(5):
                xs=[x0+1,x0+11] if lane%2==0 else [x0+11,x0+1]
                for x in xs:
                    lat,lon=ll(x,y0+2+lane*4);points.append([lat,lon])
                    init.append(f' gSearch.PushBack(SafePoint(WsfGeoPoint.Construct({lat},{lon},150),3350));')
            init.append(' gOwner.PushBack(-1);gNext.PushBack(0);')
            layout['cells'].append({'id':cell,'area':j,'bounds_xy_km':[x0,x0+12,y0,y0+20],'nominal_waypoints_lla':points})
    for row in range(10):
        for col in range(9):
            x,y=a[0]+2+col*4,a[2]+2+row*4
            if any(math.hypot(x-ox,y-oy)<r for ox,oy,r in obstacles):continue
            lat,lon=ll(x,y)
            init.append(f' gGrid.PushBack(WsfGeoPoint.Construct({lat},{lon},0));gGridArea.PushBack({j});gSeen.PushBack(false);')
for i,(lat,lon) in enumerate(geo.agents):
    init.append(f''' gNames.PushBack("UAV_{i+1:02}");gTask.PushBack(-1);gRole.PushBack(0);gAlive.PushBack(true);gState.PushBack("INITIAL");gCell.PushBack(-1);gNavTag.PushBack("");gNavGoal.PushBack(WsfGeoPoint());gOrbit.PushBack(false);gRelayCenter.PushBack(WsfGeoPoint());gHoldCenter.PushBack(WsfGeoPoint());gBuffer.PushBack(0);gPlanTime.PushBack(-100);gAvoid.PushBack(-1);gLat.PushBack({lat});gLon.PushBack({lon});gTrailLat.PushBack({lat});gTrailLon.PushBack({lon});''')
init.append(' for(int k=0;k<60;k=k+1){gVisits.PushBack(0);gInside.PushBack(false);}')
rng=random.Random(20260916)
init.extend(f' gRolls.PushBack({rng.random():.15f});' for _ in range(600))
init.append(' DrawScene();\nend_on_initialize')
parts.append('\n'.join(init))
parts.append('''execute at_time 0.000001 sec absolute
 LogAll();
end_execute
execute at_time 0.1 sec absolute
 AssignInitial();
end_execute
execute at_interval_of 1 sec
 Tick();
end_execute
execute at_interval_of 0.1 sec
 CheckObstacles();
end_execute
''')
(OUT/'scenario.txt').write_text('\n'.join(parts),encoding='utf-8')
(OUT/'layout.json').write_text(json.dumps(layout,ensure_ascii=False,indent=2),encoding='utf-8')
with (OUT/'initial_positions.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=layout['agents'][0]);w.writeheader();w.writerows(layout['agents'])
print('Built 20 UAVs, 3 hidden targets, 18 search cells, 8 hard obstacles, 3 risk regions.')
