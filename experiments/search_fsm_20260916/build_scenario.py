"""Create the standalone native AFSIM FSM experiment and its exact laydown."""
from pathlib import Path
import csv
import json
import math
import random
from scipy.optimize import brentq

OUT = Path(__file__).resolve().parent
ORIGIN = (35.0, -117.0)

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
(OUT/'layout.json').write_text(json.dumps(layout,ensure_ascii=False,indent=2),encoding='utf-8')
with (OUT/'initial_positions.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=layout['agents'][0]);w.writeheader();w.writerows(layout['agents'])

head='''simulation_name "FSM Search Approach 20 UAVs"
random_seed 20260916
event_pipe
   file replay.aer
   use_preset full
   entity_state_maximum_interval 1 sec
end_event_pipe

script_variables
   global FileIO gData = FileIO();
   global FileIO gEvents = FileIO();
   global FileIO gMessages = FileIO();
   global Array<string> gNames = Array<string>();
   global Array<WsfGeoPoint> gTargets = Array<WsfGeoPoint>();
   global Array<WsfGeoPoint> gRisks = Array<WsfGeoPoint>();
   global Array<int> gTask = Array<int>();
   global Array<int> gLoad = Array<int>();
   global Array<int> gRelaySlot = Array<int>();
   global Array<int> gVisits = Array<int>();
   global Array<bool> gInside = Array<bool>();
   global Array<bool> gAlive = Array<bool>();
   global Array<bool> gDetected = Array<bool>();
   global Array<bool> gDone = Array<bool>();
   global Array<bool> gWarned = Array<bool>();
   global Array<double> gRolls = Array<double>();
   global Array<double> gLat = Array<double>();
   global Array<double> gLon = Array<double>();
   global Array<double> gAlt = Array<double>();
   global Array<double> gHoldUntil = Array<double>();
   global Array<string> gState = Array<string>();
   global Array<int> gBuffer = Array<int>();
   global WsfGeoPoint gBase = WsfGeoPoint.Construct(35.0,-117.0,150.0);
   global bool gFinished = false;
   global bool gStarted = false;
end_script_variables

script void Event(string agent, string kind, string detail)
   gEvents.Writeln(write_str(TIME_NOW,",",agent,",",kind,",",detail));
   writeln("EVENT|",TIME_NOW,"|",agent,"|",kind,"|",detail);
end_script

script void Change(int i, string state)
   if (gState[i] != state) { Event(gNames[i],"STATE",write_str(gState[i],"->",state)); gState[i]=state; }
end_script

script int IndexOf(string name)
   for(int i=0;i<20;i=i+1) { if(gNames[i]==name) { return i; } }
   return -1;
end_script

script string NextHop(WsfPlatform p)
   double db=p.GroundRangeTo(gBase);
   if(db<=40000) { return "BASE"; }
   double best=db-500.0;
   string next="";
   for(int j=0;j<20;j=j+1)
   {
      if(gAlive[j] && gRelaySlot[j]>0)
      {
         WsfPlatform q=WsfSimulation.FindPlatform(gNames[j]);
         double qb=q.GroundRangeTo(gBase);
         if(p.SlantRangeTo(q)<=40000 && qb<best) { next=gNames[j]; best=qb; }
      }
   }
   return next;
end_script

script void Receive(WsfPlatform p, WsfMessage message)
   if(message.Type()!="FSM_STATUS") { return; }
   gMessages.Writeln(write_str(TIME_NOW,",",message.SubType(),",",p.Name(),",RECEIVED"));
   if(p.Name()=="BASE") { return; }
   string next=NextHop(p);
   if(next!="")
   {
      p.Comm("status_link").SendMessage(message,next,"status_link");
      gMessages.Writeln(write_str(TIME_NOW,",",message.SubType(),",",p.Name(),",FORWARDED_TO_",next));
   }
end_script

script void SendStatus(int i)
   WsfPlatform p=WsfSimulation.FindPlatform(gNames[i]);
   string next=NextHop(p);
   if(next=="")
   {
      if(gBuffer[i]==0) { Event(gNames[i],"STORE_FORWARD_DATA","no-geometric-path"); }
      gBuffer[i]=gBuffer[i]+1;
      return;
   }
   WsfMessage message=WsfMessage();
   message.SetType("FSM_STATUS");
   message.SetSubType(write_str(gNames[i],"_",TIME_NOW));
   message.SetSizeInBytes(64);
   p.Comm("status_link").SendMessage(message,next,"status_link");
   gMessages.Writeln(write_str(TIME_NOW,",",message.SubType(),",",gNames[i],",SENT_TO_",next));
   if(gBuffer[i]>0) { Event(gNames[i],"LINK_RECOVERED",write_str("pending-status-updates=",gBuffer[i])); gBuffer[i]=0; }
end_script

script void Guide(int i, WsfGeoPoint point)
   WsfPlatform p=WsfSimulation.FindPlatform(gNames[i]);
   p.Unpause();
   p.GoToLocation(point);
   p.TurnToHeading(p.TrueBearingTo(point));
   p.GoToAltitude(150.0);
   p.GoToSpeed(50.0);
end_script

script WsfGeoPoint SearchPoint(int i)
   int t=gTask[i];
   WsfGeoPoint point=WsfGeoPoint.Construct(gTargets[t].Latitude(),gTargets[t].Longitude(),150.0);
   WsfPlatform p=WsfSimulation.FindPlatform(gNames[i]);
   if(p.GroundRangeTo(point)>12000)
   {
      double spacing=150.0;
      for(int z=0;z<3;z=z+1){if(gWarned[i*3+z]){spacing=600.0;}}
      double offset=(Math.Mod(i,5)-2)*spacing;
      if(offset>=0){point.Extrapolate(90.0,offset);}else{point.Extrapolate(270.0,-offset);}
   }
   return point;
end_script

script void AssignInitial()
   for(int i=0;i<20;i=i+1)
   {
      WsfPlatform p=WsfSimulation.FindPlatform(gNames[i]);
      double best=1.0e30; int chosen=0;
      for(int j=0;j<3;j=j+1)
      {
         double score=p.GroundRangeTo(gTargets[j])+100000.0*gLoad[j];
         if(score<best) { best=score; chosen=j; }
      }
      gTask[i]=chosen; gLoad[chosen]=gLoad[chosen]+1;
      Event(gNames[i],"REQUEST_TASK","initial");
      Event(gNames[i],"ASSIGN_TASK_TARGET",write_str("T",chosen+1));
      Event(gNames[i],"ASSIGN_AREA",write_str("search-sector=T",chosen+1));
      Event(gNames[i],"ACCEPT_TASK",write_str("T",chosen+1));
      Change(i,"SEARCH"); Guide(i,gTargets[chosen]);
   }
   for(int j=0;j<3;j=j+1) { Event("GROUP","SPLIT_GROUP",write_str("T",j+1," size=",gLoad[j])); }
   gStarted=true;
end_script

script void Reassign(int lost)
   int task=gTask[lost];
   if(gDone[task]) { return; }
   int chosen=-1; double best=1.0e30;
   for(int k=0;k<20;k=k+1)
   {
      if(gAlive[k] && gRelaySlot[k]==0 && gTask[k]!=task && gLoad[gTask[k]]>2)
      {
         WsfPlatform p=WsfSimulation.FindPlatform(gNames[k]);
         double d=p.GroundRangeTo(gTargets[task]);
         if(d<best) { chosen=k; best=d; }
      }
   }
   if(chosen>=0)
   {
      gLoad[gTask[chosen]]=gLoad[gTask[chosen]]-1;
      gTask[chosen]=task; gLoad[task]=gLoad[task]+1;
      gDetected[chosen]=false;
      Event(gNames[chosen],"REASSIGN_TASK",write_str("replaces=",gNames[lost]," target=T",task+1));
      Change(chosen,"REASSIGNED_SEARCH"); Guide(chosen,gTargets[task]);
   }
end_script

script void CheckRisk(int i)
   WsfPlatform p=WsfSimulation.FindPlatform(gNames[i]);
   for(int z=0;z<3;z=z+1)
   {
      int ix=i*3+z;
      double range=p.GroundRangeTo(gRisks[z]);
      if(range<9000 && !gWarned[ix])
      {
         gWarned[ix]=true;
         Event(gNames[i],"THREAT_WARNING",write_str("R",z+1));
         Event(gNames[i],"CHANGE_FORMATION","risk-crossing-spacing");
         gHoldUntil[i]=TIME_NOW+3.0;
      }
      bool inside=range<=7000;
      if(inside && !gInside[ix])
      {
         int visit=gVisits[ix];
         double roll=RANDOM.Uniform();
         if(visit<10) { roll=gRolls[ix*10+visit]; }
         gVisits[ix]=visit+1;
         Event(gNames[i],"RISK_ENTRY",write_str("R",z+1," visit=",visit+1," u=",roll," p=0.1"));
         if(roll<0.1)
         {
            gLat[i]=p.Latitude();gLon[i]=p.Longitude();gAlt[i]=p.Altitude();
            Event(gNames[i],"DESTROYED",write_str("R",z+1));
            Change(i,"DEAD");gAlive[i]=false;gLoad[gTask[i]]=gLoad[gTask[i]]-1;
            p.SetDamageFactor(1.0);WsfSimulation.DeletePlatform(gNames[i]);
            Event("CONTROLLER","EMERGENCY_REPORT",write_str("lost=",gNames[i]));
            Reassign(i);return;
         }
      }
      gInside[ix]=inside;
   }
end_script

script void EnsureRelays()
   for(int t=0;t<3;t=t+1)
   {
      if(gDone[t]) { continue; }
      double front=0;
      for(int i=0;i<20;i=i+1)
      {
         if(gAlive[i] && gTask[i]==t && gRelaySlot[i]==0)
         { double d=WsfSimulation.FindPlatform(gNames[i]).GroundRangeTo(gBase); if(d>front){front=d;} }
      }
      for(int slot=1;slot<=3;slot=slot+1)
      {
         if(front>slot*28000+5000)
         {
            bool exists=false;
            for(int k=0;k<20;k=k+1) { if(gAlive[k] && gTask[k]==t && gRelaySlot[k]==slot) {exists=true;} }
            if(!exists)
            {
               WsfGeoPoint point=WsfGeoPoint.Construct(35.0,-117.0,150.0);
               point.Extrapolate(WsfSimulation.FindPlatform("BASE").TrueBearingTo(gTargets[t]),slot*28000);
               int selected=-1;double best=1.0e30;int available=0;
               for(int k=0;k<20;k=k+1)
               {
                  if(gAlive[k] && gTask[k]==t && gRelaySlot[k]==0)
                  {available=available+1;double d=WsfSimulation.FindPlatform(gNames[k]).GroundRangeTo(point);if(d<best){best=d;selected=k;}}
               }
               if(selected>=0 && available>1)
               {gRelaySlot[selected]=slot;Change(selected,"RELAY_TRANSIT");Event(gNames[selected],"ASSIGN_ROLE",write_str("relay-slot=",slot));}
            }
         }
      }
   }
end_script

script void LogAll()
   for(int i=0;i<20;i=i+1)
   {
      double speed=0;double heading=0;int tracks=0;double range=-1;string target="UNASSIGNED";
      if(gAlive[i])
      {
         WsfPlatform p=WsfSimulation.FindPlatform(gNames[i]);
         gLat[i]=p.Latitude();gLon[i]=p.Longitude();gAlt[i]=p.Altitude();
         speed=p.Speed();heading=p.Heading();tracks=p.MasterTrackList().Count();
         if(gStarted){range=p.SlantRangeTo(gTargets[gTask[i]]);target=write_str("T",gTask[i]+1);}
      }
      gData.Writeln(write_str(Format.Fixed(TIME_NOW,6),",",gNames[i],",",gAlive[i],",",gState[i],",",target,",",Format.Fixed(gLat[i],10),",",Format.Fixed(gLon[i],10),",",Format.Fixed(gAlt[i],3),",",Format.Fixed(speed,4),",",Format.Fixed(heading,4),",",tracks,",",Format.Fixed(range,4),",",gDetected[i],",",gRelaySlot[i]));
   }
end_script

platform_type FSM_UAV WSF_PLATFORM
   spatial_domain air
   side blue
   icon fighter
   mover WSF_AIR_MOVER
      update_interval 0.1 sec
   end_mover
   sensor search_sensor WSF_GEOMETRIC_SENSOR
      on
      azimuth_field_of_view -180 deg 180 deg
      elevation_field_of_view -90 deg 90 deg
      maximum_range 10 km
      frame_time 0.5 sec
      reports_location
      reports_type
      reports_range
      track_quality 1.0
      ignore_same_side
      internal_link tracks
   end_sensor
   processor tracks WSF_TRACK_PROCESSOR
      purge_interval 10 sec
   end_processor
   comm status_link WSF_COMM_TRANSCEIVER
      network_name mission-network
      on
      transfer_rate 1 mbits/sec
      internal_link messages
   end_comm
   processor messages WSF_SCRIPT_PROCESSOR
      on_message
         type FSM_STATUS
         script
            Receive(PLATFORM,MESSAGE);
         end_script
      end_on_message
   end_processor
end_platform_type
platform_type OBJECTIVE WSF_PLATFORM
   spatial_domain land
   side red
   icon target
end_platform_type
platform BASE WSF_PLATFORM
   side blue
   icon command_post
   position 35.0n 117.0w altitude 150 m
   add comm status_link WSF_COMM_TRANSCEIVER
      network_name mission-network
      on
      transfer_rate 1 mbits/sec
      internal_link messages
   end_comm
   add processor messages WSF_SCRIPT_PROCESSOR
      on_message
         type FSM_STATUS
         script
            Receive(PLATFORM,MESSAGE);
         end_script
      end_on_message
   end_processor
end_platform
'''

parts=[head]
for i,(lat,lon) in enumerate(agents):
    parts.append(f'platform UAV_{i+1:02} FSM_UAV\n heading 0 deg\n route\n position {lat:.10f}n {-lon:.10f}w altitude 150 m speed 50 m/sec\n position {lat+.01:.10f}n {-lon:.10f}w altitude 150 m speed 50 m/sec\n end_route\nend_platform\n')
for j,(lat,lon) in enumerate(targets):
    parts.append(f'platform T{j+1} OBJECTIVE\n position {lat:.10f}n {-lon:.10f}w altitude 0 m\nend_platform\n')
for j,(lat,lon) in enumerate(risks):
    parts.append(f'zone R{j+1}\n position {lat:.10f}n {-lon:.10f}w\n circular\n maximum_radius 7 km\n line_color 255 70 45\n fill_color 255 70 45 45\nend_zone\n')
init=['on_initialize',' WsfSimulation.SetEndTime(120.0);',
      ' gData.Open("trajectory.csv","out");gEvents.Open("events.csv","out");gMessages.Open("messages.csv","out");',
      ' gData.Writeln("time_s,agent,alive,state,target,latitude,longitude,altitude_m,speed_mps,heading_deg,track_count,target_slant_range_m,detected,relay_slot");',
      ' gEvents.Writeln("time_s,agent,event,detail");gMessages.Writeln("time_s,message_id,platform,event");']
for lat,lon in targets:init.append(f' gTargets.PushBack(WsfGeoPoint.Construct({lat:.10f},{lon:.10f},0));gDone.PushBack(false);gLoad.PushBack(0);')
for lat,lon in risks:init.append(f' gRisks.PushBack(WsfGeoPoint.Construct({lat:.10f},{lon:.10f},0));')
for i,(lat,lon) in enumerate(agents):
    init.append(f' gNames.PushBack("UAV_{i+1:02}");gTask.PushBack(0);gRelaySlot.PushBack(0);gAlive.PushBack(true);gDetected.PushBack(false);gState.PushBack("INITIAL");gBuffer.PushBack(0);gHoldUntil.PushBack(0);gLat.PushBack({lat:.10f});gLon.PushBack({lon:.10f});gAlt.PushBack(150);')
init.append(' for(int k=0;k<60;k=k+1){gVisits.PushBack(0);gInside.PushBack(false);gWarned.PushBack(false);}')
rng=random.Random(20260916)
rolls=[rng.random() for _ in range(600)]
init.extend(f' gRolls.PushBack({x:.15f});' for x in rolls)
init.append(' WsfDraw draw=WsfDraw();draw.SetLineSize(2);draw.SetTextSize(12);')
for j,(lat,lon) in enumerate(risks):
    init.append(f''' draw.SetColor(1.0,0.4,0.15);draw.BeginPolyline();
    for(int b=0;b<=360;b=b+5){{WsfGeoPoint v=WsfGeoPoint.Construct({lat},{lon},2000);v.Extrapolate(b,7000);draw.VertexLLA(v.Latitude(),v.Longitude(),2000);}}
    draw.End();draw.BeginText("R{j+1}: 10%");draw.VertexLLA({lat},{lon},2000);draw.End();''')
for j,(lat,lon) in enumerate(targets):
    init.append(f' draw.SetColor(0.9,0.65,0.1);draw.BeginText("T{j+1}");draw.VertexLLA({lat},{lon},2000);draw.End();')
init.extend(['end_on_initialize','execute at_time 0.000001 sec absolute',' LogAll();','end_execute','execute at_time 0.1 sec absolute',' AssignInitial();','end_execute'])
parts.append('\n'.join(init))
parts.append('''
execute at_interval_of 1 sec
   if(gFinished) { return; }
   WsfSimulation.SetEndTime(TIME_NOW+120.0);
   if(!gStarted) { return; }
   for(int i=0;i<20;i=i+1) { if(gAlive[i]) {CheckRisk(i);} }
   EnsureRelays();
   int alive=0;
   for(int i=0;i<20;i=i+1)
   {
      if(!gAlive[i]) { continue; }
      alive=alive+1;
      WsfPlatform p=WsfSimulation.FindPlatform(gNames[i]);
      int t=gTask[i];
      if(gHoldUntil[i]>TIME_NOW)
      {Change(i,"RISK_HOLD");p.Pause(gHoldUntil[i]);continue;}
      if(gRelaySlot[i]>0)
      {
         WsfGeoPoint point=WsfGeoPoint.Construct(35,-117,150);
         point.Extrapolate(WsfSimulation.FindPlatform("BASE").TrueBearingTo(gTargets[t]),gRelaySlot[i]*28000);
         if(p.GroundRangeTo(point)<200)
         {if(gState[i]!="RELAY"){Event(gNames[i],"RELAY_DATA","station-established");}Change(i,"RELAY");p.Pause(TIME_NOW+10);}
         else {Change(i,"RELAY_TRANSIT");Guide(i,point);}
      }
      else if(gDone[t]) {Change(i,"COMPLETE_HOLD");p.Pause(TIME_NOW+10);}
      else
      {
         bool found=false;
         foreach(WsfTrack track in p.MasterTrackList())
         {
            if(track.IsValid() && track.TargetName()==write_str("T",t+1))
            {
               found=true;
               if(!gDetected[i])
               {
                  Event(gNames[i],"DETECT_TARGET",track.TargetName());
                  Event(gNames[i],"IDENTIFY_TARGET",write_str(track.TargetName()," type=",track.TargetType()));
                  Event(gNames[i],"SHARE_TARGET_INFO",track.TargetName());gDetected[i]=true;
               }
            }
         }
         if(found)
         {
            Change(i,"APPROACH");
            if(p.SlantRangeTo(gTargets[t])<=200)
            {
               gDone[t]=true;Change(i,"TARGET_COMPLETE");p.Pause(TIME_NOW+10);
               Event(gNames[i],"TARGET_COMPLETE",write_str("T",t+1," slant_m=",p.SlantRangeTo(gTargets[t])));
            }
            else {Guide(i,gTargets[t]);}
         }
         else {if(gState[i]!="REASSIGNED_SEARCH"){Change(i,"SEARCH");}Guide(i,SearchPoint(i));}
      }
      if(Math.Fmod(TIME_NOW,10.0)<1.0) {SendStatus(i);}
   }
   LogAll();
   int completed=0;for(int j=0;j<3;j=j+1){if(gDone[j]){completed=completed+1;}}
   if(completed==3 || alive==0)
   {
      gFinished=true;Event("MISSION","FINISHED",write_str("targets=",completed," alive=",alive));
      gData.Close();gEvents.Close();gMessages.Close();WsfSimulation.Terminate();
   }
end_execute
''')
(OUT/'scenario.txt').write_text('\n'.join(parts),encoding='utf-8')
print(json.dumps({'target_positions':targets,'pair_distances_m':layout['target_pair_distances_m'],'risk_rolls_first_entries':[rolls[(i*3+z)*10] for i in range(20) for z in range(3)]},indent=2))

