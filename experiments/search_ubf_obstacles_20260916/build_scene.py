"""Adapt the verified scene to the existing C++ UBF core without changing physics."""
from pathlib import Path
import shutil,xml.etree.ElementTree as ET
root=Path(__file__).resolve().parent
base=root.parent/'search_fsm_obstacles_20260916'
project=root.parents[1]/'ubf-afsim'
for name in ['layout.json','initial_positions.csv','platforms.txt','verify.py']:
    shutil.copy2(base/name,root/name)
scenario=(base/'scenario.txt').read_text(encoding='utf-8')
scenario=scenario.replace('"FSM Area Search - 20 UAVs - 8 Obstacles"','"UBF Area Search - 20 UAVs - 8 Obstacles"')
scenario=scenario.replace('on_initialize\n','on_initialize\n SceneUBF.Load("ubf_model.xml");\n',1)
scenario=scenario.replace(' AssignInitial();',' UbfAssignInitial();')
(root/'scenario.txt').write_text(scenario,encoding='utf-8')

controller=(base/'controller.txt').read_text(encoding='utf-8')
# The sensor/allocator/nav/communication executors are shared with the FSM.
# All dispatches below require an actual selected action from Controller::Tick.
old=''' # A finite-rate outward turn handles entry-heading mismatch after replanning.
 p.TurnToHeading(gObstacles[selected].TrueBearingTo(p.Location()),2.5);
 Change(i,"AVOID_OBSTACLE");return true;'''
assert old in controller
controller=controller.replace(old,' return true;')
controller=controller.replace('script bool AvoidImminentObstacle(int i)','script bool SenseObstacle(int i)')
# Keep allocation mechanics identical, while UBF chooses their invocation.
controller=controller.replace('));SelectApproacher(t);', '));UbfAssignTarget(t);')
controller=controller.replace('if(gApproacher[t]==i){SelectApproacher(t);}', 'if(gApproacher[t]==i){UbfAssignTarget(t);}')
controller=controller.replace(' if(!gDone[t])\n {\n  int candidate=', ' SceneUBF.Select("TEAM_REASSIGN",TIME_NOW,"member_lost;");\n if(!gDone[t] && SceneUBF.Selected("TEAM_REASSIGN","REASSIGN_TASK"))\n {\n  int candidate=')
controller=controller.replace('  if(gApproacher[t]==i){UbfAssignTarget(t);}\n }', '  if(gApproacher[t]==i){UbfAssignTarget(t);}\n  SceneUBF.Report("TEAM_REASSIGN","REASSIGN_TASK",candidate>=0);\n }')
controller=controller[:controller.index('script void Tick()')]
controller+='''
script void UbfAssignInitial()
 SceneUBF.Select("TEAM_INITIAL",TIME_NOW,"initial_assignment;");
 if(SceneUBF.Selected("TEAM_INITIAL","ASSIGN_AREA")){AssignInitial();SceneUBF.Report("TEAM_INITIAL","ASSIGN_AREA",true);}
end_script

script void UbfAssignTarget(int t)
 SceneUBF.Select("TEAM_TARGET",TIME_NOW,"target_found;");
 if(SceneUBF.Selected("TEAM_TARGET","ASSIGN_TASK_TARGET")){SelectApproacher(t);SceneUBF.Report("TEAM_TARGET","ASSIGN_TASK_TARGET",gApproacher[t]>=0);}
end_script

script bool ExecuteNavigation(int i,string behavior)
 WsfPlatform p=WsfSimulation.FindPlatform(gNames[i]);int t=gTask[i];
 if(behavior=="AVOID_COLLISION")
 {p.TurnToHeading(gObstacles[gAvoid[i]].TrueBearingTo(p.Location()),2.5);Change(i,"AVOID_OBSTACLE");return true;}
 if(behavior=="RELAY_ORBIT"){Hold(i,gRelayCenter[i],"RELAY_ORBIT");return true;}
 if(behavior=="ORBIT_POINT"){ReleaseCell(i);Hold(i,gHoldCenter[i],"RESERVE_ORBIT");return true;}
 if(behavior=="APPROACH_TARGET")
 {
  Change(i,"APPROACH");
  if(p.SlantRangeTo(gKnown[t])<=200)
  {gDone[t]=true;gOrbit[i]=false;gNavTag[i]="";Event(gNames[i],"TARGET_COMPLETE",write_str("T",t+1," slant_m=",Format.Fixed(p.SlantRangeTo(gKnown[t]),4)));Change(i,"TARGET_COMPLETE");return true;}
  WsfGeoPoint dest=WsfGeoPoint.Construct(gKnown[t].Latitude(),gKnown[t].Longitude(),150);return Navigate(i,dest,write_str("APPROACH_T",t+1));
 }
 if(behavior=="COVER_SEARCH")
 {
  if(gCell[i]<0){PickCell(i);}
  int c=gCell[i];
  if(c<0){Hold(i,gHoldCenter[i],"RESERVE_ORBIT");return true;}
  int step=gNext[c];WsfGeoPoint goal=gSearch[c*10+step];
  if(p.GroundRangeTo(goal)<300)
  {Event(gNames[i],"SEARCH_WAYPOINT",write_str("cell=",c," step=",step));gNext[c]=step+1;gNavTag[i]="";
   if(gNext[c]>=10){Event(gNames[i],"CELL_COMPLETE",write_str("cell=",c));ReleaseCell(i);}return true;}
  Change(i,"SEARCH");return Navigate(i,goal,write_str("CELL_",c,"_STEP_",step));
 }
 return false;
end_script

script void Tick()
 if(gFinished){return;}WsfSimulation.SetEndTime(TIME_NOW+120);if(!gStarted){return;}
 for(int i=0;i<20;i=i+1){if(gAlive[i]){CheckRisk(i);}}
 SceneUBF.Select("TEAM_SENSING",TIME_NOW,"sense_due;");
 if(SceneUBF.Selected("TEAM_SENSING","SEARCH_AREA"))
 {for(int i=0;i<20;i=i+1){if(gAlive[i]){Observe(i);}}SceneUBF.Report("TEAM_SENSING","SEARCH_AREA",true);}
 if(Math.Fmod(TIME_NOW,30)<1)
 {SceneUBF.Select("TEAM_RELAY",TIME_NOW,"relay_review_due;");
  if(SceneUBF.Selected("TEAM_RELAY","ASSIGN_ROLE")){EnsureRelays();SceneUBF.Report("TEAM_RELAY","ASSIGN_ROLE",true);}}
 int alive=0;
 for(int i=0;i<20;i=i+1)
 {
  if(!gAlive[i]){continue;}alive=alive+1;int t=gTask[i];string facts="ready;";
  if(SenseObstacle(i)){facts=facts+"obstacle_threat;";}
  if(gRole[i]>0){facts=facts+"relay_role;";}
  if(gFound[t]){facts=facts+"target_known;";}
  if(gDone[t]){facts=facts+"target_done;";}
  if(gApproacher[t]==i){facts=facts+"assigned_approacher;";}
  if(gDone[t] || (gFound[t] && gApproacher[t]!=i)){facts=facts+"reserve_required;";}
  if(Math.Fmod(TIME_NOW,10)<1){facts=facts+"status_due;";}
  SceneUBF.Select(gNames[i],TIME_NOW,facts);
  foreach(string action in {"AVOID_COLLISION","RELAY_ORBIT","ORBIT_POINT","APPROACH_TARGET","COVER_SEARCH"})
  {if(SceneUBF.Selected(gNames[i],action)){bool accepted=ExecuteNavigation(i,action);SceneUBF.Report(gNames[i],action,accepted);}}
  if(SceneUBF.Selected(gNames[i],"REPORT_STATUS")){SendStatus(i);SceneUBF.Report(gNames[i],"REPORT_STATUS",true);}
 }
 if(Math.Fmod(TIME_NOW,5)<1){UpdateCoverage();}
 LogAll();int completed=0;for(int t=0;t<3;t=t+1){if(gDone[t]){completed=completed+1;}}
 if(completed==3 || alive==0)
 {gFinished=true;UpdateCoverage();Event("MISSION","FINISHED",write_str("targets=",completed," alive=",alive));gData.Close();gEvents.Close();gMessages.Close();gPlans.Close();gCoverage.Close();WsfSimulation.Terminate();}
end_script
'''
# Native script Array initialization uses an explicit constructed array.
controller=controller.replace('foreach(string action in {"AVOID_COLLISION","RELAY_ORBIT","ORBIT_POINT","APPROACH_TARGET","COVER_SEARCH"})', 'foreach(string action in gNavigationActions)')
controller=controller.replace('script_variables\n','script_variables\n global Array<string> gNavigationActions={"AVOID_COLLISION","RELAY_ORBIT","ORBIT_POINT","APPROACH_TARGET","COVER_SEARCH"};\n',1)
start=controller.index('script void UbfAssignTarget(int t)')
end=controller.index('end_script',start)+len('end_script')
assign_target=controller[start:end]
controller=controller[:start]+controller[end:]
controller=controller.replace('script void Observe(int i)',assign_target+'\n\nscript void Observe(int i)')
(root/'controller.txt').write_text(controller,encoding='utf-8')

# Scenario-specific composition follows the existing UBF XML schema.
model=ET.Element('ubf-model',version='2');behaviors=ET.SubElement(model,'behaviors');relations=ET.SubElement(model,'behavior-relations');actions=ET.SubElement(model,'actions')
groups={}
items=[
 ('AVOID_COLLISION','MOBILITY','NAVIGATION',100,{'ready':True,'obstacle_threat':True}),
 ('RELAY_ORBIT','MOBILITY','NAVIGATION',80,{'ready':True,'relay_role':True}),
 ('APPROACH_TARGET','MOBILITY','NAVIGATION',70,{'ready':True,'target_known':True,'target_done':False,'assigned_approacher':True,'relay_role':False}),
 ('ORBIT_POINT','MOBILITY','NAVIGATION',60,{'ready':True,'relay_role':False,'reserve_required':True}),
 ('COVER_SEARCH','MOBILITY','NAVIGATION',10,{'ready':True,'relay_role':False,'target_done':False,'target_known':False}),
 ('SEARCH_AREA','SENSING','SENSING',30,{'sense_due':True}),
 ('REPORT_STATUS','COMMUNICATION','COMMUNICATION',10,{'status_due':True}),
 ('ASSIGN_AREA','COORDINATION','COORDINATION',40,{'initial_assignment':True}),
 ('ASSIGN_TASK_TARGET','COORDINATION','COORDINATION',50,{'target_found':True}),
 ('ASSIGN_ROLE','COORDINATION','COORDINATION',40,{'relay_review_due':True}),
 ('REASSIGN_TASK','COORDINATION','COORDINATION',70,{'member_lost':True}),
]
for order,(name,resource,semantic,priority,conditions) in enumerate(items):
    if resource not in groups:groups[resource]=ET.SubElement(behaviors,'composite',id=resource+'_BEHAVIORS',policy='RANKED')
    leaf=ET.SubElement(groups[resource],'leaf',{'id':name,'template':name,'semantic-type':semantic,'intent':name.lower(),'recommendation':'0'})
    for flag,value in conditions.items():ET.SubElement(leaf,'when',source='flag',key=flag,value=str(value).lower())
    action=ET.SubElement(actions,'action',{'id':name,'order':str(order),'semantic-type':semantic,'afsim-type':name,'capability':'scene-adapter','base-priority':str(priority),'valid-for':'1.1'})
    ET.SubElement(action,'resource',id=resource,mode='EXCLUSIVE',amount='1')
for name in ['RELAY_ORBIT','APPROACH_TARGET','ORBIT_POINT','COVER_SEARCH']:
    ET.SubElement(relations,'relation',{'type':'PREEMPTS','from':'AVOID_COLLISION','to':name,'resource':'MOBILITY'})
ET.SubElement(relations,'relation',{'type':'PARALLEL_WITH','from':'COVER_SEARCH','to':'REPORT_STATUS'})
fallback=ET.SubElement(actions,'action',{'id':'HOLD_SAFE','semantic-type':'NAVIGATION','afsim-type':'HOLD_SAFE','capability':'safe-hold','base-priority':'0','valid-for':'1'})
ET.SubElement(fallback,'resource',id='MOBILITY',mode='EXCLUSIVE',amount='1')
ET.indent(model);ET.ElementTree(model).write(root/'ubf_model.xml',encoding='utf-8',xml_declaration=True)

# Reuse the installed project's known-working compiler and linkage recipe.
cmd=(project/'build_plugin.cmd').read_text(encoding='utf-8')
cmd=cmd.replace('set "PROJECT_DIR=%~dp0"',f'set "PROJECT_DIR={project}\\"')
cmd=cmd.replace('set "OUTPUT=%PROJECT_DIR%build\\plugin"',f'set "OUTPUT={root}\\plugin"')
cmd=cmd.replace('"%PROJECT_DIR%src\\ubf_core.cpp" "%PROJECT_DIR%plugin\\WsfUbfProcessor.cpp" "%PROJECT_DIR%plugin\\WsfUbfPlugin.cpp"',f'"{root}\\source\\ubf_core.cpp" "{root}\\source\\scene_plugin.cpp"')
cmd=cmd.replace('wsf_ubf.dll','wsf_ubf_scene.dll')
(root/'build_plugin.cmd').write_text(cmd,encoding='utf-8')
print('UBF scene built with unchanged core and common scene executors.')
