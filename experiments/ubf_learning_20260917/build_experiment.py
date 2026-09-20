"""Isolated AFSIM experiment: original UBF Q learner selects a route policy."""
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / 'search_ubf_obstacles_20260916'
for folder in ['source', 'plugin', 'runs', 'checkpoints']:
    (ROOT/folder).mkdir(exist_ok=True)
for name in ['ubf_core.cpp', 'ubf_core.hpp']:
    shutil.copy2(BASE/'source'/name, ROOT/'source'/name)
for name in ['platforms.txt','layout.json','initial_positions.csv','ubf_model.xml']:
    shutil.copy2(BASE/name, ROOT/name)
scenario=(BASE/'scenario.txt').read_text(encoding='utf-8')
scenario=scenario.replace('UBF Area Search - 20 UAVs - 8 Obstacles', 'UBF Learning - Route Risk Policy')
(ROOT/'scenario.txt').write_text(scenario,encoding='utf-8')
controller=(BASE/'controller.txt').read_text(encoding='utf-8')
controller=controller.replace('global bool gStarted=false;', 'global int gRiskEntries=0;\n global bool gStarted=false;')
controller=controller.replace('5000*exposure', 'SceneUBF.PolicyPenalty()*exposure').replace('5000*risks', 'SceneUBF.PolicyPenalty()*risks')
controller=controller.replace('Event(gNames[i],"RISK_ENTRY",', 'gRiskEntries=gRiskEntries+1;Event(gNames[i],"RISK_ENTRY",')
controller=controller.replace('gFinished=true;UpdateCoverage();', 'gFinished=true;SceneUBF.FinishLearning(TIME_NOW,completed,alive,gRiskEntries);UpdateCoverage();')
(ROOT/'controller.txt').write_text(controller,encoding='utf-8')

plugin=(BASE/'source'/'scene_plugin.cpp').read_text(encoding='utf-8')
plugin=plugin.replace('std::ofstream decisions, executions, traces;', '''std::ofstream decisions, executions, traces;
std::unique_ptr<ubf::Controller> policy;
ubf::DecisionTrace policyTrace;
std::string chosenPolicy;
double routePenalty=5000;
bool training=false;

void InitPolicy() {
 int mode=0, seed=1, forced=-1; double epsilon=0;
 std::ifstream config("learning_config.txt");
 if(!(config>>mode>>seed>>epsilon>>forced)) throw std::runtime_error("Missing learning config");
 training=mode==1;
 if(!training && epsilon!=0) throw std::runtime_error("Evaluation must not explore");
 ubf::LearningConfig settings;settings.enabled=true;settings.updateEnabled=training;
 settings.alpha=0.2;settings.gamma=0;settings.epsilon=epsilon;settings.weight=1;settings.seed=seed;
 policy.reset(new ubf::Controller("route_policy.xml",settings,"q_table.txt"));
 ubf::CognitionInput input;input.agentId="TEAM_ROUTE_POLICY";input.time=0;
 input.currentGoal="FIND_AND_APPROACH";input.currentTask="ROUTE_RISK_POLICY";
 input.capabilities.insert("scene-adapter");input.capabilities.insert("safe-hold");input.flags["choose"]=true;
 policy->Submit(input);policyTrace=policy->Tick(0);
 chosenPolicy=policyTrace.selected.actions.at(0).templateId;
 // Forced policies are confined to development pilots, excluded from training/test.
 if(forced>=0) {if(training) throw std::runtime_error("Cannot force training action");
   chosenPolicy=forced==0?"BALANCED":forced==1?"SHORT":"CAUTIOUS";}
 routePenalty=chosenPolicy=="BALANCED"?5000:chosenPolicy=="SHORT"?0:20000;
 std::ofstream output("policy_decision.txt");output<<chosenPolicy<<"\\n"<<policyTrace.ToLine()<<"\\n";
}
''')
plugin=plugin.replace('AddStaticMethod(ut::make_unique<Report>());', 'AddStaticMethod(ut::make_unique<Report>());\n  AddStaticMethod(ut::make_unique<PolicyPenalty>());\n  AddStaticMethod(ut::make_unique<FinishLearning>());')
plugin=plugin.replace('UT_DECLARE_SCRIPT_METHOD(Report);', 'UT_DECLARE_SCRIPT_METHOD(Report);\n UT_DECLARE_SCRIPT_METHOD(PolicyPenalty);\n UT_DECLARE_SCRIPT_METHOD(FinishLearning);')
plugin=plugin.replace('model=aVarArgs[0].GetString();controllers.clear();last.clear();', 'model=aVarArgs[0].GetString();controllers.clear();last.clear();InitPolicy();')
# Full per-tick action/feedback CSV remains; 50 MB duplicate trace is unnecessary.
plugin=plugin.replace('traces<<trace.ToLine()', 'if(!trace.learningDecisions.empty()) traces<<trace.ToLine()')
marker='UT_DEFINE_SCRIPT_METHOD(SceneUBF,SceneUBF,Selected,2'
methods='''UT_DEFINE_SCRIPT_METHOD(SceneUBF,SceneUBF,PolicyPenalty,0,"double","") {
 aReturnVal.SetDouble(routePenalty);
}
UT_DEFINE_SCRIPT_METHOD(SceneUBF,SceneUBF,FinishLearning,4,"void","double, int, int, int") {
 const double time=aVarArgs[0].GetDouble();const int completed=aVarArgs[1].GetInt();
 const int alive=aVarArgs[2].GetInt(), entries=aVarArgs[3].GetInt();
 const double reward=-(entries+5.0*(20-alive)+time/5000.0+20.0*(3-completed));
 ubf::ExecutionFeedback feedback;feedback.actionId=policyTrace.selected.actions.at(0).actionId;
 feedback.status=ubf::ActionStatus::Succeeded;feedback.reward=reward;
 policy->ReportExecution(feedback);
 ubf::CognitionInput end;end.agentId="TEAM_ROUTE_POLICY";end.time=time;
 end.currentTask="TERMINAL";end.capabilities.insert("safe-hold");end.flags["choose"]=false;
 policy->Submit(end);auto terminal=policy->Tick(time);policy->SaveQTable();
 std::ofstream out("learning_result.csv");
 out<<"policy,penalty_m,training,duration_s,targets,survivors,risk_entries,reward\\n"
    <<chosenPolicy<<','<<routePenalty<<','<<training<<','<<std::setprecision(12)<<time<<','
    <<completed<<','<<alive<<','<<entries<<','<<reward<<'\\n';
 std::ofstream trace("learning_trace.log");trace<<policyTrace.ToLine()<<'\\n'<<terminal.ToLine()<<'\\n';
}
'''
plugin=plugin.replace(marker,methods+marker)
(ROOT/'source'/'scene_plugin.cpp').write_text(plugin,encoding='utf-8')
cmd=(BASE/'build_plugin.cmd').read_text(encoding='utf-8').replace(str(BASE),str(ROOT))
(ROOT/'build_plugin.cmd').write_text(cmd,encoding='utf-8')

model=ET.Element('ubf-model',version='2')
behaviors=ET.SubElement(model,'behaviors')
group=ET.SubElement(behaviors,'composite',id='ROUTE_POLICY',policy='RANKED')
actions=ET.SubElement(model,'actions')
for order,name in enumerate(['BALANCED','SHORT','CAUTIOUS']):
    leaf=ET.SubElement(group,'leaf',{'id':name,'template':name,'semantic-type':'NAVIGATION','intent':name.lower(),'recommendation':'0'})
    ET.SubElement(leaf,'when',source='flag',key='choose',value='true')
    action=ET.SubElement(actions,'action',{'id':name,'order':str(order),'semantic-type':'NAVIGATION','afsim-type':name,'capability':'scene-adapter','base-priority':'10','valid-for':'100000'})
    ET.SubElement(action,'resource',id='ROUTE_POLICY',mode='EXCLUSIVE',amount='1')
fallback=ET.SubElement(actions,'action',{'id':'HOLD_SAFE','semantic-type':'NAVIGATION','afsim-type':'HOLD_SAFE','capability':'safe-hold','base-priority':'0','valid-for':'1'})
ET.SubElement(fallback,'resource',id='ROUTE_POLICY',mode='EXCLUSIVE',amount='1')
ET.indent(model)
ET.ElementTree(model).write(ROOT/'route_policy.xml',encoding='utf-8',xml_declaration=True)
print(ROOT)
