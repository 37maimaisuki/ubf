// Thin native AFSIM script binding to the unchanged project UBF controller.
#include "ubf_core.hpp"
#include "UtMemory.hpp"
#include "UtScriptBasicTypes.hpp"
#include "UtScriptTypes.hpp"
#include "WsfApplication.hpp"
#include "WsfPlugin.hpp"
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace {
std::string model;
std::map<std::string,std::unique_ptr<ubf::Controller>> controllers;
std::map<std::string,ubf::DecisionTrace> last;
std::ofstream decisions, executions, traces;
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
 std::ofstream output("policy_decision.txt");output<<chosenPolicy<<"\n"<<policyTrace.ToLine()<<"\n";
}

class SceneUBF : public UtScriptClass {
public:
 explicit SceneUBF(UtScriptTypes* types):UtScriptClass("SceneUBF",types) {
  AddStaticMethod(ut::make_unique<Load>());
  AddStaticMethod(ut::make_unique<Select>());
  AddStaticMethod(ut::make_unique<Selected>());
  AddStaticMethod(ut::make_unique<Report>());
  AddStaticMethod(ut::make_unique<PolicyPenalty>());
  AddStaticMethod(ut::make_unique<FinishLearning>());
 }
 UT_DECLARE_SCRIPT_METHOD(Load);
 UT_DECLARE_SCRIPT_METHOD(Select);
 UT_DECLARE_SCRIPT_METHOD(Selected);
 UT_DECLARE_SCRIPT_METHOD(Report);
 UT_DECLARE_SCRIPT_METHOD(PolicyPenalty);
 UT_DECLARE_SCRIPT_METHOD(FinishLearning);
};
UT_DEFINE_SCRIPT_METHOD(SceneUBF,SceneUBF,Load,1,"void","string") {
 model=aVarArgs[0].GetString();controllers.clear();last.clear();InitPolicy();
 // Validate the exact model before the scenario can start.
 ubf::Controller validation(model);
 decisions.open("decisions.csv");executions.open("execution.csv");traces.open("core_trace.log");
 if(!decisions || !executions || !traces) throw std::runtime_error("Cannot open UBF evidence files");
 decisions<<"time_s,agent,facts,behavior,selected,priority,rejection\n";
 executions<<"time_s,agent,behavior,accepted\n";
 decisions<<std::fixed<<std::setprecision(6);executions<<std::fixed<<std::setprecision(6);
}
UT_DEFINE_SCRIPT_METHOD(SceneUBF,SceneUBF,Select,3,"void","string, double, string") {
 const std::string agent=aVarArgs[0].GetString(), facts=aVarArgs[2].GetString();
 auto& controller=controllers[agent];if(!controller) controller.reset(new ubf::Controller(model));
 ubf::CognitionInput input;input.agentId=agent;input.time=aVarArgs[1].GetDouble();
 input.currentGoal="FIND_AND_APPROACH";input.currentTask="AREA_SEARCH";
 input.capabilities.insert("scene-adapter");input.capabilities.insert("safe-hold");
 std::istringstream tokens(facts);std::string flag;
 while(std::getline(tokens,flag,';')) {if(!flag.empty()) input.flags[flag]=true;}
 controller->Submit(input);auto trace=controller->Tick(input.time);
 for(const auto& candidate:trace.candidates) {
  bool selected=false;for(const auto& chosen:trace.selected.actions) if(chosen.actionId==candidate.actionId) selected=true;
  decisions<<input.time<<','<<agent<<','<<facts<<','<<candidate.sourceBehaviorId<<','<<selected<<','<<candidate.effectivePriority<<','<<candidate.rejectionReason<<'\n';
 }
 if(!trace.learningDecisions.empty()) traces<<trace.ToLine()<<'\n';last[agent]=std::move(trace);
}
UT_DEFINE_SCRIPT_METHOD(SceneUBF,SceneUBF,PolicyPenalty,0,"double","") {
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
 out<<"policy,penalty_m,training,duration_s,targets,survivors,risk_entries,reward\n"
    <<chosenPolicy<<','<<routePenalty<<','<<training<<','<<std::setprecision(12)<<time<<','
    <<completed<<','<<alive<<','<<entries<<','<<reward<<'\n';
 std::ofstream trace("learning_trace.log");trace<<policyTrace.ToLine()<<'\n'<<terminal.ToLine()<<'\n';
}
UT_DEFINE_SCRIPT_METHOD(SceneUBF,SceneUBF,Selected,2,"bool","string, string") {
 const auto found=last.find(aVarArgs[0].GetString());bool yes=false;
 if(found!=last.end()) for(const auto& action:found->second.selected.actions)
  if(action.sourceBehaviorId==aVarArgs[1].GetString()) yes=true;
 aReturnVal.SetBool(yes);
}
UT_DEFINE_SCRIPT_METHOD(SceneUBF,SceneUBF,Report,3,"void","string, string, bool") {
 const std::string agent=aVarArgs[0].GetString(), behavior=aVarArgs[1].GetString();
 const bool accepted=aVarArgs[2].GetBool();auto& trace=last.at(agent);
 for(const auto& action:trace.selected.actions) if(action.sourceBehaviorId==behavior) {
  ubf::ExecutionFeedback feedback;feedback.actionId=action.actionId;
  feedback.status=accepted?ubf::ActionStatus::Executing:ubf::ActionStatus::Failed;
  feedback.detail=accepted?"native-scene-action-accepted":"native-scene-action-rejected";
  controllers.at(agent)->ReportExecution(std::move(feedback));
  executions<<trace.time<<','<<agent<<','<<behavior<<','<<accepted<<'\n';return;
 }
 throw std::runtime_error("Feedback for an action not selected by UBF: "+behavior);
}
}
extern "C" {
UT_PLUGIN_EXPORT void WsfPluginVersion(UtPluginVersion& version) {
 version=UtPluginVersion(WSF_PLUGIN_API_MAJOR_VERSION,WSF_PLUGIN_API_MINOR_VERSION,WSF_PLUGIN_API_COMPILER_STRING);
}
UT_PLUGIN_EXPORT void WsfPluginSetup(WsfApplication& application) {
 application.GetScriptTypes()->Register(ut::make_unique<SceneUBF>(application.GetScriptTypes()));
}
}
