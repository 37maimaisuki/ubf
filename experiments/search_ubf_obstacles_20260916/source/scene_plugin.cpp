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
class SceneUBF : public UtScriptClass {
public:
 explicit SceneUBF(UtScriptTypes* types):UtScriptClass("SceneUBF",types) {
  AddStaticMethod(ut::make_unique<Load>());
  AddStaticMethod(ut::make_unique<Select>());
  AddStaticMethod(ut::make_unique<Selected>());
  AddStaticMethod(ut::make_unique<Report>());
 }
 UT_DECLARE_SCRIPT_METHOD(Load);
 UT_DECLARE_SCRIPT_METHOD(Select);
 UT_DECLARE_SCRIPT_METHOD(Selected);
 UT_DECLARE_SCRIPT_METHOD(Report);
};
UT_DEFINE_SCRIPT_METHOD(SceneUBF,SceneUBF,Load,1,"void","string") {
 model=aVarArgs[0].GetString();controllers.clear();last.clear();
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
 traces<<trace.ToLine()<<'\n';last[agent]=std::move(trace);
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
