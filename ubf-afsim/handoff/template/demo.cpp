#include "ubf_core.hpp"
#include <iostream>
#include <stdexcept>
#include <string>

// This adapter writes to stdout only. No AFSIM or flight-control dependency.
ubf::ExecutionFeedback Execute(const ubf::CandidateAction& action)
{
   ubf::ExecutionFeedback feedback;
   feedback.actionId = action.actionId;
   feedback.status = ubf::ActionStatus::Failed;
   feedback.detail = "unsupported-action";
   if (action.standardActionType == "WRITE_LOG")
   {
      std::cout << "SAMPLE|behavior=" << action.sourceBehaviorId
                << "|value=" << action.parameters.at("value") << '\n';
      feedback.status = std::cout ? ubf::ActionStatus::Succeeded : ubf::ActionStatus::Failed;
      feedback.detail = std::cout ? "sample-written" : "output-failed";
   }
   else if (action.standardActionType == "LOG_IDLE")
   {
      std::cout << "IDLE|no-sample-written\n";
      feedback.status = std::cout ? ubf::ActionStatus::Succeeded : ubf::ActionStatus::Failed;
      feedback.detail = std::cout ? "idle-written" : "output-failed";
   }
   return feedback;
}

void Require(bool condition, const char* message)
{
   if (!condition) { throw std::runtime_error(message); }
}

int main(int argc, char** argv)
{
   try
   {
      ubf::Controller controller(argc > 1 ? argv[1] : "model.xml");
      // Synthetic cases exercise contracts; they are not experiment observations.
      struct Case { bool enabled; bool warning; bool logger; bool valuePresent; double value; const char* expected; };
      const Case cases[] = {
         {true, false, true, true, 20, "ROUTINE_LOG"},
         {true, true,  true, true, 80, "ALERT_LOG"},
         {false,false, true, true, 20, "HOLD_SAFE"},
         {true, false, false,true, 20, "HOLD_SAFE"},
         {true, false, true, false,0, "HOLD_SAFE"},
         {true, false, true, true,101, "HOLD_SAFE"},
         {true, false, true, true, 30, "ROUTINE_LOG"}
      };
      unsigned tick = 0;
      for (const auto& test : cases)
      {
         ubf::CognitionInput input;
         input.time = tick;
         input.agentId = "offline-logger";
         input.currentTask = "DIAGNOSTIC_DEMO";
         input.flags["report_enabled"] = test.enabled;
         input.flags["warning_active"] = test.warning;
         input.capabilities.insert("idle-logger");
         if (test.logger) { input.capabilities.insert("logger"); }
         if (test.valuePresent) { input.values["sample_value"] = test.value; }
         controller.Submit(input);
         const auto trace = controller.Tick(tick);
         Require(trace.selected.actions.size() == 1, "expected one exclusive log action");
         Require(trace.selected.actions.front().templateId == test.expected, "unexpected action selected");
         if (tick == 1)
         {
            Require(!trace.resourceDecisions.empty(), "missing arbitration trace");
            Require(trace.ToLine().find("exclusive-conflict") != std::string::npos, "preemption was not exercised");
         }
         if (tick > 0)
         {
            bool found = false;
            for (const auto& feedback : trace.feedback)
            {
               found = found || feedback.detail == "sample-written" || feedback.detail == "idle-written";
            }
            Require(found, "previous executor feedback was not propagated");
         }
         std::cout << trace.ToLine() << '\n';
         controller.ReportExecution(Execute(trace.selected.actions.front()));
         ++tick;
      }
      ubf::CandidateAction unknown;
      unknown.standardActionType = "UNKNOWN";
      Require(Execute(unknown).status == ubf::ActionStatus::Failed, "unknown executor action must fail");
      std::cout << "PASS|7 synthetic cases; feedback and unsupported-action checks\n";
      return 0;
   }
   catch (const std::exception& error)
   {
      std::cerr << "FAIL|" << error.what() << '\n';
      return 1;
   }
}
