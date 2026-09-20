#include "ubf_core.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace
{

void Require(bool condition, const std::string& message)
{
   if (!condition)
   {
      throw std::runtime_error(message);
   }
}

bool HasAction(const ubf::DecisionTrace& trace, const std::string& actionId)
{
   for (const auto& action : trace.selected.actions)
   {
      if (action.templateId == actionId)
      {
         return true;
      }
   }
   return false;
}

bool HasFeedback(const ubf::DecisionTrace& trace,
                 const std::string& templateId,
                 ubf::ActionStatus status)
{
   for (const auto& feedback : trace.feedback)
   {
      if ((feedback.actionId.find(templateId + "@") == 0) && (feedback.status == status))
      {
         return true;
      }
   }
   return false;
}

bool HasRelation(const ubf::DecisionTrace& trace, const std::string& relation)
{
   for (const auto& item : trace.behaviorRelations)
   {
      if (item.find(relation) == 0) { return true; }
   }
   return false;
}

ubf::CognitionInput NormalInput(double time)
{
   ubf::CognitionInput input;
   input.time = time;
   input.agentId = "uav-1";
   input.currentGoal = "SEARCH_ZONE";
   input.currentTask = "ROUTE_SEARCH";
   input.events = {"MISSION_UPDATE"};
   input.flags = {
      {"collision_threat", false},
      {"route_available", true},
      {"in_search_area", true},
      {"sensor_available", true},
      {"communication_available", true}
   };
   input.values = {
      {"route_latitude", 34.010},
      {"route_longitude", -116.990},
      {"desired_altitude", 2000.0},
      {"desired_speed", 30.0},
      {"avoid_heading", 135.0},
      {"scan_azimuth", 45.0},
      {"report_interval", 1.0}
   };
   input.attributes = {
      {"search_target", "search-zone-1"},
      {"report_target", "control-node"}
   };
   input.capabilities = {"waypoint", "sensor", "communication", "safe-hold"};
   return input;
}

bool Near(double left, double right)
{
   return std::abs(left - right) < 1.0e-9;
}

void TestPaperUbf()
{
   using ubf::paper::Action;
   using ubf::paper::ArbitrationPolicy;

   ubf::StateSnapshot state;
   state.flags["collision_threat"] = true;

   ubf::paper::CompositeBehavior composite(ArbitrationPolicy::ParameterFusion);
   composite.Add([](const ubf::StateSnapshot&)
   {
      Action action;
      action.sourceBehavior = "FOLLOW_ROUTE";
      action.behaviorVote = 0.4;
      action.SetNumber("altitude", 2000.0, 0.9);
      action.SetNumber("speed", 30.0, 0.7);
      action.SetSymbol("route", "patrol-route", 0.8);
      return action;
   });
   composite.Add([](const ubf::StateSnapshot& input)
   {
      Action action;
      if (!input.Flag("collision_threat")) { return action; }
      action.sourceBehavior = "AVOID_COLLISION";
      action.behaviorVote = 1.0;
      action.SetNumber("heading", 135.0, 0.95);
      action.SetNumber("speed", 40.0, 0.8);
      return action;
   });
   composite.Add([](const ubf::StateSnapshot&)
   {
      Action action;
      action.sourceBehavior = "FIRE_WEAPON";
      action.behaviorVote = 0.6;
      action.SetSymbol("track", "target-alpha", 0.85);
      action.SetNumber("salvo_count", 2.0, 0.75);
      return action;
   });

   Action executed;
   ubf::paper::Controller controller(
      [&composite](const ubf::StateSnapshot& input) { return composite.Generate(input); },
      [&executed](const Action& action) { executed = action; });
   const Action fused = controller.Tick(state);
   Require(fused.sourceBehavior == "PARAMETER_FUSION", "paper parameter fusion must return one action");
   Require(Near(fused.Number("heading").value, 135.0), "paper fusion must take the highest-voted heading");
   Require(Near(fused.Number("altitude").value, 2000.0), "paper fusion must preserve route altitude");
   Require(Near(fused.Number("speed").value, 40.0), "paper fusion must take the highest-voted speed");
   Require(fused.Symbol("track").value == "target-alpha", "paper fusion must retain the target track");
   Require(Near(fused.Number("salvo_count").value, 2.0), "paper fusion must retain the salvo count");
   Require(executed.sourceBehavior == fused.sourceBehavior &&
              Near(executed.Number("heading").value, fused.Number("heading").value),
           "paper controller must execute the root behavior's unified action");

   composite.SetPolicy(ArbitrationPolicy::WinnerTakeAll);
   const Action winner = controller.Tick(state);
   Require(winner.sourceBehavior == "AVOID_COLLISION",
           "paper WTA must return the complete action with the highest behavior vote");
   Require(!winner.HasSymbol("track"), "paper WTA must not mix parameters from losing actions");

   ubf::paper::Arbiter tie;
   Action first;
   first.sourceBehavior = "FIRST";
   first.behaviorVote = 1.0;
   Action second;
   second.sourceBehavior = "SECOND";
   second.behaviorVote = 1.0;
   tie.Add(first);
   tie.Add(second);
   Require(tie.Evaluate(ArbitrationPolicy::WinnerTakeAll).sourceBehavior == "FIRST",
           "paper WTA ties must prefer the first-added behavior");
   Require(tie.Evaluate(ArbitrationPolicy::WinnerTakeAll).sourceBehavior == "FIRST",
           "paper arbiter must repeat the previous action when no candidates are active");

   ubf::paper::Arbiter blend;
   Action left;
   left.sourceBehavior = "LEFT";
   left.SetNumber("heading", 0.0, 0.25);
   left.SetSymbol("track", "target-low", 0.4);
   Action right;
   right.sourceBehavior = "RIGHT";
   right.SetNumber("heading", 90.0, 0.75);
   right.SetSymbol("track", "target-high", 0.9);
   blend.Add(left);
   blend.Add(right);
   const Action combined = blend.Evaluate(ArbitrationPolicy::CombinedFusion);
   Require(Near(combined.Number("heading").value, 54.0),
           "paper combined fusion must compute a vote-weighted numeric parameter");
   Require(combined.Symbol("track").value == "target-high",
           "paper combined fusion must use highest-voted non-numeric parameters");

   std::cout << "PAPER_UBF_DEMO|wta=" << winner.sourceBehavior
             << "|parameter_fusion=heading:" << fused.Number("heading").value
             << ",altitude:" << fused.Number("altitude").value
             << ",speed:" << fused.Number("speed").value
             << ",track:" << fused.Symbol("track").value
             << "|combined_heading=" << combined.Number("heading").value << '\n';
}

} // namespace

int main(int argc, char** argv)
{
   try
   {
      const std::string config = argc > 1 ? argv[1] : "config/ubf_model.xml";
      ubf::Controller controller(config);

      ubf::CognitionInput normal = NormalInput(0.0);
      controller.Submit(normal);
      // Same-time input proves event de-duplication and replacement without a second decision.
      normal.events = {"PERIODIC_TICK", "MISSION_UPDATE"};
      controller.Submit(normal);
      const ubf::DecisionTrace first = controller.Tick(0.0);
      std::cout << first.ToLine() << '\n';
      Require(first.selected.actions.size() == 3, "normal state must select three compatible actions");
      Require(HasAction(first, "FOLLOW_ROUTE"), "normal state must follow route");
      Require(HasAction(first, "SEARCH_AREA"), "normal state must search");
      Require(HasAction(first, "REPORT_STATUS"), "normal state must report status");

      ubf::ExecutionFeedback adapterFeedback;
      adapterFeedback.actionId = first.selected.actions.front().actionId;
      adapterFeedback.status = ubf::ActionStatus::Executing;
      adapterFeedback.detail = "adapter-accepted";
      controller.ReportExecution(adapterFeedback);

      ubf::CognitionInput threat = NormalInput(1.0);
      threat.events = {"COLLISION_WARNING"};
      threat.flags["collision_threat"] = true;
      controller.Submit(threat);
      const ubf::DecisionTrace second = controller.Tick(1.0);
      std::cout << second.ToLine() << '\n';
      Require(second.selected.actions.size() == 3, "threat state must keep compatible sensing and communication");
      Require(HasAction(second, "AVOID_COLLISION"), "collision avoidance must win local navigation arbitration");
      Require(!HasAction(second, "FOLLOW_ROUTE"), "route following must yield to collision avoidance");
      Require(HasAction(second, "SEARCH_AREA"), "search must remain compatible with avoidance");
      Require(HasAction(second, "REPORT_STATUS"), "reporting must remain compatible with avoidance");
      Require(second.candidates.size() == 4, "both navigation alternatives must reach resource arbitration");
      Require(HasFeedback(second, "FOLLOW_ROUTE", ubf::ActionStatus::Cancelled),
              "route action must be explicitly preempted by the mobility conflict");

      ubf::CognitionInput recovered = NormalInput(2.0);
      recovered.events = {"COLLISION_CLEAR"};
      controller.Submit(recovered);
      const ubf::DecisionTrace third = controller.Tick(2.0);
      std::cout << third.ToLine() << '\n';
      Require(HasAction(third, "FOLLOW_ROUTE"), "route following must resume after threat clears");
      Require(!HasAction(third, "AVOID_COLLISION"), "avoidance must stop after threat clears");
      Require(HasFeedback(third, "AVOID_COLLISION", ubf::ActionStatus::Succeeded),
              "avoidance must complete when its trigger clears");

      ubf::CognitionInput invalid = NormalInput(3.0);
      invalid.events = {"INVALID_COMMAND"};
      invalid.values["desired_speed"] = 999.0;
      controller.Submit(invalid);
      const ubf::DecisionTrace fourth = controller.Tick(3.0);
      std::cout << fourth.ToLine() << '\n';
      Require(!HasAction(fourth, "FOLLOW_ROUTE"), "action layer must reject an out-of-range route command");
      Require(HasAction(fourth, "SEARCH_AREA") && HasAction(fourth, "REPORT_STATUS"),
              "one invalid action must not suppress independent valid actions");
      Require(!fourth.actionRejections.empty(), "action rejection reason must be traceable");

      ubf::CognitionInput unavailable = NormalInput(4.0);
      unavailable.events = {"CAPABILITY_FAILURE"};
      unavailable.currentTask = "NONE";
      unavailable.flags["route_available"] = false;
      unavailable.flags["in_search_area"] = false;
      unavailable.flags["communication_available"] = false;
      controller.Submit(unavailable);
      const ubf::DecisionTrace fifth = controller.Tick(4.0);
      std::cout << fifth.ToLine() << '\n';
      Require(fifth.selected.actions.size() == 1, "empty candidate set must produce one safe fallback");
      Require(HasAction(fifth, "HOLD_SAFE"), "empty candidate set must select HOLD_SAFE");

      ubf::CognitionInput returning = NormalInput(5.0);
      returning.events = {"LOW_ENERGY_RETURN"};
      returning.flags["return_home_required"] = true;
      returning.values["home_latitude"] = 34.0;
      returning.values["home_longitude"] = -117.0;
      returning.values["home_altitude"] = 1800.0;
      returning.values["return_speed"] = 28.0;
      returning.attributes["home_target"] = "home-base";
      controller.Submit(returning);
      const ubf::DecisionTrace sixth = controller.Tick(5.0);
      Require(HasAction(sixth, "RETURN_HOME"), "return-home behavior must map to its one action");
      Require(!HasAction(sixth, "FOLLOW_ROUTE"), "return home must preempt route on mobility");
      Require(HasAction(sixth, "SEARCH_AREA") && HasAction(sixth, "REPORT_STATUS"),
              "return home must remain parallel with independent channels");
      Require(HasRelation(sixth, "PREEMPTS:RETURN_HOME->FOLLOW_ROUTE"),
              "declared return-home relation must be traceable");

      ubf::CognitionInput tracking = NormalInput(6.0);
      tracking.events = {"TARGET_TRACK_UPDATE"};
      tracking.flags["tracking_required"] = true;
      tracking.values["track_interval"] = 0.2;
      tracking.attributes["tracked_target"] = "target-1";
      tracking.capabilities.insert("target-track");
      controller.Submit(tracking);
      const ubf::DecisionTrace seventh = controller.Tick(6.0);
      Require(HasAction(seventh, "TRACK_TARGET"), "track behavior must map to track action");
      Require(!HasAction(seventh, "SEARCH_AREA"), "tracking must win the sensing conflict");
      Require(HasRelation(seventh, "COMPETES_WITH:TRACK_TARGET->SEARCH_AREA"),
              "sensing competition must be explicit in the trace");

      ubf::CognitionInput sharing = NormalInput(7.0);
      sharing.events = {"TARGET_INFO_READY"};
      sharing.flags["target_info_pending"] = true;
      sharing.values["share_interval"] = 0.5;
      sharing.attributes["peer_target"] = "uav-2";
      controller.Submit(sharing);
      const ubf::DecisionTrace eighth = controller.Tick(7.0);
      Require(HasAction(eighth, "SHARE_TARGET_INFO") && HasAction(eighth, "REPORT_STATUS"),
              "compatible communication actions must share channel capacity");
      Require(HasAction(eighth, "FOLLOW_ROUTE") && HasAction(eighth, "SEARCH_AREA"),
              "information sharing must remain parallel with flight and sensing");

      ubf::CognitionInput identifying = NormalInput(8.0);
      identifying.events = {"TARGET_DETECTED"};
      identifying.flags["in_search_area"] = false;
      identifying.flags["identification_required"] = true;
      identifying.values["identification_confidence"] = 0.8;
      identifying.attributes["detected_target"] = "target-1";
      identifying.capabilities.insert("target-identification");
      controller.Submit(identifying);
      const ubf::DecisionTrace ninth = controller.Tick(8.0);
      Require(HasAction(ninth, "IDENTIFY_TARGET"), "identified phase must emit exactly its matching action");
      Require(HasRelation(ninth, "PRECEDES:DETECT_TARGET->IDENTIFY_TARGET"),
              "detect-identify sequence relation must be traceable");

      ubf::CognitionInput disconnected = NormalInput(9.0);
      disconnected.events = {"LINK_LOST"};
      disconnected.currentTask = "NONE";
      disconnected.flags["route_available"] = false;
      disconnected.flags["in_search_area"] = false;
      disconnected.flags["communication_available"] = false;
      disconnected.flags["buffered_data_pending"] = true;
      disconnected.values["cache_duration"] = 30.0;
      disconnected.capabilities.insert("storage");
      controller.Submit(disconnected);
      const ubf::DecisionTrace tenth = controller.Tick(9.0);
      Require(tenth.selected.actions.size() == 1 && HasAction(tenth, "STORE_FORWARD_DATA"),
              "link loss must select the configured store-forward fallback");
      Require(HasRelation(tenth, "FALLBACK_FOR:STORE_FORWARD_DATA->SHARE_TARGET_INFO"),
              "communication fallback relation must be traceable");

      ubf::CognitionInput coordinating = NormalInput(10.0);
      coordinating.events = {"AREA_ASSIGNMENT_REQUIRED"};
      coordinating.flags["area_assignment_required"] = true;
      coordinating.attributes["group_target"] = "swarm-blue";
      coordinating.capabilities.insert("coordination");
      controller.Submit(coordinating);
      const ubf::DecisionTrace eleventh = controller.Tick(10.0);
      Require(HasAction(eleventh, "ASSIGN_AREA"),
              "group behavior must emit an assignment action instead of an actuator command");

      ubf::CognitionInput taskAssignment = NormalInput(11.0);
      taskAssignment.events = {"TASK_TARGET_ASSIGNED"};
      taskAssignment.flags["task_assignment_required"] = true;
      taskAssignment.attributes["group_target"] = "target-alpha";
      taskAssignment.capabilities.insert("coordination");
      controller.Submit(taskAssignment);
      const ubf::DecisionTrace twelfth = controller.Tick(11.0);
      Require(HasAction(twelfth, "ASSIGN_TASK_TARGET"),
              "automatic target assignment must emit its one matching coordination action");

      ubf::LearningConfig learning;
      learning.enabled = true;
      learning.epsilon = 0.0;
      ubf::Controller learned(config, learning, "");
      learned.Submit(NormalInput(0.0));
      const ubf::DecisionTrace learnedFirst = learned.Tick(0.0);
      for (const auto& action : learnedFirst.selected.actions)
      {
         ubf::ExecutionFeedback feedback;
         feedback.actionId = action.actionId;
         feedback.status = ubf::ActionStatus::Executing;
         feedback.reward = action.successReward;
         learned.ReportExecution(feedback);
      }
      ubf::CognitionInput learnedThreat = NormalInput(1.0);
      learnedThreat.flags["collision_threat"] = true;
      learned.Submit(learnedThreat);
      const ubf::DecisionTrace learnedSecond = learned.Tick(1.0);
      Require(learned.LearningEntryCount() > 0, "Q-learning must update executed actions only");
      Require(HasAction(learnedSecond, "AVOID_COLLISION") && !HasAction(learnedSecond, "FOLLOW_ROUTE"),
              "learning must not bypass collision preemption or mobility constraints");
      Require(!learnedSecond.learningDecisions.empty(), "learning update must be traceable");

      // A new code-backed leaf can be injected without changing Controller, ActionSet or Arbiter.
      ubf::BehaviorSet extension;
      ubf::CompositeBehavior custom("CUSTOM_DOMAIN");
      custom.Add(ubf::LeafBehavior("CUSTOM_HEARTBEAT", [](const ubf::StateSnapshot& state,
                                                            ubf::ActionSuggestion& suggestion,
                                                            std::string& rejection)
      {
         if (state.currentGoal != "CUSTOM_GOAL")
         {
            rejection = "goal-mismatch";
            return false;
         }
         suggestion.templateId = "REPORT_STATUS";
         suggestion.semanticType = "COMMUNICATION";
         suggestion.targetId = "test-target";
         suggestion.intent = "extension-proof";
         suggestion.recommendation = 1;
         return true;
      }));
      extension.Add(std::move(custom));
      ubf::Controller extended(config, std::move(extension));
      ubf::CognitionInput customInput = NormalInput(0.0);
      customInput.currentGoal = "CUSTOM_GOAL";
      extended.Submit(customInput);
      const ubf::DecisionTrace extensionTrace = extended.Tick(0.0);
      Require(HasAction(extensionTrace, "REPORT_STATUS"),
              "injected behavior must run without a Controller change");

      TestPaperUbf();

      std::cout << "-PASS- UBF core: configurable X-B-A-Arbiter-Controller closed loop and extension seam\n";
      return EXIT_SUCCESS;
   }
   catch (const std::exception& error)
   {
      std::cerr << "-FAIL- UBF core: " << error.what() << '\n';
      return EXIT_FAILURE;
   }
}
