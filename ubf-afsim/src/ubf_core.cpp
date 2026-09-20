#include "ubf_core.hpp"

#include "tinyxml2.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace ubf
{
namespace
{

struct Predicate
{
   std::string source;
   std::string key;
   std::string operation;
   std::string expected;
};

struct RuleDefinition
{
   std::string templateId;
   std::string semanticType;
   std::string intent;
   std::string target;
   std::string targetSource;
   int recommendation = 0;
   std::vector<Predicate> predicates;
};

std::string RequiredAttribute(const tinyxml2::XMLElement& element, const char* name)
{
   const char* value = element.Attribute(name);
   if ((value == nullptr) || (*value == '\0'))
   {
      throw std::runtime_error(std::string("missing XML attribute '") + name + "'");
   }
   return value;
}

std::string OptionalAttribute(const tinyxml2::XMLElement& element, const char* name)
{
   const char* value = element.Attribute(name);
   return value == nullptr ? std::string() : std::string(value);
}

std::string Join(const std::vector<std::string>& values)
{
   std::ostringstream out;
   for (std::size_t index = 0; index < values.size(); ++index)
   {
      if (index != 0) { out << ','; }
      out << values[index];
   }
   return out.str();
}

template<class T, class Formatter>
std::string JoinFormatted(const std::vector<T>& values, Formatter formatter)
{
   std::vector<std::string> text;
   text.reserve(values.size());
   for (const auto& value : values) { text.push_back(formatter(value)); }
   return Join(text);
}

bool BetterSuggestion(const ActionSuggestion& left, const ActionSuggestion& right)
{
   if (left.recommendation != right.recommendation)
   {
      return left.recommendation > right.recommendation;
   }
   if (left.templateId != right.templateId) { return left.templateId < right.templateId; }
   return left.behaviorId < right.behaviorId;
}

bool BetterCandidate(const CandidateAction& left, const CandidateAction& right)
{
   if (left.selectionScore != right.selectionScore)
   {
      return left.selectionScore > right.selectionScore;
   }
   if (left.effectivePriority != right.effectivePriority)
   {
      return left.effectivePriority > right.effectivePriority;
   }
   if (left.stableOrder != right.stableOrder) { return left.stableOrder < right.stableOrder; }
   return left.actionId < right.actionId;
}

bool ParseBool(const std::string& text, bool& value)
{
   if (text == "true" || text == "1") { value = true; return true; }
   if (text == "false" || text == "0") { value = false; return true; }
   return false;
}

bool LearningLabelMatches(const std::string& labels, const std::string& target)
{
   std::size_t begin = 0;
   while (begin <= labels.size())
   {
      const std::size_t end = labels.find('|', begin);
      if (labels.substr(begin, end - begin) == target) { return true; }
      if (end == std::string::npos) { break; }
      begin = end + 1;
   }
   return false;
}

bool CompareText(const std::string& actual, const std::string& operation, const std::string& expected)
{
   if (operation == "eq") { return actual == expected; }
   if (operation == "ne") { return actual != expected; }
   throw std::runtime_error("unsupported text condition operator: " + operation);
}

bool EvaluatePredicate(const Predicate& rule, const StateSnapshot& state)
{
   if (rule.source == "task") { return CompareText(state.currentTask, rule.operation, rule.expected); }
   if (rule.source == "goal") { return CompareText(state.currentGoal, rule.operation, rule.expected); }
   if (rule.source == "attribute")
   {
      const auto found = state.attributes.find(rule.key);
      return found != state.attributes.end() && CompareText(found->second, rule.operation, rule.expected);
   }
   if (rule.source == "flag")
   {
      bool expected = false;
      if (!ParseBool(rule.expected, expected))
      {
         throw std::runtime_error("flag condition value must be true or false");
      }
      const bool equal = state.Flag(rule.key) == expected;
      return rule.operation == "ne" ? !equal : equal;
   }
   if (rule.source == "event" || rule.source == "capability")
   {
      const bool present = rule.source == "event"
         ? std::find(state.events.begin(), state.events.end(), rule.expected) != state.events.end()
         : state.capabilities.find(rule.expected) != state.capabilities.end();
      return rule.operation == "absent" ? !present : present;
   }
   if (rule.source == "value")
   {
      const auto found = state.values.find(rule.key);
      if (found == state.values.end() || !std::isfinite(found->second)) { return false; }
      std::size_t parsed = 0;
      const double expected = std::stod(rule.expected, &parsed);
      if (parsed != rule.expected.size()) { throw std::runtime_error("invalid numeric condition value"); }
      if (rule.operation == "eq") { return found->second == expected; }
      if (rule.operation == "lt") { return found->second < expected; }
      if (rule.operation == "lte") { return found->second <= expected; }
      if (rule.operation == "gt") { return found->second > expected; }
      if (rule.operation == "gte") { return found->second >= expected; }
      throw std::runtime_error("unsupported numeric condition operator: " + rule.operation);
   }
   throw std::runtime_error("unsupported condition source: " + rule.source);
}

bool Conflicts(const CandidateAction& candidate,
               const std::map<std::string, ResourceClaim>& allocated,
               std::string& reason)
{
   for (const auto& claim : candidate.resourceClaims)
   {
      const auto existing = allocated.find(claim.resourceId);
      if (existing == allocated.end()) { continue; }
      if (claim.mode == AccessMode::Exclusive || existing->second.mode == AccessMode::Exclusive)
      {
         reason = claim.resourceId + ":exclusive-conflict";
         return true;
      }
      if (claim.amount + existing->second.amount > 1.0 + 1.0e-9)
      {
         reason = claim.resourceId + ":shared-capacity-exceeded";
         return true;
      }
   }
   return false;
}

} // namespace

bool StateSnapshot::Flag(const std::string& name, bool fallback) const
{
   const auto found = flags.find(name);
   return found == flags.end() ? fallback : found->second;
}

std::string ToString(ActionStatus status)
{
   switch (status)
   {
   case ActionStatus::Proposed: return "PROPOSED";
   case ActionStatus::Feasible: return "FEASIBLE";
   case ActionStatus::Executing: return "EXECUTING";
   case ActionStatus::Succeeded: return "SUCCEEDED";
   case ActionStatus::Failed: return "FAILED";
   case ActionStatus::Cancelled: return "CANCELLED";
   }
   return "UNKNOWN";
}

std::string DecisionTrace::ToLine() const
{
   const auto suggestionText = JoinFormatted(suggestions, [](const ActionSuggestion& item)
   {
      return item.behaviorId + "->" + item.templateId;
   });
   const auto candidateText = JoinFormatted(candidates, [](const CandidateAction& item)
   {
      return item.actionId + "@" + std::to_string(item.effectivePriority);
   });
   const auto selectedText = JoinFormatted(selected.actions, [](const CandidateAction& item)
   {
      return item.actionId + ":" + item.standardActionType;
   });
   const auto feedbackText = JoinFormatted(feedback, [](const ExecutionFeedback& item)
   {
      return item.actionId + ":" + ToString(item.status) + ":" + item.detail;
   });
   std::ostringstream out;
   out << std::fixed << std::setprecision(2)
       << "TRACE|time=" << time << "|agent=" << agentId
       << "|events=" << Join(events)
       << "|active=" << Join(activeBehaviors)
       << "|relations=" << Join(behaviorRelations)
       << "|local=" << Join(localDecisions)
       << "|suggestions=" << suggestionText
       << "|candidates=" << candidateText
       << "|behavior_rejected=" << Join(behaviorRejections)
       << "|action_rejected=" << Join(actionRejections)
       << "|learning=" << Join(learningDecisions)
       << "|resources=" << Join(resourceDecisions)
       << "|selected=" << selectedText
       << "|feedback=" << feedbackText;
   return out.str();
}

LeafBehavior::LeafBehavior(std::string id, Evaluator evaluator)
   : mId(std::move(id)), mEvaluator(std::move(evaluator))
{
   if (!mEvaluator) { throw std::runtime_error("leaf behavior requires an evaluator"); }
}

bool LeafBehavior::Evaluate(const StateSnapshot& state,
                            ActionSuggestion& suggestion,
                            DecisionTrace& trace) const
{
   std::string rejection;
   if (!mEvaluator(state, suggestion, rejection))
   {
      trace.behaviorRejections.push_back(mId + ":" + rejection);
      return false;
   }
   suggestion.behaviorId = mId;
   trace.activeBehaviors.push_back(mId);
   return true;
}

const std::string& LeafBehavior::Id() const { return mId; }

CompositeBehavior::CompositeBehavior(std::string id, CompositePolicy policy)
   : mId(std::move(id)), mPolicy(policy)
{
}

void CompositeBehavior::Add(LeafBehavior child) { mChildren.push_back(std::move(child)); }

void CompositeBehavior::Evaluate(const StateSnapshot& state,
                                 std::vector<ActionSuggestion>& suggestions,
                                 DecisionTrace& trace) const
{
   std::vector<ActionSuggestion> local;
   for (const auto& child : mChildren)
   {
      ActionSuggestion suggestion;
      if (child.Evaluate(state, suggestion, trace)) { local.push_back(std::move(suggestion)); }
   }
   if (local.empty())
   {
      trace.behaviorRejections.push_back(mId + ":no-active-child");
      return;
   }
   std::sort(local.begin(), local.end(), BetterSuggestion);
   if (mPolicy == CompositePolicy::Best)
   {
      trace.localDecisions.push_back(mId + ":BEST:" + local.front().behaviorId);
      suggestions.push_back(local.front());
      return;
   }
   trace.localDecisions.push_back(mId + ":RANKED:" +
      JoinFormatted(local, [](const ActionSuggestion& item) { return item.behaviorId; }));
   suggestions.insert(suggestions.end(), local.begin(), local.end());
}

void BehaviorSet::LoadXml(const std::string& path)
{
   tinyxml2::XMLDocument document;
   if (document.LoadFile(path.c_str()) != tinyxml2::XML_SUCCESS)
   {
      throw std::runtime_error("cannot load behavior model XML: " + path + " (" + document.ErrorStr() + ")");
   }
   const tinyxml2::XMLElement* root = document.FirstChildElement("ubf-model");
   const tinyxml2::XMLElement* behaviors = root == nullptr ? nullptr : root->FirstChildElement("behaviors");
   if (behaviors == nullptr) { throw std::runtime_error("UBF XML must contain ubf-model/behaviors"); }

   mBehaviors.clear();
   mDefinitions.clear();
   mRelations.clear();
   std::set<std::string> behaviorIds;
   for (const tinyxml2::XMLElement* composite = behaviors->FirstChildElement("composite");
        composite != nullptr; composite = composite->NextSiblingElement("composite"))
   {
      const std::string policyText = OptionalAttribute(*composite, "policy");
      const CompositePolicy policy = policyText == "RANKED" ? CompositePolicy::Ranked : CompositePolicy::Best;
      if (!policyText.empty() && policyText != "BEST" && policyText != "RANKED")
      {
         throw std::runtime_error("invalid composite policy: " + policyText);
      }
      CompositeBehavior item(RequiredAttribute(*composite, "id"), policy);
      bool hasLeaf = false;
      for (const tinyxml2::XMLElement* leaf = composite->FirstChildElement("leaf");
           leaf != nullptr; leaf = leaf->NextSiblingElement("leaf"))
      {
         hasLeaf = true;
         const std::string leafId = RequiredAttribute(*leaf, "id");
         if (!behaviorIds.insert(leafId).second)
         {
            throw std::runtime_error("duplicate behavior: " + leafId);
         }
         RuleDefinition definition;
         definition.templateId = RequiredAttribute(*leaf, "template");
         definition.semanticType = RequiredAttribute(*leaf, "semantic-type");
         definition.intent = RequiredAttribute(*leaf, "intent");
         definition.target = OptionalAttribute(*leaf, "target");
         definition.targetSource = OptionalAttribute(*leaf, "target-source");
         definition.recommendation = leaf->IntAttribute("recommendation", 0);
         Definition descriptor;
         descriptor.id = leafId;
         descriptor.templateId = definition.templateId;
         descriptor.semanticType = definition.semanticType;
         descriptor.recommendation = definition.recommendation;
         mDefinitions.push_back(std::move(descriptor));
         for (const tinyxml2::XMLElement* when = leaf->FirstChildElement("when");
              when != nullptr; when = when->NextSiblingElement("when"))
         {
            Predicate predicate;
            predicate.source = RequiredAttribute(*when, "source");
            predicate.key = OptionalAttribute(*when, "key");
            predicate.operation = OptionalAttribute(*when, "op");
            predicate.expected = RequiredAttribute(*when, "value");
            if (predicate.operation.empty())
            {
               predicate.operation = predicate.source == "event" || predicate.source == "capability" ? "present" : "eq";
            }
            definition.predicates.push_back(std::move(predicate));
         }
         item.Add(LeafBehavior(leafId, [definition](const StateSnapshot& state,
                                                    ActionSuggestion& suggestion,
                                                    std::string& rejection)
         {
            for (const auto& predicate : definition.predicates)
            {
               if (!EvaluatePredicate(predicate, state))
               {
                  rejection = "condition-false:" + predicate.source;
                  if (!predicate.key.empty()) { rejection += ":" + predicate.key; }
                  return false;
               }
            }
            suggestion.templateId = definition.templateId;
            suggestion.semanticType = definition.semanticType;
            suggestion.intent = definition.intent;
            suggestion.recommendation = definition.recommendation;
            suggestion.targetId = definition.target;
            if (!definition.targetSource.empty())
            {
               const auto found = state.attributes.find(definition.targetSource);
               if (found == state.attributes.end())
               {
                  rejection = "missing-target-source:" + definition.targetSource;
                  return false;
               }
               suggestion.targetId = found->second;
            }
            return true;
         }));
      }
      if (!hasLeaf) { throw std::runtime_error("composite behavior has no leaf"); }
      mBehaviors.push_back(std::move(item));
   }
   if (mBehaviors.empty()) { throw std::runtime_error("UBF XML defines no composite behavior"); }

   const tinyxml2::XMLElement* relations = root->FirstChildElement("behavior-relations");
   if (relations == nullptr) { return; }
   const std::set<std::string> supported = {
      "PREEMPTS", "COMPETES_WITH", "PARALLEL_WITH", "PRECEDES", "FALLBACK_FOR"
   };
   for (const tinyxml2::XMLElement* element = relations->FirstChildElement("relation");
        element != nullptr; element = element->NextSiblingElement("relation"))
   {
      Relation relation;
      relation.type = RequiredAttribute(*element, "type");
      relation.from = RequiredAttribute(*element, "from");
      relation.to = RequiredAttribute(*element, "to");
      relation.resourceId = OptionalAttribute(*element, "resource");
      if (supported.find(relation.type) == supported.end())
      {
         throw std::runtime_error("unsupported behavior relation: " + relation.type);
      }
      if (relation.from == relation.to || behaviorIds.find(relation.from) == behaviorIds.end() ||
          behaviorIds.find(relation.to) == behaviorIds.end())
      {
         throw std::runtime_error("invalid behavior relation: " + relation.from + "->" + relation.to);
      }
      if ((relation.type == "PREEMPTS" || relation.type == "COMPETES_WITH") && relation.resourceId.empty())
      {
         throw std::runtime_error("resource relation requires a resource: " + relation.from + "->" + relation.to);
      }
      mRelations.push_back(std::move(relation));
   }
}

void BehaviorSet::Add(CompositeBehavior behavior) { mBehaviors.push_back(std::move(behavior)); }

void BehaviorSet::Evaluate(const StateSnapshot& state,
                           std::vector<ActionSuggestion>& suggestions,
                           DecisionTrace& trace) const
{
   for (const auto& behavior : mBehaviors) { behavior.Evaluate(state, suggestions, trace); }
   const std::set<std::string> active(trace.activeBehaviors.begin(), trace.activeBehaviors.end());
   for (const auto& relation : mRelations)
   {
      const bool fromActive = active.find(relation.from) != active.end();
      const bool toActive = active.find(relation.to) != active.end();
      const bool relevant = relation.type == "PRECEDES" ? toActive :
                            relation.type == "FALLBACK_FOR" ? fromActive : fromActive && toActive;
      if (relevant)
      {
         std::string text = relation.type + ":" + relation.from + "->" + relation.to;
         if (!relation.resourceId.empty()) { text += "@" + relation.resourceId; }
         trace.behaviorRelations.push_back(std::move(text));
      }
   }
}

void ActionSet::LoadXml(const std::string& path)
{
   tinyxml2::XMLDocument document;
   if (document.LoadFile(path.c_str()) != tinyxml2::XML_SUCCESS)
   {
      throw std::runtime_error("cannot load action knowledge XML: " + path + " (" + document.ErrorStr() + ")");
   }
   const tinyxml2::XMLElement* root = document.FirstChildElement("ubf-model");
   const tinyxml2::XMLElement* actions = root == nullptr ? nullptr : root->FirstChildElement("actions");
   if (actions == nullptr) { throw std::runtime_error("UBF XML must contain ubf-model/actions"); }

   mTemplates.clear();
   for (const tinyxml2::XMLElement* element = actions->FirstChildElement("action");
        element != nullptr; element = element->NextSiblingElement("action"))
   {
      Template item;
      item.id = RequiredAttribute(*element, "id");
      item.semanticType = RequiredAttribute(*element, "semantic-type");
      item.standardActionType = RequiredAttribute(*element, "afsim-type");
      item.capability = RequiredAttribute(*element, "capability");
      item.learningLabel = OptionalAttribute(*element, "learning-label");
      if (item.learningLabel.empty()) { item.learningLabel = item.id; }
      item.targetRequired = element->BoolAttribute("target-required", false);
      item.stableOrder = element->IntAttribute("order", 0);
      item.basePriority = element->IntAttribute("base-priority", 0);
      item.successReward = element->DoubleAttribute("reward", 0.05);
      item.validFor = element->DoubleAttribute("valid-for", 1.0);
      if (item.validFor <= 0.0) { throw std::runtime_error("action has non-positive valid-for: " + item.id); }

      for (const tinyxml2::XMLElement* parameter = element->FirstChildElement("parameter");
           parameter != nullptr; parameter = parameter->NextSiblingElement("parameter"))
      {
         ParameterRule rule;
         rule.name = RequiredAttribute(*parameter, "name");
         rule.source = RequiredAttribute(*parameter, "source");
         rule.unit = RequiredAttribute(*parameter, "unit");
         if (parameter->QueryDoubleAttribute("min", &rule.minimum) != tinyxml2::XML_SUCCESS ||
             parameter->QueryDoubleAttribute("max", &rule.maximum) != tinyxml2::XML_SUCCESS ||
             rule.minimum > rule.maximum)
         {
            throw std::runtime_error("invalid parameter range in action: " + item.id);
         }
         item.parameters.push_back(std::move(rule));
      }
      for (const tinyxml2::XMLElement* resource = element->FirstChildElement("resource");
           resource != nullptr; resource = resource->NextSiblingElement("resource"))
      {
         ResourceClaim claim;
         claim.resourceId = RequiredAttribute(*resource, "id");
         const std::string mode = RequiredAttribute(*resource, "mode");
         if (mode == "EXCLUSIVE") { claim.mode = AccessMode::Exclusive; }
         else if (mode == "SHARED") { claim.mode = AccessMode::Shared; }
         else { throw std::runtime_error("invalid resource mode in action: " + item.id); }
         claim.amount = resource->DoubleAttribute("amount", 1.0);
         if (claim.amount <= 0.0 || claim.amount > 1.0)
         {
            throw std::runtime_error("invalid resource amount in action: " + item.id);
         }
         item.resourceClaims.push_back(std::move(claim));
      }
      if (item.resourceClaims.empty()) { throw std::runtime_error("action has no resource claim: " + item.id); }
      if (!mTemplates.emplace(item.id, item).second) { throw std::runtime_error("duplicate action: " + item.id); }
   }
   if (mTemplates.find("HOLD_SAFE") == mTemplates.end())
   {
      throw std::runtime_error("UBF XML must define HOLD_SAFE");
   }
}

bool ActionSet::Materialize(const ActionSuggestion& suggestion,
                            const StateSnapshot& state,
                            CandidateAction& candidate,
                            std::string& rejectionReason) const
{
   const auto found = mTemplates.find(suggestion.templateId);
   if (found == mTemplates.end())
   {
      rejectionReason = suggestion.behaviorId + ":unknown-template:" + suggestion.templateId;
      return false;
   }
   const Template& item = found->second;
   if (item.semanticType != suggestion.semanticType)
   {
      rejectionReason = suggestion.behaviorId + ":semantic-mismatch";
      return false;
   }
   if (state.capabilities.find(item.capability) == state.capabilities.end())
   {
      rejectionReason = suggestion.behaviorId + ":missing-capability:" + item.capability;
      return false;
   }
   if (item.targetRequired && suggestion.targetId.empty())
   {
      rejectionReason = suggestion.behaviorId + ":missing-target";
      return false;
   }

   candidate.actionId = item.id + "@" + suggestion.behaviorId;
   if (!suggestion.targetId.empty()) { candidate.actionId += "@" + suggestion.targetId; }
   candidate.sourceBehaviorId = suggestion.behaviorId;
   candidate.templateId = item.id;
   candidate.semanticType = suggestion.semanticType;
   candidate.standardActionType = item.standardActionType;
   candidate.learningLabel = item.learningLabel;
   candidate.targetId = suggestion.targetId;
   candidate.stableOrder = item.stableOrder;
   candidate.basePriority = item.basePriority;
   candidate.effectivePriority = item.basePriority + suggestion.recommendation;
   candidate.selectionScore = candidate.effectivePriority;
   candidate.successReward = item.successReward;
   candidate.validUntil = state.time + item.validFor;
   candidate.resourceClaims = item.resourceClaims;

   for (const auto& rule : item.parameters)
   {
      const auto value = state.values.find(rule.source);
      if (value == state.values.end() || !std::isfinite(value->second))
      {
         rejectionReason = suggestion.behaviorId + ":missing-or-invalid-state:" + rule.source;
         return false;
      }
      if (value->second < rule.minimum || value->second > rule.maximum)
      {
         rejectionReason = suggestion.behaviorId + ":out-of-range:" + rule.source;
         return false;
      }
      candidate.parameters.emplace(rule.name, value->second);
   }
   candidate.status = ActionStatus::Feasible;
   return true;
}

ExecutableActionSet Arbiter::Select(std::vector<CandidateAction>& candidates, DecisionTrace& trace) const
{
   std::sort(candidates.begin(), candidates.end(), BetterCandidate);
   std::map<std::string, ResourceClaim> allocated;
   ExecutableActionSet result;
   for (auto& candidate : candidates)
   {
      std::string conflict;
      if (Conflicts(candidate, allocated, conflict))
      {
         candidate.status = ActionStatus::Cancelled;
         candidate.rejectionReason = conflict;
         trace.resourceDecisions.push_back(candidate.actionId + ":REJECT:" + conflict);
         continue;
      }
      candidate.status = ActionStatus::Executing;
      for (const auto& claim : candidate.resourceClaims)
      {
         auto existing = allocated.find(claim.resourceId);
         if (existing == allocated.end()) { allocated.emplace(claim.resourceId, claim); }
         else { existing->second.amount += claim.amount; }
         trace.resourceDecisions.push_back(candidate.actionId + ":ALLOCATE:" + claim.resourceId);
      }
      result.actions.push_back(candidate);
   }
   return result;
}

Controller::Controller(const std::string& modelPath)
{
   mBehaviors.LoadXml(modelPath);
   mActionSet.LoadXml(modelPath);
   ValidateModel();
}

Controller::Controller(const std::string& modelPath,
                       LearningConfig learning,
                       std::string qTablePath)
   : mLearning(learning),
     mQTablePath(std::move(qTablePath)),
     mRandom(mLearning.seed)
{
   if (mLearning.alpha <= 0.0 || mLearning.alpha > 1.0 ||
       mLearning.gamma < 0.0 || mLearning.gamma > 1.0 ||
       mLearning.epsilon < 0.0 || mLearning.epsilon > 1.0 || mLearning.weight < 0.0)
   {
      throw std::runtime_error("invalid Q-learning configuration");
   }
   mBehaviors.LoadXml(modelPath);
   mActionSet.LoadXml(modelPath);
   ValidateModel();
   if (mLearning.enabled) { LoadQTable(); }
}

Controller::Controller(const std::string& modelPath, BehaviorSet behaviors)
   : mBehaviors(std::move(behaviors))
{
   mActionSet.LoadXml(modelPath);
   ValidateModel();
}

void Controller::LoadQTable()
{
   if (mQTablePath.empty()) { return; }
   std::ifstream input(mQTablePath);
   if (!input) { return; }
   std::string state;
   std::string action;
   double value = 0.0;
   while (input >> std::quoted(state) >> std::quoted(action) >> value)
   {
      if (std::isfinite(value)) { mQValues[std::make_pair(state, action)] = value; }
   }
}

void Controller::SaveQTable() const
{
   if (!mLearning.enabled || !mLearning.updateEnabled || mQTablePath.empty()) { return; }
   std::ofstream output(mQTablePath, std::ios::trunc);
   if (!output) { throw std::runtime_error("cannot save Q table: " + mQTablePath); }
   output << std::setprecision(17);
   for (const auto& item : mQValues)
   {
      output << std::quoted(item.first.first) << ' ' << std::quoted(item.first.second)
             << ' ' << item.second << '\n';
   }
}

std::string Controller::LearningStateKey(const StateSnapshot& state,
                                         const std::vector<CandidateAction>& candidates) const
{
   std::set<std::string> active;
   for (const auto& candidate : candidates) { active.insert(candidate.sourceBehaviorId); }
   std::vector<std::string> names(active.begin(), active.end());
   return state.currentTask + "/" + Join(names);
}

void Controller::UpdateLearning(const std::string& nextState,
                                const std::vector<CandidateAction>& nextCandidates,
                                DecisionTrace& trace)
{
   if (!mLearning.enabled || !mLearning.updateEnabled || mPreviousLearningState.empty()) { return; }
   double maxNext = 0.0;
   for (const auto& candidate : nextCandidates)
   {
      const auto found = mQValues.find(std::make_pair(nextState, candidate.templateId));
      if (found != mQValues.end()) { maxNext = std::max(maxNext, found->second); }
   }
   for (const auto& previous : mPreviousLearningActions)
   {
      const auto reported = mReportedFeedback.find(previous.first);
      double reward = 0.0;
      if (reported != mReportedFeedback.end())
      {
         reward = reported->second.reward;
         if (reward == 0.0)
         {
            if (reported->second.status == ActionStatus::Succeeded) { reward = 1.0; }
            else if (reported->second.status == ActionStatus::Failed) { reward = -1.0; }
            else if (reported->second.status == ActionStatus::Cancelled) { reward = -0.25; }
            else if (reported->second.status == ActionStatus::Executing) { reward = 0.05; }
         }
      }
      if (!mPreviousLearningTarget.empty())
      {
         reward = LearningLabelMatches(previous.second.second, mPreviousLearningTarget) ? 1.0 : -0.05;
         if (reported != mReportedFeedback.end() && reported->second.status == ActionStatus::Failed)
         {
            reward = -1.0;
         }
      }
      const auto key = std::make_pair(mPreviousLearningState, previous.second.first);
      const double oldValue = mQValues[key];
      const double learned = oldValue + mLearning.alpha * (reward + mLearning.gamma * maxNext - oldValue);
      // ponytail: cap keeps a minimal tabular learner from overwhelming XML priorities; revisit for normalized rewards.
      mQValues[key] = std::max(-20.0, std::min(20.0, learned));
      std::ostringstream decision;
      decision << previous.second.first << ":UPDATE:" << std::setprecision(4) << oldValue
               << "->" << mQValues[key] << ":R=" << reward;
      trace.learningDecisions.push_back(decision.str());
   }
}

void Controller::ApplyLearning(const std::string& state,
                               std::vector<CandidateAction>& candidates,
                               DecisionTrace& trace)
{
   if (!mLearning.enabled) { return; }
   trace.learningDecisions.push_back("STATE=" + state);
   for (auto& candidate : candidates)
   {
      const double q = mQValues[std::make_pair(state, candidate.templateId)];
      candidate.selectionScore = candidate.effectivePriority + mLearning.weight * q;
      std::ostringstream decision;
      decision << candidate.templateId << ":Q=" << std::setprecision(4) << q;
      trace.learningDecisions.push_back(decision.str());
   }

   std::uniform_real_distribution<double> probability(0.0, 1.0);
   if (candidates.size() > 1 && probability(mRandom) < mLearning.epsilon)
   {
      std::uniform_int_distribution<std::size_t> choice(0, candidates.size() - 1);
      CandidateAction& explored = candidates[choice(mRandom)];
      explored.selectionScore += mLearning.weight * 21.0;
      trace.learningDecisions.push_back("EXPLORE=" + explored.templateId);
   }

   for (const auto& relation : mBehaviors.mRelations)
   {
      if (relation.type != "PREEMPTS") { continue; }
      CandidateAction* from = nullptr;
      CandidateAction* to = nullptr;
      for (auto& candidate : candidates)
      {
         if (candidate.sourceBehaviorId == relation.from) { from = &candidate; }
         if (candidate.sourceBehaviorId == relation.to) { to = &candidate; }
      }
      if (from != nullptr && to != nullptr && from->selectionScore <= to->selectionScore)
      {
         from->selectionScore = to->selectionScore + 0.001;
         trace.learningDecisions.push_back("CONSTRAINT=" + relation.from + ">" + relation.to);
      }
   }
}

void Controller::ValidateModel() const
{
   std::map<std::string, const BehaviorSet::Definition*> definitions;
   std::set<std::string> mappedTemplates;
   for (const auto& behavior : mBehaviors.mDefinitions)
   {
      const auto action = mActionSet.mTemplates.find(behavior.templateId);
      if (action == mActionSet.mTemplates.end())
      {
         throw std::runtime_error("behavior " + behavior.id + " references unknown action " + behavior.templateId);
      }
      if (action->second.semanticType != behavior.semanticType)
      {
         throw std::runtime_error("behavior-action semantic mismatch: " + behavior.id + "->" + behavior.templateId);
      }
      if (!mappedTemplates.insert(behavior.templateId).second)
      {
         throw std::runtime_error("action template is mapped by multiple behaviors: " + behavior.templateId);
      }
      definitions.emplace(behavior.id, &behavior);
   }
   if (!definitions.empty())
   {
      for (const auto& action : mActionSet.mTemplates)
      {
         if (action.first != "HOLD_SAFE" && mappedTemplates.find(action.first) == mappedTemplates.end())
         {
            throw std::runtime_error("action template has no matching behavior: " + action.first);
         }
      }
   }

   const auto templateFor = [&](const std::string& behaviorId) -> const ActionSet::Template&
   {
      const auto behavior = definitions.find(behaviorId);
      if (behavior == definitions.end()) { throw std::runtime_error("missing behavior definition: " + behaviorId); }
      return mActionSet.mTemplates.at(behavior->second->templateId);
   };
   const auto claimFor = [](const ActionSet::Template& action,
                            const std::string& resourceId) -> const ResourceClaim*
   {
      for (const auto& claim : action.resourceClaims)
      {
         if (claim.resourceId == resourceId) { return &claim; }
      }
      return nullptr;
   };

   for (const auto& relation : mBehaviors.mRelations)
   {
      const ActionSet::Template& from = templateFor(relation.from);
      const ActionSet::Template& to = templateFor(relation.to);
      if (relation.type == "PREEMPTS" || relation.type == "COMPETES_WITH")
      {
         if (claimFor(from, relation.resourceId) == nullptr || claimFor(to, relation.resourceId) == nullptr)
         {
            throw std::runtime_error("behavior relation does not match action resources: " +
                                     relation.from + "->" + relation.to);
         }
      }
      if (relation.type == "PREEMPTS")
      {
         const int fromPriority = from.basePriority + definitions.at(relation.from)->recommendation;
         const int toPriority = to.basePriority + definitions.at(relation.to)->recommendation;
         if (fromPriority <= toPriority)
         {
            throw std::runtime_error("preempting behavior must have higher priority: " +
                                     relation.from + "->" + relation.to);
         }
      }
      if (relation.type == "PARALLEL_WITH")
      {
         for (const auto& left : from.resourceClaims)
         {
            const ResourceClaim* right = claimFor(to, left.resourceId);
            if (right == nullptr) { continue; }
            if (left.mode == AccessMode::Exclusive || right->mode == AccessMode::Exclusive ||
                left.amount + right->amount > 1.0 + 1.0e-9)
            {
               throw std::runtime_error("parallel behaviors have incompatible action resources: " +
                                        relation.from + "->" + relation.to);
            }
         }
      }
   }
}

void Controller::Submit(CognitionInput input)
{
   auto found = mPending.find(input.time);
   if (found == mPending.end())
   {
      mPending.emplace(input.time, std::move(input));
      return;
   }
   std::set<std::string> events(found->second.events.begin(), found->second.events.end());
   events.insert(input.events.begin(), input.events.end());
   input.events.assign(events.begin(), events.end());
   found->second = std::move(input);
}

void Controller::ReportExecution(ExecutionFeedback feedback)
{
   if (feedback.actionId.empty()) { throw std::runtime_error("execution feedback requires an action id"); }
   mReportedFeedback[feedback.actionId] = std::move(feedback);
}

StateSnapshot Controller::UpdateState(double time)
{
   auto selected = mPending.end();
   for (auto item = mPending.begin(); item != mPending.end() && item->first <= time; ++item) { selected = item; }
   if (selected != mPending.end())
   {
      mLastInput = selected->second;
      mPending.erase(mPending.begin(), std::next(selected));
      mHasState = true;
   }
   if (!mHasState) { throw std::runtime_error("controller ticked before cognition input"); }

   StateSnapshot state;
   static_cast<CognitionInput&>(state) = mLastInput;
   state.time = time;
   state.version = ++mStateVersion;
   mLastInput.events.clear();
   return state;
}

void Controller::UpdateFeedback(const std::vector<CandidateAction>& candidates,
                                const ExecutableActionSet& selected,
                                DecisionTrace& trace)
{
   std::set<std::string> candidateIds;
   std::set<std::string> selectedIds;
   for (const auto& item : candidates) { candidateIds.insert(item.actionId); }
   for (const auto& item : selected.actions) { selectedIds.insert(item.actionId); }

   for (const auto& previous : mExecuting)
   {
      const auto reported = mReportedFeedback.find(previous.first);
      if (reported != mReportedFeedback.end())
      {
         trace.feedback.push_back(reported->second);
         if (selectedIds.find(previous.first) != selectedIds.end()) { continue; }
      }
      ExecutionFeedback feedback;
      feedback.actionId = previous.first;
      if (selectedIds.find(previous.first) != selectedIds.end())
      {
         feedback.status = ActionStatus::Executing;
         feedback.detail = "continued";
      }
      else if (candidateIds.find(previous.first) != candidateIds.end())
      {
         feedback.status = ActionStatus::Cancelled;
         feedback.detail = "preempted";
      }
      else
      {
         feedback.status = ActionStatus::Succeeded;
         feedback.detail = "behavior-ended";
      }
      trace.feedback.push_back(std::move(feedback));
   }
   for (const auto& item : selected.actions)
   {
      if (mExecuting.find(item.actionId) == mExecuting.end())
      {
         ExecutionFeedback feedback;
         feedback.actionId = item.actionId;
         feedback.status = ActionStatus::Executing;
         feedback.detail = "accepted";
         trace.feedback.push_back(std::move(feedback));
      }
   }
   mReportedFeedback.clear();
   mExecuting.clear();
   for (const auto& item : selected.actions) { mExecuting.emplace(item.actionId, item); }
}

DecisionTrace Controller::Tick(double time)
{
   const StateSnapshot state = UpdateState(time);
   DecisionTrace trace;
   trace.time = time;
   trace.agentId = state.agentId;
   trace.events = state.events;
   if (trace.events.empty()) { trace.events.push_back("PERIODIC_TICK"); }

   mBehaviors.Evaluate(state, trace.suggestions, trace);
   for (const auto& suggestion : trace.suggestions)
   {
      CandidateAction candidate;
      std::string rejection;
      if (mActionSet.Materialize(suggestion, state, candidate, rejection))
      {
         trace.candidates.push_back(std::move(candidate));
      }
      else { trace.actionRejections.push_back(std::move(rejection)); }
   }
   const std::string learningState = LearningStateKey(state, trace.candidates);
   UpdateLearning(learningState, trace.candidates, trace);
   ApplyLearning(learningState, trace.candidates, trace);
   trace.selected = mArbiter.Select(trace.candidates, trace);
   if (trace.selected.actions.empty())
   {
      ActionSuggestion fallback;
      fallback.behaviorId = "CONTROLLER_FALLBACK";
      fallback.templateId = "HOLD_SAFE";
      fallback.semanticType = "NAVIGATION";
      fallback.intent = "safe-hold";
      CandidateAction candidate;
      std::string rejection;
      if (!mActionSet.Materialize(fallback, state, candidate, rejection))
      {
         throw std::runtime_error("HOLD_SAFE fallback is not executable: " + rejection);
      }
      std::vector<CandidateAction> fallbackCandidates(1, candidate);
      trace.selected = mArbiter.Select(fallbackCandidates, trace);
      trace.candidates.push_back(fallbackCandidates.front());
   }
   UpdateFeedback(trace.candidates, trace.selected, trace);
   if (mLearning.enabled)
   {
      mPreviousLearningState = learningState;
      const auto learningTarget = state.attributes.find("learning_target_action");
      mPreviousLearningTarget = learningTarget == state.attributes.end() ? "" : learningTarget->second;
      mPreviousLearningActions.clear();
      for (const auto& action : trace.selected.actions)
      {
         mPreviousLearningActions.emplace(action.actionId,
                                          std::make_pair(action.templateId, action.learningLabel));
      }
   }
   return trace;
}

namespace paper
{

namespace
{

void ValidateParameter(const std::string& name, double vote)
{
   if (name.empty()) { throw std::invalid_argument("paper UBF parameter name is empty"); }
   if (!std::isfinite(vote) || vote < 0.0)
   {
      throw std::invalid_argument("paper UBF parameter vote must be finite and non-negative");
   }
}

template<typename Parameter>
void SelectHigherVote(std::map<std::string, Parameter>& result,
                      const std::string& name,
                      const Parameter& candidate)
{
   const auto current = result.find(name);
   if (current == result.end() || candidate.vote > current->second.vote)
   {
      result[name] = candidate;
   }
}

} // namespace

void Action::SetNumber(std::string name, double value, double vote)
{
   ValidateParameter(name, vote);
   if (!std::isfinite(value)) { throw std::invalid_argument("paper UBF numeric parameter must be finite"); }
   numericParameters[std::move(name)] = {value, vote};
}

void Action::SetSymbol(std::string name, std::string value, double vote)
{
   ValidateParameter(name, vote);
   symbolicParameters[std::move(name)] = {std::move(value), vote};
}

bool Action::HasNumber(const std::string& name) const
{
   return numericParameters.find(name) != numericParameters.end();
}

bool Action::HasSymbol(const std::string& name) const
{
   return symbolicParameters.find(name) != symbolicParameters.end();
}

const NumericParameter& Action::Number(const std::string& name) const
{
   return numericParameters.at(name);
}

const SymbolicParameter& Action::Symbol(const std::string& name) const
{
   return symbolicParameters.at(name);
}

bool Action::Empty() const
{
   return sourceBehavior.empty() && numericParameters.empty() && symbolicParameters.empty() &&
          behaviorVote == 0.0;
}

void Arbiter::Add(Action action)
{
   if (!action.Empty()) { mCandidates.push_back(std::move(action)); }
}

Action Arbiter::Evaluate(ArbitrationPolicy policy)
{
   if (mCandidates.empty()) { return mHasPrevious ? mPrevious : Action{}; }
   switch (policy)
   {
      case ArbitrationPolicy::WinnerTakeAll: return WinnerTakeAll();
      case ArbitrationPolicy::ParameterFusion: return ParameterFusion();
      case ArbitrationPolicy::CombinedFusion: return CombinedFusion();
   }
   throw std::logic_error("unknown paper UBF arbitration policy");
}

Action Arbiter::Finish(Action result)
{
   mPrevious = result;
   mHasPrevious = true;
   mCandidates.clear();
   return result;
}

Action Arbiter::WinnerTakeAll()
{
   const Action* winner = &mCandidates.front();
   for (const auto& candidate : mCandidates)
   {
      // Strict comparison preserves the paper's first-added tie priority.
      if (candidate.behaviorVote > winner->behaviorVote) { winner = &candidate; }
   }
   return Finish(*winner);
}

Action Arbiter::ParameterFusion()
{
   Action result;
   result.sourceBehavior = "PARAMETER_FUSION";
   for (const auto& action : mCandidates)
   {
      for (const auto& item : action.numericParameters)
      {
         if (item.second.vote == 0.0) { continue; }
         SelectHigherVote(result.numericParameters, item.first, item.second);
         result.behaviorVote = std::max(result.behaviorVote, item.second.vote);
      }
      for (const auto& item : action.symbolicParameters)
      {
         if (item.second.vote == 0.0) { continue; }
         SelectHigherVote(result.symbolicParameters, item.first, item.second);
         result.behaviorVote = std::max(result.behaviorVote, item.second.vote);
      }
   }
   return Finish(std::move(result));
}

Action Arbiter::CombinedFusion()
{
   struct Accumulator
   {
      double weightedValue = 0.0;
      double weight = 0.0;
      double highestVote = 0.0;
   };

   std::map<std::string, Accumulator> numeric;
   Action result;
   result.sourceBehavior = "COMBINED_FUSION";
   for (const auto& action : mCandidates)
   {
      for (const auto& item : action.numericParameters)
      {
         if (item.second.vote == 0.0) { continue; }
         const double weight = std::max(0.5, item.second.vote);
         Accumulator& total = numeric[item.first];
         total.weightedValue += item.second.value * weight;
         total.weight += weight;
         total.highestVote = std::max(total.highestVote, item.second.vote);
         result.behaviorVote = std::max(result.behaviorVote, item.second.vote);
      }
      for (const auto& item : action.symbolicParameters)
      {
         if (item.second.vote == 0.0) { continue; }
         SelectHigherVote(result.symbolicParameters, item.first, item.second);
         result.behaviorVote = std::max(result.behaviorVote, item.second.vote);
      }
   }
   for (const auto& item : numeric)
   {
      result.numericParameters[item.first] = {
         item.second.weightedValue / item.second.weight,
         item.second.highestVote
      };
   }
   return Finish(std::move(result));
}

CompositeBehavior::CompositeBehavior(ArbitrationPolicy policy) : mPolicy(policy) {}

void CompositeBehavior::Add(Behavior behavior)
{
   if (!behavior) { throw std::invalid_argument("paper UBF child behavior is empty"); }
   mChildren.push_back(std::move(behavior));
}

void CompositeBehavior::SetPolicy(ArbitrationPolicy policy)
{
   mPolicy = policy;
}

Action CompositeBehavior::Generate(const StateSnapshot& state)
{
   for (const auto& child : mChildren) { mArbiter.Add(child(state)); }
   return mArbiter.Evaluate(mPolicy);
}

Controller::Controller(Behavior activeBehavior, Executor executor)
   : mActiveBehavior(std::move(activeBehavior)), mExecutor(std::move(executor))
{
   if (!mActiveBehavior) { throw std::invalid_argument("paper UBF active behavior is empty"); }
   if (!mExecutor) { throw std::invalid_argument("paper UBF executor is empty"); }
}

void Controller::SetBehavior(Behavior activeBehavior)
{
   if (!activeBehavior) { throw std::invalid_argument("paper UBF active behavior is empty"); }
   mActiveBehavior = std::move(activeBehavior);
}

Action Controller::Tick(const StateSnapshot& state)
{
   Action action = mActiveBehavior(state);
   mExecutor(action);
   return action;
}

} // namespace paper

} // namespace ubf
