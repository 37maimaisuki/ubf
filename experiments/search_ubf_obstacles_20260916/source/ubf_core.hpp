#pragma once

#include <functional>
#include <map>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace ubf
{

enum class AccessMode { Exclusive, Shared };
enum class ActionStatus { Proposed, Feasible, Executing, Succeeded, Failed, Cancelled };
enum class CompositePolicy { Best, Ranked };

struct CognitionInput
{
   double time = 0.0;
   std::string agentId;
   std::string currentGoal;
   std::string currentTask;
   std::vector<std::string> events;
   std::map<std::string, bool> flags;
   std::map<std::string, double> values;
   std::map<std::string, std::string> attributes;
   std::set<std::string> capabilities;
};

struct LearningConfig
{
   bool enabled = false;
   bool updateEnabled = true;
   double alpha = 0.2;
   double gamma = 0.9;
   double epsilon = 0.05;
   double weight = 0.25;
   unsigned seed = 1;
};

struct StateSnapshot : CognitionInput
{
   unsigned long version = 0;
   bool Flag(const std::string& name, bool fallback = false) const;
};

struct ActionSuggestion
{
   std::string behaviorId;
   std::string templateId;
   std::string semanticType;
   std::string targetId;
   std::string intent;
   int recommendation = 0;
};

struct ResourceClaim
{
   std::string resourceId;
   AccessMode mode = AccessMode::Exclusive;
   double amount = 1.0;
};

struct CandidateAction
{
   std::string actionId;
   std::string sourceBehaviorId;
   std::string templateId;
   std::string semanticType;
   std::string standardActionType;
   std::string learningLabel;
   std::string targetId;
   std::map<std::string, double> parameters;
   std::vector<ResourceClaim> resourceClaims;
   int stableOrder = 0;
   int basePriority = 0;
   int effectivePriority = 0;
   double selectionScore = 0.0;
   double successReward = 0.05;
   double validUntil = 0.0;
   ActionStatus status = ActionStatus::Proposed;
   std::string rejectionReason;
};

struct ExecutionFeedback
{
   std::string actionId;
   ActionStatus status = ActionStatus::Executing;
   std::string detail;
   double reward = 0.0;
};

struct ExecutableActionSet { std::vector<CandidateAction> actions; };

struct DecisionTrace
{
   double time = 0.0;
   std::string agentId;
   std::vector<std::string> events;
   std::vector<std::string> activeBehaviors;
   std::vector<std::string> behaviorRejections;
   std::vector<std::string> behaviorRelations;
   std::vector<std::string> localDecisions;
   std::vector<ActionSuggestion> suggestions;
   std::vector<CandidateAction> candidates;
   std::vector<std::string> actionRejections;
   std::vector<std::string> resourceDecisions;
   std::vector<std::string> learningDecisions;
   ExecutableActionSet selected;
   std::vector<ExecutionFeedback> feedback;

   std::string ToLine() const;
};

class LeafBehavior
{
public:
   using Evaluator = std::function<bool(const StateSnapshot&, ActionSuggestion&, std::string&)>;

   LeafBehavior(std::string id, Evaluator evaluator);
   bool Evaluate(const StateSnapshot& state, ActionSuggestion& suggestion, DecisionTrace& trace) const;
   const std::string& Id() const;

private:
   std::string mId;
   Evaluator mEvaluator;
};

class CompositeBehavior
{
public:
   CompositeBehavior(std::string id, CompositePolicy policy = CompositePolicy::Best);
   void Add(LeafBehavior child);
   void Evaluate(const StateSnapshot& state,
                 std::vector<ActionSuggestion>& suggestions,
                 DecisionTrace& trace) const;

private:
   std::string mId;
   CompositePolicy mPolicy;
   std::vector<LeafBehavior> mChildren;
};

class BehaviorSet
{
public:
   void LoadXml(const std::string& path);
   void Add(CompositeBehavior behavior);
   void Evaluate(const StateSnapshot& state,
                 std::vector<ActionSuggestion>& suggestions,
                 DecisionTrace& trace) const;

private:
   friend class Controller;
   struct Definition
   {
      std::string id;
      std::string templateId;
      std::string semanticType;
      int recommendation = 0;
   };
   struct Relation
   {
      std::string type;
      std::string from;
      std::string to;
      std::string resourceId;
   };

   std::vector<CompositeBehavior> mBehaviors;
   std::vector<Definition> mDefinitions;
   std::vector<Relation> mRelations;
};

class ActionSet
{
public:
   void LoadXml(const std::string& path);
   bool Materialize(const ActionSuggestion& suggestion,
                    const StateSnapshot& state,
                    CandidateAction& candidate,
                    std::string& rejectionReason) const;

private:
   friend class Controller;
   struct ParameterRule
   {
      std::string name;
      std::string source;
      std::string unit;
      double minimum = 0.0;
      double maximum = 0.0;
   };
   struct Template
   {
      std::string id;
      std::string semanticType;
      std::string standardActionType;
      std::string capability;
      std::string learningLabel;
      bool targetRequired = false;
      int stableOrder = 0;
      int basePriority = 0;
      double successReward = 0.05;
      double validFor = 0.0;
      std::vector<ParameterRule> parameters;
      std::vector<ResourceClaim> resourceClaims;
   };
   std::map<std::string, Template> mTemplates;
};

class Arbiter
{
public:
   ExecutableActionSet Select(std::vector<CandidateAction>& candidates, DecisionTrace& trace) const;
};

class Controller
{
public:
   explicit Controller(const std::string& modelPath);
   Controller(const std::string& modelPath, LearningConfig learning, std::string qTablePath);
   Controller(const std::string& modelPath, BehaviorSet behaviors);
   void Submit(CognitionInput input);
   void ReportExecution(ExecutionFeedback feedback);
   DecisionTrace Tick(double time);
   void SaveQTable() const;
   std::size_t LearningEntryCount() const { return mQValues.size(); }

private:
   StateSnapshot UpdateState(double time);
   void ValidateModel() const;
   void UpdateFeedback(const std::vector<CandidateAction>& candidates,
                       const ExecutableActionSet& selected,
                       DecisionTrace& trace);
   std::string LearningStateKey(const StateSnapshot& state,
                                const std::vector<CandidateAction>& candidates) const;
   void UpdateLearning(const std::string& nextState,
                       const std::vector<CandidateAction>& nextCandidates,
                       DecisionTrace& trace);
   void ApplyLearning(const std::string& state,
                      std::vector<CandidateAction>& candidates,
                      DecisionTrace& trace);
   void LoadQTable();

   unsigned long mStateVersion = 0;
   bool mHasState = false;
   CognitionInput mLastInput;
   std::map<double, CognitionInput> mPending;
   BehaviorSet mBehaviors;
   ActionSet mActionSet;
   Arbiter mArbiter;
   std::map<std::string, CandidateAction> mExecuting;
   std::map<std::string, ExecutionFeedback> mReportedFeedback;
   LearningConfig mLearning;
   std::string mQTablePath;
   std::map<std::pair<std::string, std::string>, double> mQValues;
   std::string mPreviousLearningState;
   std::map<std::string, std::pair<std::string, std::string>> mPreviousLearningActions;
   std::string mPreviousLearningTarget;
   std::mt19937 mRandom{1};
};

std::string ToString(ActionStatus status);

namespace paper
{

struct NumericParameter
{
   double value = 0.0;
   double vote = 0.0;
};

struct SymbolicParameter
{
   std::string value;
   double vote = 0.0;
};

// Paper-compatible action recommendation: one overall behavior vote plus
// independent votes for each numeric or symbolic action parameter.
struct Action
{
   std::string sourceBehavior;
   double behaviorVote = 0.0;
   std::map<std::string, NumericParameter> numericParameters;
   std::map<std::string, SymbolicParameter> symbolicParameters;

   void SetNumber(std::string name, double value, double vote);
   void SetSymbol(std::string name, std::string value, double vote);
   bool HasNumber(const std::string& name) const;
   bool HasSymbol(const std::string& name) const;
   const NumericParameter& Number(const std::string& name) const;
   const SymbolicParameter& Symbol(const std::string& name) const;
   bool Empty() const;
};

enum class ArbitrationPolicy { WinnerTakeAll, ParameterFusion, CombinedFusion };

class Arbiter
{
public:
   void Add(Action action);
   Action Evaluate(ArbitrationPolicy policy);

private:
   Action WinnerTakeAll();
   Action ParameterFusion();
   Action CombinedFusion();
   Action Finish(Action result);

   std::vector<Action> mCandidates;
   Action mPrevious;
   bool mHasPrevious = false;
};

using Behavior = std::function<Action(const StateSnapshot&)>;

class CompositeBehavior
{
public:
   explicit CompositeBehavior(ArbitrationPolicy policy);
   void Add(Behavior behavior);
   void SetPolicy(ArbitrationPolicy policy);
   Action Generate(const StateSnapshot& state);

private:
   ArbitrationPolicy mPolicy;
   std::vector<Behavior> mChildren;
   Arbiter mArbiter;
};

class Controller
{
public:
   using Executor = std::function<void(const Action&)>;

   Controller(Behavior activeBehavior, Executor executor);
   void SetBehavior(Behavior activeBehavior);
   Action Tick(const StateSnapshot& state);

private:
   Behavior mActiveBehavior;
   Executor mExecutor;
};

} // namespace paper

} // namespace ubf
