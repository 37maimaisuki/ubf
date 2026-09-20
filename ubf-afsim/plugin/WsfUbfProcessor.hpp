#pragma once

#include <chrono>

#include "WsfProcessor.hpp"
#include "ubf_core.hpp"

#include <memory>
#include <map>
#include <set>
#include <string>

class UtInput;
class WsfLocalTrack;
class WsfMover;
class WsfMessage;
class WsfPlatform;
class WsfScenario;

class WsfUbfProcessor : public WsfProcessor
{
public:
   explicit WsfUbfProcessor(WsfScenario& scenario);
   WsfUbfProcessor(const WsfUbfProcessor& source);
   ~WsfUbfProcessor() override;

   WsfProcessor* Clone() const override;
   bool Initialize(double simTime) override;
   bool ProcessInput(UtInput& input) override;
   bool ReceiveMessage(double simTime, const WsfMessage& message) override;
   void Update(double simTime) override;

private:
   ubf::CognitionInput Capture(double simTime);
   bool Execute(double simTime, const ubf::CandidateAction& action, std::string& detail);
   bool NearestThreat(double& distance,
                      double& avoidanceHeadingDeg,
                      double& predictedSeparation) const;
   std::string ComputeTaskAssignment() const;
   WsfLocalTrack* FindPerceivedTarget(const std::string& targetName) const;
   void AssignMissionRoles(double simTime, const std::string& targetName, WsfLocalTrack& track);
   void ReadMissionAssignment();
   void RequestSwarmReturn(double simTime);
   double RangeToTrack(const WsfLocalTrack& track) const;
   double RangeToHome() const;
   void LoadLearningReference();

   enum class PerceptionPhase { Search, Identify, Track };
   enum class MissionRole { None, Attacker, Observer };
   enum class PayloadPhase { Idle, Prepare, Lock, Attack, Released };

   std::string mModelFile;
   std::string mGoal{"SEARCH_ZONE"};
   std::string mTask{"ROUTE_SEARCH"};
   std::string mSearchTarget{"search-zone-1"};
   std::string mReportTarget{"control-node"};
   std::string mAgentCategory{"ubf-agent"};
   std::string mTargetCategory{"ubf-task-target"};
   std::string mQTableDirectory;
   std::string mQReferenceFile;
   double mRouteLatitude{0.0};
   double mRouteLongitude{0.0};
   double mRouteAltitude{1000.0};
   double mRouteSpeed{30.0};
   double mCollisionDistance{500.0};
   double mSafeSeparation{200.0};
   double mAvoidanceTurn{45.0};
   double mScanAzimuth{0.0};
   double mReportInterval{1.0};
   double mDetectionRange{20000.0};
   double mIdentificationConfidence{0.9};
   double mTrackInterval{0.5};
   double mHomeLatitude{0.0};
   double mHomeLongitude{0.0};
   double mHomeAltitude{1000.0};
   double mReturnSpeed{35.0};
   double mAttackAltitude{100.0};
   double mAttackRange{200.0};
   double mObservationDelay{10.0};
   double mPayloadPrepareTime{1.0};
   double mLockTimeout{5.0};
   double mReleaseDelay{0.0};
   double mCacheDuration{60.0};
   bool mSearchEnabled{true};
   bool mCommunicationEnabled{true};
   bool mPerceptionEnabled{false};
   bool mAutoAssignEnabled{false};
   bool mMissionLifecycleEnabled{false};
   bool mStorageEnabled{false};
   bool mVisualComments{false};
   ubf::LearningConfig mLearning;
   bool mPreviousThreat{false};
   bool mAssignmentPending{false};
   bool mRoleAssignmentPending{false};
   bool mReassignmentPending{false};
   bool mReturnRequired{false};
   bool mReturnLogged{false};
   bool mBufferedDataPending{false};
   bool mLinkStateKnown{false};
   bool mPreviousLinkAvailable{true};
   bool mEffectAssessed{false};
   double mActiveAvoidanceHeading{0.0};
   double mMissionTargetLatitude{0.0};
   double mMissionTargetLongitude{0.0};
   double mMissionTargetAltitude{0.0};
   double mImpactObservedTime{-1.0};
   std::string mAssignedTarget;
   std::string mPerceivedTarget;
   std::string mMissionTarget;
   std::string mLastVisualBehavior;
   MissionRole mMissionRole{MissionRole::None};
   PayloadPhase mPayloadPhase{PayloadPhase::Idle};
   PerceptionPhase mPerceptionPhase{PerceptionPhase::Search};
   std::set<std::string> mPendingEvents;
   std::map<std::pair<long, std::string>, std::string> mLearningReference;
   std::unique_ptr<ubf::Controller> mController;
};
