#include "WsfUbfProcessor.hpp"

#include "UtInput.hpp"
#include "UtMath.hpp"
#include "WsfComm.hpp"
#include "WsfAttributeContainer.hpp"
#include "WsfComponentList.hpp"
#include "WsfMessage.hpp"
#include "WsfMover.hpp"
#include "WsfPath.hpp"
#include "WsfPlatform.hpp"
#include "WsfSimulation.hpp"
#include "WsfSensor.hpp"
#include "WsfTrackList.hpp"
#include "WsfTrackManager.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

WsfUbfProcessor::WsfUbfProcessor(WsfScenario& scenario)
   : WsfProcessor(scenario)
{
}

WsfUbfProcessor::WsfUbfProcessor(const WsfUbfProcessor& source)
   : WsfProcessor(source),
     mModelFile(source.mModelFile),
     mGoal(source.mGoal),
     mTask(source.mTask),
     mSearchTarget(source.mSearchTarget),
     mReportTarget(source.mReportTarget),
     mAgentCategory(source.mAgentCategory),
     mTargetCategory(source.mTargetCategory),
     mQTableDirectory(source.mQTableDirectory),
     mQReferenceFile(source.mQReferenceFile),
     mRouteLatitude(source.mRouteLatitude),
     mRouteLongitude(source.mRouteLongitude),
     mRouteAltitude(source.mRouteAltitude),
     mRouteSpeed(source.mRouteSpeed),
     mCollisionDistance(source.mCollisionDistance),
     mSafeSeparation(source.mSafeSeparation),
     mAvoidanceTurn(source.mAvoidanceTurn),
     mScanAzimuth(source.mScanAzimuth),
     mReportInterval(source.mReportInterval),
     mDetectionRange(source.mDetectionRange),
     mIdentificationConfidence(source.mIdentificationConfidence),
     mTrackInterval(source.mTrackInterval),
     mHomeLatitude(source.mHomeLatitude),
     mHomeLongitude(source.mHomeLongitude),
     mHomeAltitude(source.mHomeAltitude),
     mReturnSpeed(source.mReturnSpeed),
     mAttackAltitude(source.mAttackAltitude),
     mAttackRange(source.mAttackRange),
     mObservationDelay(source.mObservationDelay),
     mPayloadPrepareTime(source.mPayloadPrepareTime),
     mLockTimeout(source.mLockTimeout),
     mReleaseDelay(source.mReleaseDelay),
     mCacheDuration(source.mCacheDuration),
     mSearchEnabled(source.mSearchEnabled),
     mCommunicationEnabled(source.mCommunicationEnabled),
     mPerceptionEnabled(source.mPerceptionEnabled),
     mAutoAssignEnabled(source.mAutoAssignEnabled),
     mMissionLifecycleEnabled(source.mMissionLifecycleEnabled),
     mStorageEnabled(source.mStorageEnabled),
     mVisualComments(source.mVisualComments),
     mLearning(source.mLearning)
{
}

WsfUbfProcessor::~WsfUbfProcessor()
{
   if (mController)
   {
      try { mController->SaveQTable(); }
      catch (const std::exception& error) { std::cerr << "WSF_UBF_PROCESSOR Q-table save error: " << error.what() << '\n'; }
   }
}

WsfProcessor* WsfUbfProcessor::Clone() const { return new WsfUbfProcessor(*this); }

bool WsfUbfProcessor::Initialize(double simTime)
{
   if (!WsfProcessor::Initialize(simTime)) { return false; }
   if (mModelFile.empty())
   {
      std::cerr << "WSF_UBF_PROCESSOR requires ubf_model_file\n";
      return false;
   }
   if (GetPlatform() == nullptr || GetPlatform()->GetMover() == nullptr)
   {
      std::cerr << "WSF_UBF_PROCESSOR requires a platform mover\n";
      return false;
   }
   try
   {
      LoadLearningReference();
      const std::string qPath = mQTableDirectory.empty() ? std::string() :
                                mQTableDirectory + "/" + GetPlatform()->GetName() + ".q.tsv";
      mController.reset(new ubf::Controller(mModelFile, mLearning, qPath));
   }
   catch (const std::exception& error)
   {
      std::cerr << "WSF_UBF_PROCESSOR model error: " << error.what() << '\n';
      return false;
   }
   if (GetUpdateInterval() <= 0.0) { SetUpdateInterval(1.0); }
   return true;
}

bool WsfUbfProcessor::ProcessInput(UtInput& input)
{
   const std::string command(input.GetCommand());
   if (command == "ubf_model_file")
   {
      input.ReadValue(mModelFile);
      mModelFile = input.LocateFile(mModelFile);
   }
   else if (command == "ubf_goal") { input.ReadValue(mGoal); }
   else if (command == "ubf_task") { input.ReadValue(mTask); }
   else if (command == "ubf_search_target") { input.ReadValue(mSearchTarget); }
   else if (command == "ubf_report_target") { input.ReadValue(mReportTarget); }
   else if (command == "ubf_agent_category") { input.ReadValue(mAgentCategory); }
   else if (command == "ubf_target_category") { input.ReadValue(mTargetCategory); }
   else if (command == "ubf_route")
   {
      input.ReadValue(mRouteLatitude);
      input.ReadValue(mRouteLongitude);
      input.ReadValueOfType(mRouteAltitude, UtInput::cLENGTH);
      input.ReadValueOfType(mRouteSpeed, UtInput::cSPEED);
   }
   else if (command == "ubf_collision_distance")
   {
      input.ReadValueOfType(mCollisionDistance, UtInput::cLENGTH);
      input.ValueGreater(mCollisionDistance, 0.0);
   }
   else if (command == "ubf_safe_separation")
   {
      input.ReadValueOfType(mSafeSeparation, UtInput::cLENGTH);
      input.ValueGreater(mSafeSeparation, 0.0);
   }
   else if (command == "ubf_avoidance_turn")
   {
      input.ReadValue(mAvoidanceTurn);
      input.ValueInClosedRange(mAvoidanceTurn, 1.0, 180.0);
   }
   else if (command == "ubf_scan_azimuth") { input.ReadValue(mScanAzimuth); }
   else if (command == "ubf_report_interval")
   {
      input.ReadValueOfType(mReportInterval, UtInput::cTIME);
      input.ValueGreater(mReportInterval, 0.0);
   }
   else if (command == "ubf_search_enabled") { input.ReadValue(mSearchEnabled); }
   else if (command == "ubf_communication_enabled") { input.ReadValue(mCommunicationEnabled); }
   else if (command == "ubf_perception_enabled") { input.ReadValue(mPerceptionEnabled); }
   else if (command == "ubf_auto_assign") { input.ReadValue(mAutoAssignEnabled); }
   else if (command == "ubf_detection_range")
   {
      input.ReadValueOfType(mDetectionRange, UtInput::cLENGTH);
      input.ValueGreater(mDetectionRange, 0.0);
   }
   else if (command == "ubf_identification_confidence")
   {
      input.ReadValue(mIdentificationConfidence);
      input.ValueInClosedRange(mIdentificationConfidence, 0.0, 1.0);
   }
   else if (command == "ubf_track_interval")
   {
      input.ReadValueOfType(mTrackInterval, UtInput::cTIME);
      input.ValueGreater(mTrackInterval, 0.0);
   }
   else if (command == "ubf_mission_lifecycle") { input.ReadValue(mMissionLifecycleEnabled); }
   else if (command == "ubf_storage_enabled") { input.ReadValue(mStorageEnabled); }
   else if (command == "ubf_visual_comments") { input.ReadValue(mVisualComments); }
   else if (command == "ubf_home")
   {
      input.ReadValue(mHomeLatitude);
      input.ReadValue(mHomeLongitude);
      input.ReadValueOfType(mHomeAltitude, UtInput::cLENGTH);
      input.ReadValueOfType(mReturnSpeed, UtInput::cSPEED);
   }
   else if (command == "ubf_attack_altitude")
   {
      input.ReadValueOfType(mAttackAltitude, UtInput::cLENGTH);
      input.ValueGreaterOrEqual(mAttackAltitude, 0.0);
   }
   else if (command == "ubf_attack_range")
   {
      input.ReadValueOfType(mAttackRange, UtInput::cLENGTH);
      input.ValueGreater(mAttackRange, 0.0);
   }
   else if (command == "ubf_observation_delay")
   {
      input.ReadValueOfType(mObservationDelay, UtInput::cTIME);
      input.ValueGreaterOrEqual(mObservationDelay, 0.0);
   }
   else if (command == "ubf_payload_prepare_time")
   {
      input.ReadValueOfType(mPayloadPrepareTime, UtInput::cTIME);
      input.ValueGreater(mPayloadPrepareTime, 0.0);
   }
   else if (command == "ubf_lock_timeout")
   {
      input.ReadValueOfType(mLockTimeout, UtInput::cTIME);
      input.ValueGreater(mLockTimeout, 0.0);
   }
   else if (command == "ubf_release_delay")
   {
      input.ReadValueOfType(mReleaseDelay, UtInput::cTIME);
      input.ValueGreaterOrEqual(mReleaseDelay, 0.0);
   }
   else if (command == "ubf_cache_duration")
   {
      input.ReadValueOfType(mCacheDuration, UtInput::cTIME);
      input.ValueGreater(mCacheDuration, 0.0);
   }
   else if (command == "ubf_q_learning") { input.ReadValue(mLearning.enabled); }
   else if (command == "ubf_q_updates") { input.ReadValue(mLearning.updateEnabled); }
   else if (command == "ubf_q_parameters")
   {
      input.ReadValue(mLearning.alpha);
      input.ReadValue(mLearning.gamma);
      input.ReadValue(mLearning.epsilon);
      input.ReadValue(mLearning.weight);
      input.ReadValue(mLearning.seed);
   }
   else if (command == "ubf_q_table_directory") { input.ReadValue(mQTableDirectory); }
   else if (command == "ubf_q_reference_file")
   {
      input.ReadValue(mQReferenceFile);
      mQReferenceFile = input.LocateFile(mQReferenceFile);
   }
   else { return WsfProcessor::ProcessInput(input); }
   return true;
}

bool WsfUbfProcessor::ReceiveMessage(double simTime, const WsfMessage& message)
{
   mPendingEvents.insert("MESSAGE_RECEIVED");
   return WsfProcessor::ReceiveMessage(simTime, message);
}

bool WsfUbfProcessor::NearestThreat(double& distance,
                                    double& avoidanceHeadingDeg,
                                    double& predictedSeparation) const
{
   const WsfPlatform* self = GetPlatform();
   const WsfSimulation* simulation = GetSimulation();
   distance = 1.0e100;
   const WsfPlatform* nearest = nullptr;
   double nearestRelative[3] = {0.0, 0.0, 0.0};
   for (std::size_t index = 0; index < simulation->GetPlatformCount(); ++index)
   {
      const WsfPlatform* other = simulation->GetPlatformEntry(index);
      if (other == nullptr || other == self) { continue; }
      double relative[3] = {0.0, 0.0, 0.0};
      self->GetRelativeLocationNED(other, relative);
      const double candidate = std::sqrt(relative[0] * relative[0] + relative[1] * relative[1] + relative[2] * relative[2]);
      if (candidate < distance)
      {
         distance = candidate;
         nearest = other;
         for (int axis = 0; axis < 3; ++axis) { nearestRelative[axis] = relative[axis]; }
      }
   }
   if (nearest == nullptr) { return false; }

   double heading = 0.0;
   double pitch = 0.0;
   double roll = 0.0;
   self->GetOrientationNED(heading, pitch, roll);
   const double currentHeading = heading * UtMath::cDEG_PER_RAD;

   double threatVelocityWcs[3] = {0.0, 0.0, 0.0};
   double threatVelocityNed[3] = {0.0, 0.0, 0.0};
   nearest->GetVelocityWCS(threatVelocityWcs);
   self->ConvertWCSVectorToNED(threatVelocityNed, threatVelocityWcs);

   const auto predictedCpa = [&](double candidateHeading)
   {
      const double radians = candidateHeading * UtMath::cRAD_PER_DEG;
      const double relativeVelocity[3] = {
         threatVelocityNed[0] - mRouteSpeed * std::cos(radians),
         threatVelocityNed[1] - mRouteSpeed * std::sin(radians),
         threatVelocityNed[2]
      };
      const double speedSquared = relativeVelocity[0] * relativeVelocity[0] +
                                  relativeVelocity[1] * relativeVelocity[1] +
                                  relativeVelocity[2] * relativeVelocity[2];
      double timeToCpa = 0.0;
      if (speedSquared > 1.0e-9)
      {
         timeToCpa = -(nearestRelative[0] * relativeVelocity[0] +
                       nearestRelative[1] * relativeVelocity[1] +
                       nearestRelative[2] * relativeVelocity[2]) / speedSquared;
         if (timeToCpa < 0.0) { timeToCpa = 0.0; }
      }
      const double north = nearestRelative[0] + relativeVelocity[0] * timeToCpa;
      const double east = nearestRelative[1] + relativeVelocity[1] * timeToCpa;
      const double down = nearestRelative[2] + relativeVelocity[2] * timeToCpa;
      return std::sqrt(north * north + east * east + down * down);
   };

   const double threatBearing = std::atan2(nearestRelative[1], nearestRelative[0]) * UtMath::cDEG_PER_RAD;
   const double relativeBearing = std::fmod(threatBearing - currentHeading + 540.0, 360.0) - 180.0;
   const double preferredSign = relativeBearing > 0.0 ? -1.0 : 1.0;
   predictedSeparation = -1.0;
   for (double turn = mAvoidanceTurn; turn <= 180.0; turn += mAvoidanceTurn)
   {
      double bestAtTurnHeading = 0.0;
      double bestAtTurnSeparation = -1.0;
      for (int direction = 0; direction < 2; ++direction)
      {
         const double sign = direction == 0 ? preferredSign : -preferredSign;
         const double candidateHeading = std::fmod(currentHeading + sign * turn + 360.0, 360.0);
         const double separation = predictedCpa(candidateHeading);
         if (separation > bestAtTurnSeparation)
         {
            bestAtTurnHeading = candidateHeading;
            bestAtTurnSeparation = separation;
         }
      }
      if (bestAtTurnSeparation > predictedSeparation)
      {
         avoidanceHeadingDeg = bestAtTurnHeading;
         predictedSeparation = bestAtTurnSeparation;
      }
      if (bestAtTurnSeparation >= mSafeSeparation) { break; }
   }
   return true;
}

std::string WsfUbfProcessor::ComputeTaskAssignment() const
{
   struct Pair
   {
      double distance;
      std::string agent;
      std::string target;
   };
   std::vector<WsfPlatform*> agents;
   std::vector<WsfPlatform*> targets;
   const WsfSimulation* simulation = GetSimulation();
   for (std::size_t index = 0; index < simulation->GetPlatformCount(); ++index)
   {
      WsfPlatform* platform = simulation->GetPlatformEntry(index);
      if (platform->IsCategoryMember(WsfStringId(mAgentCategory))) { agents.push_back(platform); }
      if (platform->IsCategoryMember(WsfStringId(mTargetCategory))) { targets.push_back(platform); }
   }

   std::vector<Pair> pairs;
   for (auto* agent : agents)
   {
      for (auto* target : targets)
      {
         WsfLocalTrack* perceived = nullptr;
         WsfLocalTrackList& tracks = agent->GetMasterTrackList();
         for (unsigned index = 0; index < tracks.GetTrackCount(); ++index)
         {
            WsfLocalTrack* track = tracks.GetTrackEntry(index);
            if (track != nullptr && track->GetTargetName().GetString() == target->GetName())
            {
               perceived = track;
               break;
            }
         }
         if (perceived == nullptr) { continue; }

         double trackLocationWcs[3] = {0.0, 0.0, 0.0};
         double relative[3] = {0.0, 0.0, 0.0};
         perceived->GetLocationWCS(trackLocationWcs);
         agent->GetRelativeLocationWCS(trackLocationWcs, relative);
         pairs.push_back({std::sqrt(relative[0] * relative[0] + relative[1] * relative[1] +
                                    relative[2] * relative[2]),
                          agent->GetName(), target->GetName()});
      }
   }
   std::sort(pairs.begin(), pairs.end(), [](const Pair& left, const Pair& right)
   {
      if (left.distance != right.distance) { return left.distance < right.distance; }
      if (left.agent != right.agent) { return left.agent < right.agent; }
      return left.target < right.target;
   });

   // ponytail: deterministic greedy matching over perceived pairs; replace only if mission scale requires global optimality.
   std::set<std::string> assignedAgents;
   std::set<std::string> assignedTargets;
   for (const auto& pair : pairs)
   {
      if (assignedAgents.count(pair.agent) != 0 || assignedTargets.count(pair.target) != 0) { continue; }
      assignedAgents.insert(pair.agent);
      assignedTargets.insert(pair.target);
      if (pair.agent == GetPlatform()->GetName()) { return pair.target; }
   }
   return {};
}

WsfLocalTrack* WsfUbfProcessor::FindPerceivedTarget(const std::string& targetName) const
{
   WsfLocalTrackList& tracks = GetPlatform()->GetMasterTrackList();
   for (unsigned index = 0; index < tracks.GetTrackCount(); ++index)
   {
      WsfLocalTrack* track = tracks.GetTrackEntry(index);
      if (track == nullptr) { continue; }
      const std::string name = track->GetTargetName().GetString();
      if (!targetName.empty() && name != targetName) { continue; }
      WsfPlatform* target = GetSimulation()->GetPlatformByName(track->GetTargetName());
      if (target != nullptr && target->IsCategoryMember(WsfStringId(mTargetCategory))) { return track; }
   }
   return nullptr;
}

void WsfUbfProcessor::AssignMissionRoles(double simTime,
                                         const std::string& targetName,
                                         WsfLocalTrack& track)
{
   double targetWcs[3] = {0.0, 0.0, 0.0};
   double targetLat = 0.0;
   double targetLon = 0.0;
   double targetAlt = 0.0;
   track.GetLocationWCS(targetWcs);
   track.GetLocationLLA(targetLat, targetLon, targetAlt);

   WsfPlatform* observer = nullptr;
   double observerRange = 1.0e100;
   for (std::size_t index = 0; index < GetSimulation()->GetPlatformCount(); ++index)
   {
      WsfPlatform* candidate = GetSimulation()->GetPlatformEntry(index);
      if (candidate == nullptr || candidate == GetPlatform() ||
          !candidate->IsCategoryMember(WsfStringId(mAgentCategory))) { continue; }
      double relative[3] = {0.0, 0.0, 0.0};
      candidate->GetRelativeLocationWCS(targetWcs, relative);
      const double range = std::sqrt(relative[0] * relative[0] + relative[1] * relative[1] +
                                     relative[2] * relative[2]);
      if (range < observerRange || (range == observerRange && observer != nullptr &&
                                    candidate->GetName() < observer->GetName()))
      {
         observer = candidate;
         observerRange = range;
      }
   }

   const auto assign = [&](WsfPlatform& platform, const std::string& role)
   {
      WsfAttributeContainer& data = platform.GetAuxData();
      data.AssignString("ubf_mission_role", role);
      data.AssignString("ubf_mission_target", targetName);
      data.AssignDouble("ubf_target_latitude", targetLat);
      data.AssignDouble("ubf_target_longitude", targetLon);
      data.AssignDouble("ubf_target_altitude", targetAlt);
   };
   assign(*GetPlatform(), "ATTACKER");
   if (observer != nullptr) { assign(*observer, "OBSERVER"); }

   std::cout << "UBF_ROLE_ASSIGN|time=" << simTime << "|target=" << targetName
             << "|attacker=" << GetPlatform()->GetName()
             << "|observer=" << (observer == nullptr ? "NONE" : observer->GetName()) << '\n';
}

void WsfUbfProcessor::ReadMissionAssignment()
{
   if (!mMissionLifecycleEnabled) { return; }
   const WsfAttributeContainer& data = GetPlatform()->GetAuxDataConst();
   if (data.AttributeExists("ubf_return_required") && data.GetBool("ubf_return_required"))
   {
      mReturnRequired = true;
   }
   if (!data.AttributeExists("ubf_mission_role") || !data.AttributeExists("ubf_mission_target")) { return; }

   const std::string role = data.GetString("ubf_mission_role");
   const MissionRole assignedRole = role == "ATTACKER" ? MissionRole::Attacker :
                                    role == "OBSERVER" ? MissionRole::Observer : MissionRole::None;
   const std::string target = data.GetString("ubf_mission_target");
   if (assignedRole == MissionRole::None || target.empty()) { return; }
   if (mMissionRole != assignedRole || mMissionTarget != target) { mRoleAssignmentPending = true; }
   mMissionRole = assignedRole;
   mMissionTarget = target;
   mAssignedTarget = target;
   if (data.AttributeExists("ubf_target_latitude"))
   {
      mMissionTargetLatitude = data.GetDouble("ubf_target_latitude");
      mMissionTargetLongitude = data.GetDouble("ubf_target_longitude");
      mMissionTargetAltitude = data.GetDouble("ubf_target_altitude");
   }
}

void WsfUbfProcessor::RequestSwarmReturn(double simTime)
{
   for (std::size_t index = 0; index < GetSimulation()->GetPlatformCount(); ++index)
   {
      WsfPlatform* platform = GetSimulation()->GetPlatformEntry(index);
      if (platform != nullptr && platform->IsCategoryMember(WsfStringId(mAgentCategory)))
      {
         platform->GetAuxData().AssignBool("ubf_return_required", true);
      }
   }
   std::cout << "UBF_SWARM_RETURN|time=" << simTime << "|requested_by="
             << GetPlatform()->GetName() << "|target=" << mMissionTarget << '\n';
}

double WsfUbfProcessor::RangeToTrack(const WsfLocalTrack& track) const
{
   double targetWcs[3] = {0.0, 0.0, 0.0};
   double relative[3] = {0.0, 0.0, 0.0};
   track.GetLocationWCS(targetWcs);
   GetPlatform()->GetRelativeLocationWCS(targetWcs, relative);
   return std::sqrt(relative[0] * relative[0] + relative[1] * relative[1] + relative[2] * relative[2]);
}

double WsfUbfProcessor::RangeToHome() const
{
   double latitude = 0.0;
   double longitude = 0.0;
   double altitude = 0.0;
   GetPlatform()->GetLocationLLA(latitude, longitude, altitude);
   const double lat1 = latitude * UtMath::cRAD_PER_DEG;
   const double lat2 = mHomeLatitude * UtMath::cRAD_PER_DEG;
   const double dLat = lat2 - lat1;
   const double dLon = (mHomeLongitude - longitude) * UtMath::cRAD_PER_DEG;
   const double haversine = std::sin(dLat / 2.0) * std::sin(dLat / 2.0) +
                            std::cos(lat1) * std::cos(lat2) *
                            std::sin(dLon / 2.0) * std::sin(dLon / 2.0);
   const double horizontal = 6371000.0 * 2.0 * std::asin(std::sqrt(haversine));
   return std::sqrt(horizontal * horizontal + (altitude - mHomeAltitude) * (altitude - mHomeAltitude));
}

void WsfUbfProcessor::LoadLearningReference()
{
   mLearningReference.clear();
   if (!mLearning.enabled || mQReferenceFile.empty()) { return; }
   std::ifstream input(mQReferenceFile);
   if (!input) { throw std::runtime_error("cannot open Q-learning baseline: " + mQReferenceFile); }
   std::string line;
   std::getline(input, line);
   while (std::getline(input, line))
   {
      std::istringstream row(line);
      std::string timeText;
      std::string agent;
      std::string behavior;
      if (!std::getline(row, timeText, ',') || !std::getline(row, agent, ',') ||
          !std::getline(row, behavior, ',')) { continue; }
      mLearningReference[std::make_pair(static_cast<long>(std::floor(std::stod(timeText))), agent)] = behavior;
   }
}

ubf::CognitionInput WsfUbfProcessor::Capture(double simTime)
{
   ubf::CognitionInput input;
   input.time = simTime;
   input.agentId = GetPlatform()->GetName();
   input.currentGoal = mGoal;
   input.currentTask = mTask;
   const auto learningTarget = mLearningReference.find(
      std::make_pair(static_cast<long>(std::floor(simTime)), GetPlatform()->GetName()));
   if (learningTarget != mLearningReference.end())
   {
      input.attributes["learning_target_action"] = learningTarget->second;
   }
   input.events.assign(mPendingEvents.begin(), mPendingEvents.end());
   mPendingEvents.clear();

   ReadMissionAssignment();

   if (mAutoAssignEnabled && mAssignedTarget.empty())
   {
      mAssignedTarget = ComputeTaskAssignment();
      if (!mAssignedTarget.empty())
      {
         mAssignmentPending = true;
         input.events.push_back("TASK_TARGET_ASSIGNED");
         std::cout << "UBF_ASSIGN|time=" << simTime << "|agent=" << GetPlatform()->GetName()
                   << "|target=" << mAssignedTarget << '\n';
         if (mMissionLifecycleEnabled)
         {
            WsfLocalTrack* track = FindPerceivedTarget(mAssignedTarget);
            if (track != nullptr)
            {
               AssignMissionRoles(simTime, mAssignedTarget, *track);
               ReadMissionAssignment();
            }
         }
      }
   }

   double nearestDistance = 0.0;
   double proposedAvoidanceHeading = 0.0;
   double predictedSeparation = 0.0;
   const bool threat = NearestThreat(nearestDistance, proposedAvoidanceHeading, predictedSeparation) &&
                       nearestDistance <= mCollisionDistance;
   if (threat && !mPreviousThreat)
   {
      mActiveAvoidanceHeading = proposedAvoidanceHeading;
      std::cout << "UBF_THREAT|time=" << simTime
                << "|agent=" << GetPlatform()->GetName()
                << "|range=" << nearestDistance
                << "|avoid_heading=" << mActiveAvoidanceHeading
                << "|predicted_separation=" << predictedSeparation << '\n';
   }
   if (threat != mPreviousThreat)
   {
      input.events.push_back(threat ? "COLLISION_WARNING" : "COLLISION_CLEAR");
      mPreviousThreat = threat;
   }

   input.flags["collision_threat"] = threat;
   input.flags["route_available"] = true;
   input.flags["in_search_area"] = mSearchEnabled;
   WsfComponentList::RoleIterator<WsfSensor> sensor(*GetPlatform());
   WsfComponentList::RoleIterator<wsf::comm::Comm> communication(*GetPlatform());
   const bool sensorAvailable = mSearchEnabled && !sensor.AtEnd();
   const bool communicationExists = !communication.AtEnd();
   bool communicationAvailable = false;
   for (; mCommunicationEnabled && !communication.AtEnd(); ++communication)
   {
      communicationAvailable = communicationAvailable || (*communication)->IsTurnedOn();
   }
   if (!mMissionLifecycleEnabled) { communicationAvailable = mCommunicationEnabled && communicationExists; }
   if (mMissionLifecycleEnabled)
   {
      if (mLinkStateKnown && mPreviousLinkAvailable && !communicationAvailable)
      {
         mBufferedDataPending = true;
         input.events.push_back("COMMUNICATION_LOST");
         std::cout << "UBF_LINK_LOSS|time=" << simTime << "|agent=" << GetPlatform()->GetName() << '\n';
      }
      else if (mLinkStateKnown && !mPreviousLinkAvailable && communicationAvailable)
      {
         input.events.push_back("COMMUNICATION_RESTORED");
         std::cout << "UBF_LINK_RESTORED|time=" << simTime << "|agent=" << GetPlatform()->GetName() << '\n';
      }
      mLinkStateKnown = true;
      mPreviousLinkAvailable = communicationAvailable;
   }
   input.flags["sensor_available"] = sensorAvailable;
   input.flags["communication_available"] = communicationAvailable;
   double routeLatitude = mRouteLatitude;
   double routeLongitude = mRouteLongitude;
   double desiredAltitude = mRouteAltitude;
   if (!mAssignedTarget.empty())
   {
      WsfLocalTrack* assignedTrack = FindPerceivedTarget(mAssignedTarget);
      if (assignedTrack != nullptr)
      {
         assignedTrack->GetLocationLLA(routeLatitude, routeLongitude, mMissionTargetAltitude);
         mMissionTargetLatitude = routeLatitude;
         mMissionTargetLongitude = routeLongitude;
      }
      else if (mMissionLifecycleEnabled && !mMissionTarget.empty())
      {
         routeLatitude = mMissionTargetLatitude;
         routeLongitude = mMissionTargetLongitude;
      }
   }
   if (mMissionRole == MissionRole::Attacker && mPayloadPhase == PayloadPhase::Attack)
   {
      desiredAltitude = mAttackAltitude;
   }
   input.values["route_latitude"] = routeLatitude;
   input.values["route_longitude"] = routeLongitude;
   input.values["desired_altitude"] = desiredAltitude;
   input.values["desired_speed"] = mRouteSpeed;
   input.values["avoid_heading"] = mActiveAvoidanceHeading;
   input.values["scan_azimuth"] = mScanAzimuth;
   input.values["report_interval"] = mReportInterval;
   input.values["detection_range"] = mDetectionRange;
   input.values["identification_confidence"] = mIdentificationConfidence;
   input.values["track_interval"] = mTrackInterval;
   input.values["home_latitude"] = mHomeLatitude;
   input.values["home_longitude"] = mHomeLongitude;
   input.values["home_altitude"] = mHomeAltitude;
   input.values["return_speed"] = mReturnSpeed;
   input.values["payload_prepare_time"] = mPayloadPrepareTime;
   input.values["lock_timeout"] = mLockTimeout;
   input.values["release_delay"] = mReleaseDelay;
   input.values["observation_interval"] = mTrackInterval;
   input.values["cache_duration"] = mCacheDuration;
   input.attributes["search_target"] = mSearchTarget;
   input.attributes["report_target"] = mReportTarget;
   input.attributes["group_target"] = mAssignedTarget;
   input.attributes["home_target"] = mReturnRequired ? "HOME" : "";
   input.attributes["payload_target"] = mMissionTarget;
   input.flags["task_assignment_required"] = mAssignmentPending;

   WsfLocalTrack* perceived = mPerceptionEnabled ? FindPerceivedTarget(mAssignedTarget) : nullptr;
   if (perceived == nullptr && mPerceptionPhase != PerceptionPhase::Search)
   {
      mPerceptionPhase = PerceptionPhase::Search;
      mPerceivedTarget.clear();
      GetPlatform()->GetTrackManager().ClearCurrentTarget();
   }
   input.flags["detection_required"] = perceived != nullptr && mPerceptionPhase == PerceptionPhase::Search;
   input.flags["identification_required"] = perceived != nullptr && mPerceptionPhase == PerceptionPhase::Identify;
   input.flags["tracking_required"] = perceived != nullptr && mPerceptionPhase == PerceptionPhase::Track;
   const bool attackerReady = mMissionLifecycleEnabled && mMissionRole == MissionRole::Attacker &&
                              mPerceptionPhase == PerceptionPhase::Track && perceived != nullptr;
   input.flags["payload_prepare_required"] = attackerReady && mPayloadPhase == PayloadPhase::Idle;
   input.flags["payload_lock_required"] = attackerReady && mPayloadPhase == PayloadPhase::Lock;
   input.flags["payload_release_authorized"] = attackerReady && mPayloadPhase == PayloadPhase::Attack &&
                                                RangeToTrack(*perceived) <= mAttackRange;

   bool effectObservationRequired = false;
   if (mMissionLifecycleEnabled && mMissionRole == MissionRole::Observer && perceived != nullptr && !mEffectAssessed)
   {
      WsfPlatform* target = GetSimulation()->GetPlatformByName(perceived->GetTargetName());
      if (target != nullptr && target->GetDamageFactor() >= 1.0)
      {
         if (mImpactObservedTime < 0.0) { mImpactObservedTime = simTime; }
         effectObservationRequired = simTime - mImpactObservedTime >= mObservationDelay;
      }
   }
   input.flags["effect_observation_required"] = effectObservationRequired;
   if ((mMissionRole == MissionRole::Attacker && mPayloadPhase == PayloadPhase::Lock) ||
       effectObservationRequired)
   {
      input.flags["tracking_required"] = false;
   }
   input.flags["role_assignment_required"] = mRoleAssignmentPending;
   input.flags["task_reassignment_required"] = mReassignmentPending;
   input.flags["return_home_required"] = mReturnRequired;
   input.flags["hold_requested"] = mMissionLifecycleEnabled && !communicationAvailable;
   input.flags["buffered_data_pending"] = mBufferedDataPending;
   input.attributes["detected_target"] = mPerceivedTarget;
   input.attributes["tracked_target"] = mPerceivedTarget;
   input.capabilities = {"waypoint", "safe-hold"};
   if (sensorAvailable)
   {
      input.capabilities.insert("sensor");
      if (mPerceptionEnabled)
      {
         input.capabilities.insert("target-detection");
         input.capabilities.insert("target-identification");
         input.capabilities.insert("target-track");
      }
   }
   if (communicationAvailable) { input.capabilities.insert("communication"); }
   if (mAutoAssignEnabled) { input.capabilities.insert("coordination"); }
   if (mStorageEnabled) { input.capabilities.insert("storage"); }
   if (mMissionLifecycleEnabled)
   {
      input.capabilities.insert("payload");
      input.capabilities.insert("payload-lock");
      input.capabilities.insert("payload-release");
   }
   return input;
}

bool WsfUbfProcessor::Execute(double simTime,
                              const ubf::CandidateAction& action,
                              std::string& detail)
{
   WsfMover* mover = GetPlatform()->GetMover();
   if (action.standardActionType == "GO_TO_WAYPOINT")
   {
      const bool location = mover->GoToLocation(simTime,
                                                action.parameters.at("latitude"),
                                                action.parameters.at("longitude"),
                                                action.parameters.at("altitude"));
      const bool speed = mover->GoToSpeed(simTime, action.parameters.at("speed"), 0.0, true);
      detail = location && speed ? "mover-accepted-waypoint" : "mover-rejected-waypoint";
      if (location && speed && action.sourceBehaviorId == "RETURN_HOME" && !mReturnLogged && RangeToHome() <= 400.0)
      {
         mReturnLogged = true;
         std::cout << "UBF_RETURN_COMPLETE|time=" << simTime << "|agent=" << GetPlatform()->GetName()
                   << "|range=" << RangeToHome() << '\n';
      }
      return location && speed;
   }
   if (action.standardActionType == "AVOID_COLLISION")
   {
      const bool heading = mover->TurnToHeading(simTime,
                                                action.parameters.at("heading") * UtMath::cRAD_PER_DEG,
                                                9.80665,
                                                WsfPath::cTURN_DIR_SHORTEST);
      const bool speed = mover->GoToSpeed(simTime, action.parameters.at("speed"), 0.0, true);
      detail = heading && speed ? "mover-accepted-avoidance" : "mover-rejected-avoidance";
      return heading && speed;
   }
   if (action.standardActionType == "HOLD_SAFE")
   {
      const bool altitude = mover->GoToAltitude(simTime, action.parameters.at("altitude"), 0.0, true);
      const bool speed = mover->GoToSpeed(simTime, action.parameters.at("speed"), 0.0, true);
      detail = altitude && speed ? "mover-accepted-hold" : "mover-rejected-hold";
      return altitude && speed;
   }
   if (action.standardActionType == "SCAN_AREA")
   {
      std::size_t count = 0;
      std::size_t active = 0;
      std::size_t requested = 0;
      for (WsfComponentList::RoleIterator<WsfSensor> sensor(*GetPlatform()); !sensor.AtEnd(); ++sensor)
      {
         active += (*sensor)->IsTurnedOn() ? 1U : 0U;
         requested += GetSimulation()->TurnPartOn(simTime, *sensor) ? 1U : 0U;
         ++count;
      }
      detail = count == 0 ? "no-sensor" : "sensor-on:active=" + std::to_string(active) +
                                               ":requested=" + std::to_string(requested);
      return active + requested != 0;
   }
   if (action.standardActionType == "DETECT_TARGET")
   {
      WsfLocalTrack* track = FindPerceivedTarget(mAssignedTarget);
      if (track == nullptr)
      {
         detail = "no-perceived-target";
         return false;
      }
      mPerceivedTarget = track->GetTargetName().GetString();
      mPerceptionPhase = PerceptionPhase::Identify;
      detail = "target-detected:" + mPerceivedTarget;
      return true;
   }
   if (action.standardActionType == "IDENTIFY_TARGET")
   {
      WsfLocalTrack* track = FindPerceivedTarget(action.targetId);
      if (track == nullptr || track->GetTargetType() == 0)
      {
         detail = "target-type-unavailable";
         return false;
      }
      mPerceptionPhase = PerceptionPhase::Track;
      detail = "target-identified:" + action.targetId + ":" + track->GetTargetType().GetString();
      return true;
   }
   if (action.standardActionType == "TRACK_TARGET")
   {
      WsfLocalTrack* track = FindPerceivedTarget(action.targetId);
      if (track == nullptr)
      {
         detail = "target-track-unavailable";
         return false;
      }
      GetPlatform()->GetTrackManager().SetCurrentTarget(simTime, *track);
      if (action.sourceBehaviorId == "OBSERVE_EFFECT")
      {
         WsfPlatform* target = GetSimulation()->GetPlatformByName(track->GetTargetName());
         if (target == nullptr || target->GetDamageFactor() < 1.0)
         {
            detail = "effect-not-confirmed";
            return false;
         }
         mEffectAssessed = true;
         mReassignmentPending = true;
         RequestSwarmReturn(simTime);
         std::cout << "UBF_EFFECT_ASSESSED|time=" << simTime << "|observer="
                   << GetPlatform()->GetName() << "|target=" << action.targetId
                   << "|result=destroyed\n";
         detail = "effect-assessed:destroyed:" + action.targetId;
         return true;
      }
      detail = "target-tracked:" + action.targetId;
      return true;
   }
   if (action.standardActionType == "ASSIGN_TASK_TARGET")
   {
      if (action.targetId.empty() || action.targetId != mAssignedTarget)
      {
         detail = "invalid-task-assignment";
         return false;
      }
      mAssignmentPending = false;
      detail = "task-assigned:" + action.targetId;
      return true;
   }
   if (action.standardActionType == "ASSIGN_ROLE")
   {
      if (mMissionRole == MissionRole::None || action.targetId != mMissionTarget)
      {
         detail = "invalid-role-assignment";
         return false;
      }
      mRoleAssignmentPending = false;
      detail = std::string("role-assigned:") +
               (mMissionRole == MissionRole::Attacker ? "ATTACKER:" : "OBSERVER:") + action.targetId;
      return true;
   }
   if (action.standardActionType == "REASSIGN_TASK")
   {
      if (!mReassignmentPending || action.targetId.empty())
      {
         detail = "no-reassignment-pending";
         return false;
      }
      mReassignmentPending = false;
      std::cout << "UBF_REASSIGN|time=" << simTime << "|agent=" << GetPlatform()->GetName()
                << "|target=" << action.targetId << "|reason=member-loss-after-impact\n";
      detail = "task-reassigned:effect-assessment-and-return:" + action.targetId;
      return true;
   }
   if (action.standardActionType == "PREPARE_PAYLOAD")
   {
      if (mMissionRole != MissionRole::Attacker || mPayloadPhase != PayloadPhase::Idle)
      {
         detail = "payload-not-ready-for-prepare";
         return false;
      }
      mPayloadPhase = PayloadPhase::Lock;
      detail = "payload-prepared";
      return true;
   }
   if (action.standardActionType == "LOCK_PAYLOAD_TARGET")
   {
      if (mMissionRole != MissionRole::Attacker || mPayloadPhase != PayloadPhase::Lock ||
          FindPerceivedTarget(action.targetId) == nullptr)
      {
         detail = "payload-target-lock-unavailable";
         return false;
      }
      mPayloadPhase = PayloadPhase::Attack;
      detail = "payload-target-locked:" + action.targetId;
      return true;
   }
   if (action.standardActionType == "RELEASE_PAYLOAD")
   {
      WsfLocalTrack* track = FindPerceivedTarget(action.targetId);
      WsfPlatform* target = GetSimulation()->GetPlatformByName(WsfStringId(action.targetId));
      if (mMissionRole != MissionRole::Attacker || mPayloadPhase != PayloadPhase::Attack ||
          track == nullptr || target == nullptr || RangeToTrack(*track) > mAttackRange)
      {
         detail = "payload-release-conditions-failed";
         return false;
      }
      target->SetDamageFactor(1.0);
      mPayloadPhase = PayloadPhase::Released;
      std::cout << "UBF_IMPACT|time=" << simTime << "|agent=" << GetPlatform()->GetName()
                << "|target=" << action.targetId << "|damage=" << target->GetDamageFactor() << '\n';
      GetSimulation()->DeletePlatform(simTime + 0.01, GetPlatform());
      detail = "payload-released-one-way-impact:" + action.targetId;
      return true;
   }
   if (action.standardActionType == "CACHE_DATA")
   {
      if (!mStorageEnabled || !mBufferedDataPending)
      {
         detail = "nothing-to-cache";
         return false;
      }
      detail = "status-cached-until-link-recovers";
      return true;
   }
   if (action.standardActionType == "REPORT_STATUS")
   {
      WsfPlatform* target = GetSimulation()->GetPlatformByName(WsfStringId(action.targetId));
      WsfComponentList::RoleIterator<wsf::comm::Comm> sender(*GetPlatform());
      if (target == nullptr || sender.AtEnd())
      {
         detail = "missing-report-target-or-transmitter";
         return false;
      }
      WsfComponentList::RoleIterator<wsf::comm::Comm> receiver(*target);
      if (receiver.AtEnd())
      {
         detail = "report-target-has-no-receiver";
         return false;
      }
      if (!(*sender)->IsTurnedOn() || !(*receiver)->IsTurnedOn())
      {
         if (mMissionLifecycleEnabled)
         {
            detail = "report-link-is-off";
            return false;
         }
         (*sender)->TurnOn(simTime);
         (*receiver)->TurnOn(simTime);
      }
      std::unique_ptr<WsfMessage> message(new WsfMessage(WsfStringId("UBF_STATUS"), GetPlatform()));
      message->SetSizeBytes(64);
      const bool sent = (*sender)->Send(simTime, std::move(message), (*receiver)->GetAddress());
      if (sent) { mBufferedDataPending = false; }
      detail = sent ? "status-message-sent" : "status-message-rejected";
      return sent;
   }
   detail = "unsupported-standard-action";
   return false;
}

void WsfUbfProcessor::Update(double simTime)
{
   WsfProcessor::Update(simTime);
   if (!mController) { return; }
   mController->Submit(Capture(simTime));
   ubf::DecisionTrace trace = mController->Tick(simTime);
   if (mVisualComments && !trace.selected.actions.empty())
   {
      const std::string& primary = trace.selected.actions.front().sourceBehaviorId;
      if (primary != mLastVisualBehavior)
      {
         const std::string mode = !mLearning.enabled ? "RULE_ONLY" :
                                  (mLearning.updateEnabled ? "Q_TRAINING" : "Q_FROZEN");
         GetPlatform()->Comment(simTime, "UBF " + mode + " | " + primary);
         mLastVisualBehavior = primary;
      }
   }
   for (const auto& action : trace.selected.actions)
   {
      std::string detail;
      const bool accepted = Execute(simTime, action, detail);
      ubf::ExecutionFeedback feedback;
      feedback.actionId = action.actionId;
      feedback.status = accepted ? ubf::ActionStatus::Executing : ubf::ActionStatus::Failed;
      feedback.detail = detail;
      feedback.reward = accepted ? action.successReward : -1.0;
      mController->ReportExecution(std::move(feedback));
      std::cout << "UBF_EXEC|time=" << simTime << "|agent=" << trace.agentId
                << "|action=" << action.actionId << "|accepted=" << (accepted ? "true" : "false")
                << "|detail=" << detail << '\n';
   }
   std::cout << trace.ToLine() << '\n';
}
