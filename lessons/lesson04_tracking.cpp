#include "lessons.hpp"
#include "target_motion.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace training {
namespace {
constexpr double kSmallArmorWidthM = 0.135;
constexpr double kLargeArmorWidthM = 0.230;
constexpr double kArmorHeightM = 0.055;
constexpr double kShadowArmorCenterRadiusM = 0.210;
constexpr double kShadowCenterHorizontalGateM = 0.120;
constexpr double kShadowCenterVerticalGateM = 0.060;
constexpr double kShadowCenterSwitchEarlyHorizontalGateM = 0.200;
constexpr double kShadowCenterSwitchMiddleHorizontalGateM = 0.140;
constexpr double kShadowCenterSwitchEarlyVerticalGateM = 0.080;
constexpr double kShadowCenterSwitchMiddleVerticalGateM = 0.060;
constexpr double kShadowCenterSwitchLateHorizontalGateM = 0.100;
constexpr double kShadowCenterSwitchLateVerticalGateM = 0.050;
constexpr double kShadowCenterHardHorizontalGateM = 0.300;
constexpr double kShadowCenterHardVerticalGateM = 0.120;
constexpr unsigned kShadowCenterMaxMissedFrames = 30;
constexpr std::size_t kShadowCenterRecentSamples = 12;
constexpr unsigned kShadowPhaseReanchorFrames = 3;
constexpr double kShadowCenterSwitchEarlySeconds = 0.080;
constexpr double kShadowCenterSwitchMiddleSeconds = 0.160;
constexpr unsigned kShadowBoardConfirmFrames = 2;
constexpr double kShadowImmediateBoardSwitchPhaseRad =
    10.0 * kPi / 180.0;
constexpr double kCaptureArmorSizeRatio = 3.2;
constexpr double kSmallToLargeArmorRatio = 3.5;
constexpr double kLargeToSmallArmorRatio = 2.9;

constexpr double kMinArmorConfidence = 0.50;
constexpr double kMinArmorAreaPx = 20.0;
constexpr double kMinProvisionalArmorConfidence = 0.42;
constexpr double kMinProvisionalArmorAreaPx = 12.0;
constexpr double kCaptureConfidenceWeight = 0.45;
constexpr double kCaptureAreaWeight = 0.30;
constexpr double kCaptureCenterWeight = 0.25;
constexpr double kLockedConfidenceWeight = 0.45;
constexpr double kLockedPositionWeight = 0.35;
constexpr double kLockedSizeWeight = 0.20;
constexpr double kLockedCenterScaleFactor = 3.0;
constexpr double kMinLockedCenterJumpPx = 32.0;
constexpr double kMaxLockedCenterJumpPx = 180.0;
constexpr double kArmorSwitchScoreMargin = 0.08;
constexpr double kArmorSwitchCenterRatio = 0.60;
constexpr double kArmorSwitchMinSizeConsistency = 0.50;
constexpr double kPredictionSeconds = 0.250;
constexpr double kMaxFrameGapSeconds = 0.500;
constexpr double kMaxPlausibleTargetSpeed = 2.0;
constexpr double kTargetYawRateDeadbandRadps = 0.08;
constexpr double kMaxTargetYawRateRadps = 3.5;
constexpr double kMaxMeasuredTargetYawRateRadps = 5.0;
constexpr double kMinUniformRotationRateRadps = 0.15;
constexpr unsigned kStaticMinPhaseSamples = 8;
constexpr double kStaticMinPhaseConfidence = 0.45;
constexpr double kStaticModeMaxYawRateRadps = 0.10;
constexpr double kStaticModeMaxLinearSpeedMps = 0.10;
constexpr double kStaticModeExitYawRateRadps = 0.15;
constexpr double kStaticModeExitLinearSpeedMps = 0.15;
constexpr double kStaticExitRotationMinLinearSpeedMps = 0.06;
constexpr double kStaticExitRotationConfidence = 0.55;
constexpr double kTranslatingModeMinLinearSpeedMps = 0.12;
constexpr double kTranslatingModeMaxYawRateRadps = 0.20;
constexpr unsigned kEnterStaticFrames = 5;
constexpr unsigned kEnterTranslatingFrames = 5;
constexpr unsigned kExitMotionModeFrames = 4;
constexpr unsigned kRotationCandidateEntryFrames = 3;
constexpr double kRotationMinDynamicSpeedMps = 0.12;
constexpr double kRotationCandidateFastSeconds = 0.500;
constexpr double kRotationCandidateMaxSeconds = 1.000;
constexpr double kRotationCandidateStrongRatio = 0.80;
constexpr double kRotationCandidateMinRatio = 0.70;
constexpr unsigned kRotationCandidateMinValidFrames = 20;
constexpr unsigned kRotationCandidateRelaxedMinValidFrames = 28;
constexpr unsigned kRotationCandidateCenterInitSamples = 5;
constexpr unsigned kRotationCandidateMaxDirectionSwitches = 2;
constexpr double kRotationCandidateTimeoutSeconds = 0.200;
constexpr double kRotationCandidatePhaseRecoverySeconds = 0.300;
constexpr unsigned kRotationPhaseRecoveryValidFrames = 2;
constexpr double kRotationDynamicFastRatio = 0.70;
constexpr double kRotationDynamicRelaxedRatio = 0.60;
constexpr double kRotationCenterFastRatio = 0.75;
constexpr double kRotationCenterRelaxedRatio = 0.65;
constexpr double kRotationCenterHighConfidenceRatio = 0.60;
constexpr double kRotationCandidateHighConfidenceSeconds = 0.600;
constexpr double kRotationCandidateHighConfidencePhaseRatio = 0.90;
constexpr double kRotationCandidateHighConfidenceDynamicRatio = 0.90;
constexpr double kRotationCenterStableResidualM = 0.100;
constexpr double kRotationPhaseStableResidualDeg = 12.0;
constexpr double kRotationCenterFixedDriftM = 0.060;
constexpr double kRotationCenterMADFloorM = 0.060;
constexpr double kRotationCenterMatureFilterGain = 0.08;
constexpr double kRotationCenterMatureMaxCorrectionM = 0.010;
constexpr double kRotationCenterCriticalResidualM = 0.250;
constexpr double kRotationPhaseCriticalResidualDeg = 25.0;
constexpr unsigned kRotationCriticalMismatchFrames = 2;
constexpr double kRotationMatureStopWindowSeconds = 0.600;
constexpr double kRotationMatureStopRatio = 0.70;
constexpr double kRotationMatureNoEvidenceSeconds = 1.000;
constexpr double kRotationCriticalFaultSeconds = 0.500;
constexpr double kRotationDegradedFaultSeconds = 1.000;
constexpr double kDefaultRotationPhaseTimeoutSeconds = 0.350;
constexpr double kPhaseWindowSeconds = 0.220;
constexpr double kMinPhaseFitSpanSeconds = 0.060;
constexpr double kMaxPhaseSampleGapSeconds = 0.120;
constexpr double kMaxPhaseStepRad = 20.0 * kPi / 180.0;
constexpr double kPhaseOutlierRad = 6.0 * kPi / 180.0;
constexpr double kPhaseContinuityGateRad = 15.0 * kPi / 180.0;
constexpr double kPositionStopSegmentSeconds = 0.150;
constexpr unsigned kPositionStopMinSamples = 4;
constexpr double kPositionStopFastStaticWindowSeconds = 0.500;
constexpr unsigned kPositionStopFastStaticCount = 3;
constexpr double kPositionStopWindowSeconds = 1.000;
constexpr unsigned kPositionStopWindowStaticCount = 4;
constexpr double kPositionStopHorizontalM = 0.030;
constexpr double kPositionStopVerticalM = 0.020;
constexpr double kPositionStopMaxFrameJumpHorizontalM = 0.100;
constexpr double kPositionStopMaxFrameJumpVerticalM = 0.050;
constexpr unsigned kPositionStopOutlierRebaseFrames = 3;
constexpr double kMinRotationConfidence = 0.35;
constexpr double kInheritedYawRateRelativeTolerance = 0.50;
constexpr double kInheritedYawRateAbsoluteToleranceRadps = 0.60;
constexpr double kInheritedYawRateReferenceFloorRadps = 0.50;
constexpr double kInheritedYawRateBlendGain = 0.15;
constexpr unsigned kInheritedYawRateRejectFits = 3;
constexpr double kInheritedYawRateIgnoreConfidence = 0.20;
constexpr double kInheritedYawRateStopRadps = 0.10;
constexpr double kTranslatingMaxHorizontalAccelerationMps2 = 6.0;
constexpr double kTranslatingMaxVerticalAccelerationMps2 = 3.0;
constexpr double kMinHorizontalSpeedJumpMps = 0.30;
constexpr double kMinVerticalSpeedJumpMps = 0.15;
constexpr double kSpeedDirectionCheckMinMps = 0.30;
constexpr double kSpeedDirectionReversalRad = 120.0 * kPi / 180.0;
constexpr double kRelaxedPositionGateScale = 2.5;
constexpr double kMaxArmorSwitchInnovationM = 0.60;
constexpr double kMaxArmorSwitchDepthRatio = 0.45;
constexpr double kProvisionalSwitchMinInnovationM = 0.18;
constexpr double kProvisionalSwitchMaxInnovationM = 0.75;
constexpr double kProvisionalSwitchMaxVerticalInnovationM = 0.050;
constexpr double kProvisionalSwitchMinSizeConsistency = 0.45;
constexpr double kProvisionalSwitchMaxDepthRatio = 0.40;
constexpr double kSwitchFastConfidence = 0.65;
constexpr double kSwitchFastPhaseGateRad = 12.0 * kPi / 180.0;
constexpr double kSwitchFastMaxInnovationM = 0.70;
constexpr double kSwitchFastMaxVerticalInnovationM = 0.040;
constexpr double kSwitchFastOrbitHorizontalGateM = 0.120;
constexpr double kSwitchFastOrbitVerticalGateM = 0.050;
constexpr unsigned kSwitchEvidenceFrames = 3;
// 以时间为主限制候选窗口，帧数只作为异常高帧率下的兜底。
constexpr unsigned kSwitchWindowFrames = 30;
constexpr double kSwitchWindowSeconds = 0.300;
constexpr double kAlphaBetaPositionGain = 0.50;
constexpr double kAlphaBetaVelocityGain = 0.10;
constexpr double kVerticalVelocitySmoothing = 0.05;
constexpr double kVerticalVelocityDeadbandMps = 0.05;
constexpr double kMaxVerticalVelocityMps = 0.30;
constexpr double kHorizontalInnovationBaseM = 0.04;
constexpr double kVerticalInnovationBaseM = 0.03;
constexpr double kHorizontalInnovationAcceleration = 2.0;
constexpr double kVerticalInnovationAcceleration = 1.0;
constexpr double kMaxHorizontalInnovationM = 0.06;
constexpr double kMaxVerticalInnovationM = 0.04;
constexpr double kSelfMotionInnovationStartMps = 0.30;
constexpr double kSelfMotionInnovationPerMps = 0.04;
constexpr double kMaxSelfMotionInnovationM = 0.06;
constexpr unsigned kStableFramesBeforeOutput = 3;
constexpr double kReprojectionDiagonalRatio = 0.05;
constexpr double kMinReprojectionErrorPx = 2.0;
constexpr double kMaxReprojectionErrorPx = 5.0;
constexpr double kMinTargetDepthM = 0.10;
constexpr double kMaxTargetDepthM = 50.0;
constexpr double kRotatingMatureMaxCoastSeconds = 1.000;
constexpr double kMaxPredictedFireAgeSeconds = 0.080;
constexpr std::size_t kMaxPhaseSamples = 32;
constexpr std::size_t kMaxPnpCandidates = 3;

// 以甲板中心为原点，算三维坐标
std::vector<cv::Point3f> armorObjectPoints(const Armor& armor) {
  const double width = armor.large_armor ? kLargeArmorWidthM : kSmallArmorWidthM;
  const float x = static_cast<float>(width * 0.5);
  const float y = static_cast<float>(kArmorHeightM * 0.5);

  // 与 Armor::corners 的顺序一致：左上、右上、右下、左下。
  return {
      {-x, -y, 0.0F},
      { x, -y, 0.0F},
      { x,  y, 0.0F},
      {-x,  y, 0.0F},
  };
}

  // std::isfinite() 有限数返回 true 排除非数NaN 无穷lnf
bool finitePoint(const cv::Point2f& point) {
  return std::isfinite(point.x) && std::isfinite(point.y);  // x,y Point2f自带
}

  // 算出装甲板面积，剔除过小噪点，作为投影面积 （以甲板中心为原点）
double polygonArea(const std::array<cv::Point2f, 4>& corners) {
  double twice_area = 0.0;
  for (std::size_t i = 0; i < corners.size(); ++i) {
    const auto& a = corners[i];
    const auto& b = corners[(i + 1) % corners.size()];
    // 求三角形二倍面积
    twice_area += static_cast<double>(a.x) * b.y -
                  static_cast<double>(b.x) * a.y;
  }
  return std::abs(twice_area) * 0.5;
}

bool validImageObservation(const Armor& armor) {
  return armor.source == ArmorDetectionSource::kGlobalStrict &&
         std::all_of(armor.corners.begin(), armor.corners.end(), finitePoint) &&
         polygonArea(armor.corners) >= kMinArmorAreaPx &&
         armor.confidence >= kMinArmorConfidence;
         // std::all_of(起始迭代器，结束迭代器，判断函数) 全部满足返回 true
         // 两个模块可自己各自设置置信度
}

bool localShapeAdmissionOk(const Armor& armor) {
  if (armor.source != ArmorDetectionSource::kLocalRelaxed) return true;
  return armor.shape_score >= 0.45 &&
         armor.geometric_confidence >= 0.55;
}

bool validProvisionalImageObservation(const Armor& armor,
                                      const TrackingState& state) {
  const bool rotation_tracking =
      state.initialized &&
      (state.motion_mode == TargetMotionMode::kRotating ||
       state.uniform_rotation_ready ||
       state.angular_rate_inheritance_active ||
       state.rotation_stage != RotationStage::kNone);
  const double minimum_area =
      armor.source == ArmorDetectionSource::kLocalRelaxed
          ? 8.0
          : kMinProvisionalArmorAreaPx;
  const bool shape_admission =
      state.rotation_stage == RotationStage::kMature ||
      localShapeAdmissionOk(armor);
  return rotation_tracking &&
         std::all_of(armor.corners.begin(), armor.corners.end(),
                     finitePoint) &&
         polygonArea(armor.corners) >= minimum_area &&
         armor.confidence >= kMinProvisionalArmorConfidence &&
         shape_admission;
}

// 求装甲板中心坐标
cv::Point2f armorCenter(const Armor& armor) {
  cv::Point2f center{};
  for (const auto& corner : armor.corners) center += corner;
  return center * 0.25F;
}

double armorSizeRatio(const Armor& armor) {
  const double average_width =
      0.5 * (cv::norm(armor.corners[1] - armor.corners[0]) +
             cv::norm(armor.corners[2] - armor.corners[3]));
  const double average_height =
      0.5 * (cv::norm(armor.corners[3] - armor.corners[0]) +
             cv::norm(armor.corners[2] - armor.corners[1]));
  return average_width / std::max(average_height, 1e-6);
}

double armorPixelDiagonal(const Armor& armor) {
  const double average_width =
      0.5 * (cv::norm(armor.corners[1] - armor.corners[0]) +
             cv::norm(armor.corners[2] - armor.corners[3]));
  const double average_height =
      0.5 * (cv::norm(armor.corners[3] - armor.corners[0]) +
             cv::norm(armor.corners[2] - armor.corners[1]));
  return std::hypot(average_width, average_height);
}

void applyArmorSizeHysteresis(Armor& armor, const TrackingState& state) {
  const double ratio = armorSizeRatio(armor);
  if (!state.initialized) {
    armor.large_armor = ratio > kCaptureArmorSizeRatio;
  } else if (ratio >= kSmallToLargeArmorRatio) {
    armor.large_armor = true;
  } else if (ratio <= kLargeToSmallArmorRatio) {
    armor.large_armor = false;
  } else {
    armor.large_armor = state.locked_large_armor;
  }
}

double wrapQuarterTurnPhase(double phase) {
  return std::remainder(phase, 0.5 * kPi);
}

void resetPositionStopEvidence(TrackingState& state) {
  PositionStopDiagnostics& stop = state.position_stop;
  stop.segment_initialized = false;
  stop.segment_started = {};
  stop.last_update = {};
  stop.armor_locked = false;
  stop.locked_armor_index = 0;
  stop.self_motion_offset.setZero();
  stop.last_self_velocity.setZero();
  stop.has_last_self_velocity = false;
  stop.has_last_accepted_position = false;
  stop.last_accepted_position.setZero();
  stop.segment_positions.clear();
  stop.segment_history.clear();
  stop.static_segments_0_5_s = 0;
  stop.static_segments_1_0_s = 0;
  stop.last_segment_samples = 0;
  stop.last_horizontal_delta_m = 0.0;
  stop.last_vertical_delta_m = 0.0;
  stop.last_frame_jump_m = 0.0;
  stop.consecutive_position_outliers = 0;
  stop.discarded_position_outliers = 0;
  stop.last_segment_valid = false;
  stop.last_segment_static = false;
  stop.static_evidence_ready = false;
}

void updatePositionStopWindows(PositionStopDiagnostics& stop,
                               TimePoint timestamp) {
  while (!stop.segment_history.empty()) {
    const double age =
        std::chrono::duration<double>(
            timestamp - stop.segment_history.front().completed)
            .count();
    if (!std::isfinite(age) ||
        age <= kPositionStopWindowSeconds) {
      break;
    }
    stop.segment_history.pop_front();
  }

  stop.static_segments_0_5_s = 0;
  stop.static_segments_1_0_s = 0;
  for (const auto& segment : stop.segment_history) {
    if (!segment.static_segment) continue;
    const double age =
        std::chrono::duration<double>(
            timestamp - segment.completed)
            .count();
    if (age <= kPositionStopFastStaticWindowSeconds) {
      ++stop.static_segments_0_5_s;
    }
    ++stop.static_segments_1_0_s;
  }
  stop.static_evidence_ready =
      stop.static_segments_0_5_s >= kPositionStopFastStaticCount ||
      stop.static_segments_1_0_s >= kPositionStopWindowStaticCount;
}

void pausePositionStopSegment(TrackingState& state) {
  state.position_stop.segment_initialized = false;
  state.position_stop.segment_started = {};
  state.position_stop.segment_positions.clear();
  state.position_stop.has_last_accepted_position = false;
  state.position_stop.consecutive_position_outliers = 0;
}

Eigen::Vector3d medianSegmentPosition(
    const std::deque<Eigen::Vector3d>& positions,
    std::size_t begin, std::size_t end) {
  const std::size_t count = end - begin;
  const std::size_t middle = count / 2;
  std::array<double, 3> values{};
  for (std::size_t axis = 0; axis < 3; ++axis) {
    std::vector<double> coordinates;
    coordinates.reserve(count);
    for (std::size_t i = begin; i < end; ++i) {
      coordinates.push_back(positions[i][axis]);
    }
    std::nth_element(coordinates.begin(),
                     coordinates.begin() + middle,
                     coordinates.end());
    values[axis] = coordinates[middle];
  }
  return Eigen::Vector3d(values[0], values[1], values[2]);
}

void updatePositionStopEvidence(TrackingState& state, TimePoint timestamp,
                                const Eigen::Vector3d& self_velocity,
                                const std::optional<Eigen::Vector3d>& position) {
  if (state.rotation_stage != RotationStage::kMature) return;
  PositionStopDiagnostics& stop = state.position_stop;
  if (stop.last_update.time_since_epoch().count() != 0 &&
      stop.has_last_self_velocity) {
    const double dt =
        std::chrono::duration<double>(timestamp - stop.last_update).count();
    if (std::isfinite(dt) && dt > 0.0) {
      stop.self_motion_offset +=
          0.5 * (stop.last_self_velocity + self_velocity) * dt;
    }
  }
  stop.last_update = timestamp;
  stop.last_self_velocity = self_velocity;
  stop.has_last_self_velocity = true;
  updatePositionStopWindows(stop, timestamp);

  if (!position || !position->allFinite()) {
    pausePositionStopSegment(state);
    return;
  }
  const Eigen::Vector3d compensated_position =
      *position + stop.self_motion_offset;
  if (stop.has_last_accepted_position) {
    const Eigen::Vector3d frame_delta =
        compensated_position - stop.last_accepted_position;
    const double horizontal_jump = std::hypot(frame_delta.x(), frame_delta.y());
    const double vertical_jump = std::abs(frame_delta.z());
    stop.last_frame_jump_m =
        std::hypot(horizontal_jump, vertical_jump);
    if (horizontal_jump > kPositionStopMaxFrameJumpHorizontalM ||
        vertical_jump > kPositionStopMaxFrameJumpVerticalM) {
      ++stop.consecutive_position_outliers;
      ++stop.discarded_position_outliers;
      if (stop.consecutive_position_outliers >=
          kPositionStopOutlierRebaseFrames) {
        stop.segment_initialized = false;
        stop.segment_started = {};
        stop.segment_positions.clear();
        stop.last_accepted_position = compensated_position;
        stop.consecutive_position_outliers = 0;
      }
      return;
    }
    stop.consecutive_position_outliers = 0;
  }
  if (!stop.segment_initialized) {
    stop.segment_initialized = true;
    stop.segment_started = timestamp;
  }
  stop.segment_positions.push_back(compensated_position);
  stop.last_accepted_position = compensated_position;
  stop.has_last_accepted_position = true;
  const double span =
      std::chrono::duration<double>(
          timestamp - stop.segment_started)
          .count();
  if (!std::isfinite(span) || span < kPositionStopSegmentSeconds) return;

  stop.last_segment_samples =
      static_cast<unsigned>(stop.segment_positions.size());
  stop.last_segment_valid =
      stop.last_segment_samples >= kPositionStopMinSamples;
  stop.last_horizontal_delta_m = std::numeric_limits<double>::infinity();
  stop.last_vertical_delta_m = std::numeric_limits<double>::infinity();
  stop.last_segment_static = false;
  if (stop.last_segment_valid) {
    const std::size_t edge_count =
        std::min<std::size_t>(3, stop.last_segment_samples / 2);
    const Eigen::Vector3d start =
        medianSegmentPosition(stop.segment_positions, 0, edge_count);
    const Eigen::Vector3d end = medianSegmentPosition(
        stop.segment_positions,
        stop.segment_positions.size() - edge_count,
        stop.segment_positions.size());
    const Eigen::Vector3d delta = end - start;
    stop.last_horizontal_delta_m = std::hypot(delta.x(), delta.y());
    stop.last_vertical_delta_m = std::abs(delta.z());
    stop.last_segment_static =
        stop.last_horizontal_delta_m <= kPositionStopHorizontalM &&
        stop.last_vertical_delta_m <= kPositionStopVerticalM;
  }

  if (stop.last_segment_valid) {
    stop.segment_history.push_back(
        {timestamp, stop.last_segment_static});
  }
  updatePositionStopWindows(stop, timestamp);

  stop.segment_positions.clear();
  stop.segment_started = timestamp;
}

std::optional<Eigen::Vector3d> armorNormalFromPnp(
    const cv::Vec3d& rvec, const CameraCalibration& calibration,
    const Eigen::Quaterniond& imu_q) {
  if (!calibration.camera_to_gimbal.allFinite() ||
      !imu_q.coeffs().allFinite()) {
    return std::nullopt;
  }

  cv::Matx33d rotation_camera;
  cv::Rodrigues(rvec, rotation_camera);
  const Eigen::Vector3d normal_camera(rotation_camera(0, 2),
                                      rotation_camera(1, 2),
                                      rotation_camera(2, 2));
  const Eigen::Vector3d normal_world =
      imu_q.normalized() *
      (calibration.camera_to_gimbal * normal_camera);
  const double horizontal_norm =
      std::hypot(normal_world.x(), normal_world.y());
  if (!normal_world.allFinite() || horizontal_norm < 1e-4) {
    return std::nullopt;
  }
  Eigen::Vector3d horizontal_normal(normal_world.x(), normal_world.y(), 0.0);
  if (horizontal_normal.norm() < 1e-6) return std::nullopt;
  return horizontal_normal.normalized();
}

std::optional<double> armorPhaseFromNormal(
    const Eigen::Vector3d& horizontal_normal) {
  if (!horizontal_normal.allFinite() ||
      std::hypot(horizontal_normal.x(), horizontal_normal.y()) < 1e-6) {
    return std::nullopt;
  }
  double phase =
      std::fmod(std::atan2(horizontal_normal.y(), horizontal_normal.x()),
                0.5 * kPi);
  if (phase < 0.0) phase += 0.5 * kPi;
  return phase;
}

double outwardNormalSign(const Eigen::Vector3d& armor_position_imu,
                         const Eigen::Vector3d& normal_imu,
                         double fallback_sign) {
  const double horizontal_dot =
      armor_position_imu.x() * normal_imu.x() +
      armor_position_imu.y() * normal_imu.y();
  const double position_norm =
      std::hypot(armor_position_imu.x(), armor_position_imu.y());
  const double normal_norm = std::hypot(normal_imu.x(), normal_imu.y());
  if (position_norm < 1e-6 || normal_norm < 1e-6 ||
      std::abs(horizontal_dot) <
          0.10 * position_norm * normal_norm) {
    return fallback_sign;
  }
  // 可见装甲板的外法向朝向云台，因此中心位于 -normal 一侧。
  return horizontal_dot < 0.0 ? 1.0 : -1.0;
}

void beginAngularRateInheritance(TrackingState& state, TimePoint timestamp,
                                 std::optional<double> phase) {
  state.velocity_reacquire_pending = true;
  state.consecutive_speed_anomalies = 0;
  state.inherited_yaw_rate_consistent_fits = 0;
  state.inherited_yaw_rate_inconsistent_fits = 0;
  state.inherited_target_yaw_rate = state.target_yaw_rate;
  state.inherited_yaw_rate_confidence = state.yaw_rate_confidence;
  state.angular_rate_inheritance_active =
      state.uniform_rotation_ready &&
      std::isfinite(state.target_yaw_rate) &&
      std::isfinite(state.yaw_rate_confidence) &&
      std::abs(state.target_yaw_rate) >= kMinUniformRotationRateRadps &&
      state.yaw_rate_confidence >= kMinRotationConfidence;
  if (!state.angular_rate_inheritance_active) return;

  ++state.phase_estimate.reset_serial;
  state.phase_estimate.reset_reason = PhaseWindowResetReason::kHandoff;
  state.phase_estimate.samples = 0;
  state.phase_estimate.inliers = 0;
  state.phase_estimate.fit_valid = false;
  state.armor_phase_samples.clear();
  if (phase && std::isfinite(*phase)) {
    state.last_armor_phase = *phase;
    state.unwrapped_armor_phase = *phase;
    state.last_rotation_update = timestamp;
    state.armor_phase_samples.push_back({timestamp, *phase});
  } else {
    state.last_armor_phase.reset();
    state.unwrapped_armor_phase = 0.0;
    state.last_rotation_update = timestamp;
  }
}

void updateUniformRotationEstimate(TrackingState& state,
                                  TimePoint timestamp, double phase) {
  if (!std::isfinite(phase)) return;
  state.phase_estimate.fit_valid = false;
  const bool robust_rotation_mode =
      state.motion_mode == TargetMotionMode::kRotating;

  const bool previous_exists =
      state.last_rotation_update.time_since_epoch().count() != 0;
  const double sample_gap =
      previous_exists
          ? std::chrono::duration<double>(timestamp -
                                          state.last_rotation_update)
                .count()
          : std::numeric_limits<double>::infinity();
  if (!state.last_armor_phase || !std::isfinite(sample_gap) ||
      sample_gap <= 0.0 || sample_gap > kMaxPhaseSampleGapSeconds) {
    if (previous_exists) {
      ++state.phase_estimate.reset_serial;
      state.phase_estimate.reset_reason =
          PhaseWindowResetReason::kSampleGap;
      state.phase_estimate.samples = 0;
      state.phase_estimate.inliers = 0;
    }
    state.armor_phase_samples.clear();
    state.last_armor_phase = phase;
    state.unwrapped_armor_phase = phase;
    state.consecutive_phase_outliers = 0;
  } else {
    const double phase_step =
        wrapQuarterTurnPhase(phase - *state.last_armor_phase);
    if (!std::isfinite(phase_step) ||
        std::abs(phase_step) > kMaxPhaseStepRad) {
      if (robust_rotation_mode) {
        ++state.consecutive_phase_outliers;
        state.uniform_rotation_ready = false;
        state.last_rotation_update = timestamp;
        if (state.consecutive_phase_outliers < 3) return;
        ++state.phase_estimate.reset_serial;
        state.phase_estimate.reset_reason =
            PhaseWindowResetReason::kStepOutlierLimit;
        state.phase_estimate.samples = 0;
        state.phase_estimate.inliers = 0;
        state.armor_phase_samples.clear();
        state.unwrapped_armor_phase = phase;
        state.consecutive_phase_outliers = 0;
      } else {
        ++state.phase_estimate.reset_serial;
        state.phase_estimate.reset_reason =
            PhaseWindowResetReason::kStepOutlier;
        state.phase_estimate.samples = 0;
        state.phase_estimate.inliers = 0;
        state.armor_phase_samples.clear();
        state.unwrapped_armor_phase = phase;
        state.consecutive_phase_outliers = 0;
      }
    } else {
      state.unwrapped_armor_phase += phase_step;
      state.consecutive_phase_outliers = 0;
    }
    state.last_armor_phase = phase;
  }

  state.last_rotation_update = timestamp;
  state.armor_phase_samples.push_back(
      {timestamp, state.unwrapped_armor_phase});
  while (!state.armor_phase_samples.empty() &&
         (state.armor_phase_samples.size() > kMaxPhaseSamples ||
          std::chrono::duration<double>(
              timestamp - state.armor_phase_samples.front().timestamp)
                  .count() > kPhaseWindowSeconds)) {
    state.armor_phase_samples.pop_front();
  }
  state.phase_estimate.samples =
      static_cast<unsigned>(state.armor_phase_samples.size());

  if (state.armor_phase_samples.size() < 4) {
    return;
  }
  const TimePoint first_time = state.armor_phase_samples.front().timestamp;
  const double first_phase = state.armor_phase_samples.front().unwrapped_phase;
  const double span =
      std::chrono::duration<double>(timestamp - first_time).count();
  if (!std::isfinite(span) || span < kMinPhaseFitSpanSeconds) {
    state.phase_estimate.span_s = span;
    return;
  }
  state.phase_estimate.span_s = span;

  const auto fitSlope = [&](const auto& samples) {
    double mean_t = 0.0;
    double mean_phase = 0.0;
    for (const auto& sample : samples) {
      mean_t +=
          std::chrono::duration<double>(sample.timestamp - first_time).count();
      mean_phase += sample.unwrapped_phase - first_phase;
    }
    mean_t /= static_cast<double>(samples.size());
    mean_phase /= static_cast<double>(samples.size());

    double numerator = 0.0;
    double denominator = 0.0;
    for (const auto& sample : samples) {
      const double t =
          std::chrono::duration<double>(sample.timestamp - first_time).count();
      const double phase_delta = sample.unwrapped_phase - first_phase;
      numerator += (t - mean_t) * (phase_delta - mean_phase);
      denominator += (t - mean_t) * (t - mean_t);
    }
    if (denominator < 1e-12) {
      return std::pair<double, double>{0.0,
                                       std::numeric_limits<double>::infinity()};
    }
    const double slope = numerator / denominator;
    const double intercept = mean_phase - slope * mean_t;
    double squared_error = 0.0;
    for (const auto& sample : samples) {
      const double t =
          std::chrono::duration<double>(sample.timestamp - first_time).count();
      const double residual =
          sample.unwrapped_phase - first_phase - (intercept + slope * t);
      squared_error += residual * residual;
    }
    return std::pair<double, double>{
        slope, std::sqrt(squared_error / static_cast<double>(samples.size()))};
  };

  const auto initial_fit = fitSlope(state.armor_phase_samples);
  if (!std::isfinite(initial_fit.first) ||
      !std::isfinite(initial_fit.second)) {
    return;
  }

  double mean_t = 0.0;
  for (const auto& sample : state.armor_phase_samples) {
    mean_t +=
        std::chrono::duration<double>(sample.timestamp - first_time).count();
  }
  mean_t /= static_cast<double>(state.armor_phase_samples.size());
  const double initial_intercept =
      [&]() {
        double mean_phase = 0.0;
        for (const auto& sample : state.armor_phase_samples) {
          mean_phase += sample.unwrapped_phase - first_phase;
        }
        mean_phase /= static_cast<double>(state.armor_phase_samples.size());
        return mean_phase - initial_fit.first * mean_t;
      }();

  std::deque<ArmorPhaseSample> inliers;
  double inlier_limit = kPhaseOutlierRad;
  if (robust_rotation_mode) {
    std::vector<double> absolute_residuals;
    absolute_residuals.reserve(state.armor_phase_samples.size());
    for (const auto& sample : state.armor_phase_samples) {
      const double t =
          std::chrono::duration<double>(sample.timestamp - first_time).count();
      const double residual =
          sample.unwrapped_phase - first_phase -
          (initial_intercept + initial_fit.first * t);
      absolute_residuals.push_back(std::abs(residual));
    }
    const std::size_t middle = absolute_residuals.size() / 2;
    std::nth_element(absolute_residuals.begin(),
                     absolute_residuals.begin() + middle,
                     absolute_residuals.end());
    const double residual_mad =
        1.4826 * absolute_residuals[middle];
    inlier_limit = std::clamp(
        3.0 * residual_mad, kPhaseOutlierRad,
        12.0 * kPi / 180.0);
  }
  for (const auto& sample : state.armor_phase_samples) {
    const double t =
        std::chrono::duration<double>(sample.timestamp - first_time).count();
    const double residual =
        sample.unwrapped_phase - first_phase -
        (initial_intercept + initial_fit.first * t);
    if (std::abs(residual) <= inlier_limit) {
      inliers.push_back(sample);
    }
  }
  if (inliers.size() < 4) {
    return;
  }

  const auto final_fit = fitSlope(inliers);
  state.phase_estimate.inliers = static_cast<unsigned>(inliers.size());
  state.phase_estimate.measured_yaw_rate_radps = final_fit.first;
  state.phase_estimate.residual_rad = final_fit.second;
  state.phase_estimate.fit_valid =
      std::isfinite(final_fit.first) && std::isfinite(final_fit.second);
  if (!std::isfinite(final_fit.first) ||
      std::abs(final_fit.first) > kMaxMeasuredTargetYawRateRadps) {
    state.phase_estimate.fit_valid = false;
    if (state.angular_rate_inheritance_active) {
      state.target_yaw_rate = state.inherited_target_yaw_rate;
      state.yaw_rate_confidence =
          std::min(state.yaw_rate_confidence,
                   state.inherited_yaw_rate_confidence * 0.70);
      state.uniform_rotation_ready =
          state.yaw_rate_confidence >= kMinRotationConfidence;
    } else {
      state.yaw_rate_confidence = 0.0;
      state.uniform_rotation_ready = false;
    }
    return;
  }

  const double sample_score =
      std::clamp(static_cast<double>(inliers.size()) / 8.0, 0.0, 1.0);
  const double span_score = std::clamp(span / 0.18, 0.0, 1.0);
  const double noise_score =
      std::clamp(1.0 - final_fit.second /
                           (kPhaseOutlierRad + 1e-6),
                 0.0, 1.0);
  const double measured_yaw_rate_confidence =
      std::clamp(sample_score * span_score * noise_score, 0.0, 1.0);
  double measured_yaw_rate =
      std::clamp(final_fit.first, -kMaxTargetYawRateRadps,
                 kMaxTargetYawRateRadps);
  if (std::abs(measured_yaw_rate) < kTargetYawRateDeadbandRadps) {
    measured_yaw_rate = 0.0;
  }
  state.phase_estimate.measured_yaw_rate_radps = measured_yaw_rate;
  state.phase_estimate.confidence = measured_yaw_rate_confidence;

  if (state.angular_rate_inheritance_active) {
    const double absolute_error =
        std::abs(measured_yaw_rate - state.inherited_target_yaw_rate);
    const double relative_error =
        absolute_error /
        std::max(std::abs(state.inherited_target_yaw_rate),
                 kInheritedYawRateReferenceFloorRadps);
    const bool consistent =
        relative_error <= kInheritedYawRateRelativeTolerance &&
        absolute_error <= kInheritedYawRateAbsoluteToleranceRadps;

    // 低质量拟合只说明本帧证据不足，不能据此反复关闭旋转状态。
    if (measured_yaw_rate_confidence <
        kInheritedYawRateIgnoreConfidence) {
      state.target_yaw_rate = state.inherited_target_yaw_rate;
      state.yaw_rate_confidence =
          std::max(state.yaw_rate_confidence,
                   state.inherited_yaw_rate_confidence * 0.85);
      state.uniform_rotation_ready =
          state.yaw_rate_confidence >= kMinRotationConfidence &&
          std::abs(state.target_yaw_rate) >=
              kMinUniformRotationRateRadps;
      return;
    }

    const bool stop_evidence =
        measured_yaw_rate_confidence >= kMinRotationConfidence &&
        std::abs(measured_yaw_rate) <= kInheritedYawRateStopRadps;
    if (stop_evidence) {
      ++state.inherited_yaw_rate_inconsistent_fits;
      state.inherited_yaw_rate_consistent_fits = 0;
      if (state.inherited_yaw_rate_inconsistent_fits >=
          kInheritedYawRateRejectFits) {
        state.angular_rate_inheritance_active = false;
        state.target_yaw_rate = 0.0;
        state.yaw_rate_confidence = measured_yaw_rate_confidence;
        state.uniform_rotation_ready = false;
        state.inherited_yaw_rate_inconsistent_fits = 0;
      } else {
        state.target_yaw_rate = state.inherited_target_yaw_rate;
        state.yaw_rate_confidence =
            std::max(state.yaw_rate_confidence,
                     state.inherited_yaw_rate_confidence * 0.90);
        state.uniform_rotation_ready = true;
      }
      return;
    }

    if (consistent) {
      ++state.inherited_yaw_rate_consistent_fits;
      state.inherited_yaw_rate_inconsistent_fits = 0;
      state.target_yaw_rate =
          state.inherited_target_yaw_rate +
          kInheritedYawRateBlendGain *
              (measured_yaw_rate -
               state.inherited_target_yaw_rate);
      state.inherited_target_yaw_rate = state.target_yaw_rate;
      state.yaw_rate_confidence =
          std::max({state.yaw_rate_confidence,
                    measured_yaw_rate_confidence,
                    state.inherited_yaw_rate_confidence * 0.90});
      state.inherited_yaw_rate_confidence =
          state.yaw_rate_confidence;
      state.uniform_rotation_ready =
          state.yaw_rate_confidence >= kMinRotationConfidence &&
          std::abs(state.target_yaw_rate) >=
              kMinUniformRotationRateRadps;
    } else {
      if (measured_yaw_rate_confidence < kMinRotationConfidence) {
        state.target_yaw_rate = state.inherited_target_yaw_rate;
        state.yaw_rate_confidence =
            std::max(state.yaw_rate_confidence,
                     state.inherited_yaw_rate_confidence * 0.90);
        state.uniform_rotation_ready = true;
        return;
      }
      ++state.inherited_yaw_rate_inconsistent_fits;
      state.inherited_yaw_rate_consistent_fits = 0;
      if (state.inherited_yaw_rate_inconsistent_fits >=
          kInheritedYawRateRejectFits) {
        state.angular_rate_inheritance_active = false;
        state.target_yaw_rate = measured_yaw_rate;
        state.yaw_rate_confidence = measured_yaw_rate_confidence;
        state.uniform_rotation_ready =
            state.yaw_rate_confidence >= kMinRotationConfidence &&
            std::abs(state.target_yaw_rate) >=
                kMinUniformRotationRateRadps;
      } else {
        state.target_yaw_rate = state.inherited_target_yaw_rate;
        state.yaw_rate_confidence =
            std::max(state.yaw_rate_confidence,
                     state.inherited_yaw_rate_confidence * 0.90);
        state.uniform_rotation_ready = true;
      }
    }
    return;
  }

  if (robust_rotation_mode && state.uniform_rotation_ready &&
      std::abs(state.target_yaw_rate) >= kMinUniformRotationRateRadps &&
      std::abs(measured_yaw_rate) >= kTargetYawRateDeadbandRadps &&
      measured_yaw_rate * state.target_yaw_rate > 0.0) {
    const double filter_gain =
        std::clamp(0.35 + 0.35 * measured_yaw_rate_confidence,
                   0.35, 0.55);
    measured_yaw_rate =
        state.target_yaw_rate +
        filter_gain * (measured_yaw_rate - state.target_yaw_rate);
  }
  state.yaw_rate_confidence = measured_yaw_rate_confidence;
  state.target_yaw_rate = measured_yaw_rate;
  state.uniform_rotation_ready =
      state.yaw_rate_confidence >= kMinRotationConfidence &&
      std::abs(measured_yaw_rate) >= kMinUniformRotationRateRadps;
  state.phase_estimate.measured_yaw_rate_radps = measured_yaw_rate;
  state.phase_estimate.confidence = state.yaw_rate_confidence;
}

void pruneRotationEvidence(TrackingState& state, TimePoint timestamp) {
  while (!state.rotation_evidence_samples.empty() &&
         std::chrono::duration<double>(
             timestamp - state.rotation_evidence_samples.front().timestamp)
                 .count() > kRotationMatureNoEvidenceSeconds) {
    state.rotation_evidence_samples.pop_front();
  }
}

void recordRotationEvidence(TrackingState& state, TimePoint timestamp,
                            bool valid_rotation, bool stop_evidence) {
  pruneRotationEvidence(state, timestamp);
  state.rotation_evidence_samples.push_back(
      {timestamp, valid_rotation, stop_evidence});
  if (state.rotation_evidence_samples.size() > 180) {
    state.rotation_evidence_samples.pop_front();
  }
}

struct MatureStopWindow {
  unsigned samples = 0;
  unsigned stop_samples = 0;
  unsigned rotation_samples = 0;
  double span_s = 0.0;
  double stop_ratio = 0.0;
  double rotation_ratio = 0.0;
  bool satisfied = false;
};

MatureStopWindow evaluateMatureStopWindow(const TrackingState& state,
                                          TimePoint timestamp) {
  MatureStopWindow window;
  TimePoint first_timestamp{};
  for (auto it = state.rotation_evidence_samples.rbegin();
       it != state.rotation_evidence_samples.rend(); ++it) {
    const double age =
        std::chrono::duration<double>(timestamp - it->timestamp).count();
    if (age > kRotationMatureStopWindowSeconds) break;
    // 反向遍历从最新样本开始，持续覆盖后最终保留窗口内最旧样本。
    first_timestamp = it->timestamp;
    ++window.samples;
    window.stop_samples += it->stop_evidence ? 1U : 0U;
    window.rotation_samples += it->valid_rotation ? 1U : 0U;
  }
  if (window.samples == 0 ||
      first_timestamp.time_since_epoch().count() == 0) {
    return window;
  }
  window.span_s =
      std::chrono::duration<double>(timestamp - first_timestamp).count();
  window.stop_ratio =
      static_cast<double>(window.stop_samples) / window.samples;
  window.rotation_ratio =
      static_cast<double>(window.rotation_samples) / window.samples;
  window.satisfied =
      window.samples >= 10 && window.span_s >= 0.5 &&
      window.stop_ratio >= kRotationMatureStopRatio &&
      window.rotation_ratio <= 0.30;
  return window;
}

double frameRatio(unsigned valid_frames, unsigned total_frames) {
  return total_frames > 0
             ? static_cast<double>(valid_frames) /
                   static_cast<double>(total_frames)
             : 0.0;
}

bool candidateCenterRatioWindowActive(const TrackingState& state) {
  return state.rotation_stage == RotationStage::kCandidate &&
         state.rotation_candidate_center_anchor_initialized;
}

unsigned centerRatioValidFrames(const TrackingState& state) {
  return candidateCenterRatioWindowActive(state)
             ? state.rotation_candidate_center_ratio_valid_frames
             : state.rotation_stage_center_valid_frames;
}

unsigned centerRatioFrames(const TrackingState& state) {
  return candidateCenterRatioWindowActive(state)
             ? state.rotation_candidate_center_ratio_frames
             : state.rotation_stage_frames;
}

TimePoint centerRatioWindowStarted(const TrackingState& state) {
  return candidateCenterRatioWindowActive(state)
             ? state.rotation_candidate_center_ratio_started
             : state.rotation_stage_started;
}

void updateMatureModelHealth(TrackingState& state, double center_residual_m,
                             double phase_residual_deg) {
  if (!std::isfinite(center_residual_m) ||
      !std::isfinite(phase_residual_deg)) {
    return;
  }
  const bool stable =
      center_residual_m <= kRotationCenterStableResidualM &&
      phase_residual_deg <= kRotationPhaseStableResidualDeg;
  const bool critical =
      center_residual_m > kRotationCenterCriticalResidualM ||
      phase_residual_deg > kRotationPhaseCriticalResidualDeg;
  if (stable) {
    state.rotation_consecutive_mismatch_frames = 0;
    state.rotation_health = RotationHealth::kStable;
    state.rotation_model_fault_frames = 0;
    return;
  }
  ++state.rotation_model_fault_frames;
  if (!critical) {
    state.rotation_consecutive_mismatch_frames = 0;
    state.rotation_health = RotationHealth::kDegraded;
    return;
  }
  ++state.rotation_consecutive_mismatch_frames;
  state.rotation_health =
      state.rotation_consecutive_mismatch_frames >=
              kRotationCriticalMismatchFrames
          ? RotationHealth::kCritical
          : RotationHealth::kDegraded;
}

void resetRotationStage(TrackingState& state, RotationStage stage) {
  state.rotation_stage = stage;
  state.rotation_stage_started = {};
  state.rotation_stage_frames = 0;
  state.rotation_stage_valid_frames = 0;
  state.rotation_phase_evaluated_frames = 0;
  state.rotation_phase_paused_frames = 0;
  state.rotation_phase_recovery_valid_frames = 0;
  state.rotation_phase_stat_reset_serial =
      state.phase_estimate.reset_serial;
  state.rotation_phase_recovery_active = false;
  state.rotation_stage_center_valid_frames = 0;
  state.rotation_candidate_center_ratio_frames = 0;
  state.rotation_candidate_center_ratio_valid_frames = 0;
  state.rotation_candidate_center_ratio_started = {};
  state.rotation_stage_dynamic_valid_frames = 0;
  state.rotation_direction_switches = 0;
  state.rotation_direction_sign = 0;
  state.rotation_suspicion_frames = 0;
  state.rotation_health = RotationHealth::kStable;
  state.rotation_model_fault_frames = 0;
  state.rotation_consecutive_mismatch_frames = 0;
  state.rotation_fault_started = {};
  state.rotation_center_residual_m =
      std::numeric_limits<double>::infinity();
  state.rotation_phase_residual_deg = 180.0;
  state.rotation_center_jitter_m =
      std::numeric_limits<double>::infinity();
  state.rotation_center_mad_m =
      std::numeric_limits<double>::infinity();
  state.rotation_candidate_center_anchor_initialized = false;
  state.rotation_candidate_center_anchor_imu.setZero();
  state.rotation_center_diagnostics = RotationCenterDiagnostics{};
}

void clearRotationCenterState(TrackingState& state) {
  state.shadow_center_initialized = false;
  state.shadow_center_imu.setZero();
  state.rotation_center_drift_m =
      std::numeric_limits<double>::infinity();
  state.rotation_center_jitter_m =
      std::numeric_limits<double>::infinity();
  state.rotation_center_mad_m =
      std::numeric_limits<double>::infinity();
  state.rotation_candidate_center_anchor_initialized = false;
  state.rotation_candidate_center_anchor_imu.setZero();
  state.shadow_center_misses = 0;
  state.shadow_pending_board_index = 0;
  state.shadow_pending_board_frames = 0;
  state.shadow_center_recent.clear();
}

void resetTargetStateForUnknown(
    TrackingState& state,
    PhaseWindowResetReason phase_reset_reason =
        PhaseWindowResetReason::kUnknownReset) {
  state.initialized = false;
  state.missed_frames = 0;
  state.continuous_valid_frames = 0;
  state.last_timestamp = {};
  state.position_imu.setZero();
  state.velocity_imu.setZero();
  state.target_velocity_world.setZero();
  state.last_self_velocity.setZero();
  state.target_yaw_rate = 0.0;
  state.yaw_rate_confidence = 0.0;
  state.uniform_rotation_ready = false;
  state.rotation_lead_valid = false;
  state.last_rotation_evidence = {};
  state.last_rotation_anchor = {};
  state.consecutive_phase_outliers = 0;
  resetRotationStage(state, RotationStage::kNone);
  clearRotationCenterState(state);
  resetPositionStopEvidence(state);
  state.rotation_evidence_samples.clear();
  state.angular_rate_inheritance_active = false;
  state.inherited_target_yaw_rate = 0.0;
  state.inherited_yaw_rate_confidence = 0.0;
  state.inherited_yaw_rate_consistent_fits = 0;
  state.inherited_yaw_rate_inconsistent_fits = 0;
  state.consecutive_speed_anomalies = 0;
  ++state.phase_estimate.reset_serial;
  state.phase_estimate.reset_reason = phase_reset_reason;
  state.phase_estimate.samples = 0;
  state.phase_estimate.inliers = 0;
  state.phase_estimate.span_s = 0.0;
  state.phase_estimate.measured_yaw_rate_radps = 0.0;
  state.phase_estimate.confidence = 0.0;
  state.phase_estimate.residual_rad = 0.0;
  state.phase_estimate.fit_valid = false;
  state.armor_phase_samples.clear();
  state.last_armor_phase.reset();
  state.unwrapped_armor_phase = 0.0;
  state.last_rotation_update = {};
  state.pending_switch_frames = 0;
  state.switch_window_frames = 0;
  state.pending_switch_timestamp = {};
  state.pending_switch_position.setZero();
  state.pending_switch_large_armor = false;
  state.velocity_reacquire_pending = false;
  state.shadow_center_ever_initialized = false;
  state.shadow_normal_sign = -1.0;
  state.shadow_center_phase = 0.0;
  state.shadow_phase_last_update = {};
  state.shadow_phase_reject_frames = 0;
  state.shadow_center_board_index = 0;
  state.shadow_last_center_continuous = false;
  state.shadow_last_phase_continuous = false;
  state.selected_armor_index = 0;
  state.locked_armor_center = {};
  state.local_detection_roi = {};
  state.locked_bar_hints = {};
  state.next_anchor = {};
  state.next_anchor_last_seen = {};
  state.current_pair_last_observed = {};
  state.handoff_latch_until = {};
  state.locked_armor_area = 0.0;
  state.locked_large_armor = false;
  state.pnp_rvec.setZero();
  state.pnp_tvec.setZero();
  state.motion_mode = TargetMotionMode::kUnknown;
  state.candidate_motion_mode = TargetMotionMode::kUnknown;
  state.motion_mode_candidate_frames = 0;
}

bool enterUnknownMotionMode(TrackingState& state) {
  if (state.motion_mode == TargetMotionMode::kUnknown) return false;
  resetTargetStateForUnknown(state);
  return true;
}

void recordRotationStageEvent(TrackingState& state, RotationStage next,
                              RotationStageChangeReason reason,
                              TimePoint timestamp, bool pose_fresh) {
  RotationStageEvent event;
  event.previous = state.rotation_stage;
  event.current = next;
  event.reason = reason;
  event.health_before = state.rotation_health;
  event.yaw_rate = state.target_yaw_rate;
  event.yaw_rate_confidence = state.yaw_rate_confidence;
  event.valid_ratio =
      frameRatio(state.rotation_stage_valid_frames,
                 state.rotation_phase_evaluated_frames);
  event.center_valid_ratio =
      frameRatio(centerRatioValidFrames(state), centerRatioFrames(state));
  event.dynamic_valid_ratio =
      frameRatio(state.rotation_stage_dynamic_valid_frames,
                 state.rotation_stage_frames);
  event.stage_age_ms =
      state.rotation_stage_started.time_since_epoch().count() == 0
          ? 0.0
          : std::chrono::duration<double, std::milli>(
                timestamp - state.rotation_stage_started)
                .count();
  const TimePoint center_ratio_started =
      centerRatioWindowStarted(state);
  event.center_ratio_window_ms =
      center_ratio_started.time_since_epoch().count() == 0
          ? 0.0
          : std::chrono::duration<double, std::milli>(
                timestamp - center_ratio_started)
                .count();
  event.valid_frames = state.rotation_stage_valid_frames;
  event.phase_frames = state.rotation_phase_evaluated_frames;
  event.phase_paused_frames = state.rotation_phase_paused_frames;
  event.center_ratio_valid_frames = centerRatioValidFrames(state);
  event.center_ratio_frames = centerRatioFrames(state);
  event.direction_switches = state.rotation_direction_switches;
  event.consecutive_mismatch_frames =
      state.rotation_consecutive_mismatch_frames;
  event.center_anchor_ready =
      state.rotation_candidate_center_anchor_initialized;
  event.center_samples = state.shadow_center_recent.size();
  event.center_diagnostics = state.rotation_center_diagnostics;
  event.center_residual_m = state.rotation_center_residual_m;
  event.center_drift_m = state.rotation_center_drift_m;
  event.center_jitter_m = state.rotation_center_jitter_m;
  event.center_mad_m = state.rotation_center_mad_m;
  event.phase_residual_deg = state.rotation_phase_residual_deg;
  event.model_fault_frames = state.rotation_model_fault_frames;
  event.model_age_ms =
      state.last_rotation_anchor.time_since_epoch().count() == 0
          ? -1.0
          : std::chrono::duration<double, std::milli>(
                timestamp - state.last_rotation_anchor)
                .count();
  event.fault_age_ms =
      state.rotation_fault_started.time_since_epoch().count() == 0
          ? 0.0
          : std::chrono::duration<double, std::milli>(
                timestamp - state.rotation_fault_started)
                .count();
  event.pose_fresh = pose_fresh;
  if (state.rotation_stage_events.size() >= 8) {
    state.rotation_stage_events.pop_front();
  }
  state.rotation_stage_events.push_back(event);
}

void enterRotationStage(TrackingState& state, RotationStage stage,
                        TimePoint timestamp, bool valid_evidence,
                        bool center_evidence, bool dynamic_evidence,
                        RotationStageChangeReason reason, bool pose_fresh) {
  const bool center_was_initialized = state.shadow_center_initialized;
  const Eigen::Vector3d inherited_center = state.shadow_center_imu;
  recordRotationStageEvent(state, stage, reason, timestamp, pose_fresh);
  resetRotationStage(state, stage);
  resetPositionStopEvidence(state);
  if (stage == RotationStage::kCandidate) {
    clearRotationCenterState(state);
  } else if (stage == RotationStage::kMature && center_was_initialized) {
    // 成熟旋转直接继承候选阶段已经建立的鲁棒中心。
    state.shadow_center_initialized = true;
    state.shadow_center_imu = inherited_center;
  }
  state.rotation_stage_started = timestamp;
  state.rotation_stage_frames = 1;
  state.rotation_stage_valid_frames = valid_evidence ? 1 : 0;
  state.rotation_phase_evaluated_frames = 1;
  state.rotation_phase_paused_frames = 0;
  state.rotation_phase_recovery_valid_frames = 0;
  state.rotation_phase_stat_reset_serial =
      state.phase_estimate.reset_serial;
  state.rotation_phase_recovery_active = false;
  state.rotation_stage_center_valid_frames = center_evidence ? 1 : 0;
  state.rotation_stage_dynamic_valid_frames = dynamic_evidence ? 1 : 0;
  state.rotation_direction_sign =
      valid_evidence && std::isfinite(state.target_yaw_rate)
          ? (state.target_yaw_rate >= 0.0 ? 1 : -1)
          : 0;
  state.rotation_evidence_samples.clear();
  if (valid_evidence) {
    state.rotation_evidence_samples.push_back(
        {timestamp, true, false});
  }
  if (stage == RotationStage::kMature && valid_evidence) {
    state.last_rotation_anchor = timestamp;
  }
}

void exitRotationMode(TrackingState& state, TimePoint timestamp,
                      RotationStageChangeReason reason, bool pose_fresh) {
  recordRotationStageEvent(state, RotationStage::kNone, reason, timestamp,
                           pose_fresh);
  resetTargetStateForUnknown(state);
}

void abortMatureRotation(TrackingState& state, TimePoint timestamp,
                         RotationStageChangeReason reason,
                         bool pose_fresh = false) {
  if (state.rotation_stage != RotationStage::kMature) return;
  exitRotationMode(state, timestamp, reason, pose_fresh);
}

bool updateMatureFaultTimer(TrackingState& state, TimePoint timestamp) {
  if (state.rotation_stage != RotationStage::kMature) return false;
  if (state.rotation_health == RotationHealth::kStable) {
    state.rotation_fault_started = {};
    return false;
  }
  if (state.rotation_fault_started.time_since_epoch().count() == 0) {
    state.rotation_fault_started = timestamp;
    return false;
  }
  const double fault_age =
      std::chrono::duration<double>(
          timestamp - state.rotation_fault_started)
          .count();
  const double threshold =
      state.rotation_health == RotationHealth::kCritical
          ? kRotationCriticalFaultSeconds
          : kRotationDegradedFaultSeconds;
  if (std::isfinite(fault_age) && fault_age >= threshold) {
    state.rotation_health = RotationHealth::kCritical;
    abortMatureRotation(
        state, timestamp,
        RotationStageChangeReason::kModelFault, false);
    return true;
  }
  return false;
}

void updateRotationStageTimeouts(TimePoint timestamp, TrackingState& state) {
  if (state.rotation_stage == RotationStage::kNone ||
      state.rotation_stage_started.time_since_epoch().count() == 0) {
    return;
  }
  const TimePoint valid_reference =
      std::max(state.last_rotation_evidence, state.rotation_stage_started);
  const double invalid_age =
      std::chrono::duration<double>(timestamp - valid_reference).count();
  if (!std::isfinite(invalid_age) || invalid_age < 0.0) return;

  switch (state.rotation_stage) {
    case RotationStage::kCandidate:
      if (invalid_age >
          (state.rotation_phase_recovery_active
               ? kRotationCandidatePhaseRecoverySeconds
               : kRotationCandidateTimeoutSeconds)) {
        recordRotationStageEvent(
            state, RotationStage::kNone,
            RotationStageChangeReason::kCandidateTimeout, timestamp, false);
        resetRotationStage(state, RotationStage::kNone);
        clearRotationCenterState(state);
      }
      break;
    case RotationStage::kMature:
      if (updateMatureFaultTimer(state, timestamp)) break;
      if (invalid_age > kRotationMatureNoEvidenceSeconds) {
        abortMatureRotation(
            state, timestamp,
            RotationStageChangeReason::kRotationTimeout, false);
      }
      break;
    default:
      break;
  }
}

bool advanceRotationStage(TrackingState& state, TimePoint timestamp,
                          bool rotation_lead_ready, bool center_ready,
                          bool dynamic_ready) {
  if (state.rotation_stage == RotationStage::kNone) {
    if (!rotation_lead_ready || !dynamic_ready) {
      state.rotation_suspicion_frames = 0;
      return false;
    }
    ++state.rotation_suspicion_frames;
    if (state.rotation_suspicion_frames < kRotationCandidateEntryFrames) {
      return false;
    }
    enterRotationStage(state, RotationStage::kCandidate, timestamp, true,
                       center_ready, dynamic_ready,
                       RotationStageChangeReason::kCandidateEntered, true);
    return false;
  }

  ++state.rotation_stage_frames;
  const bool phase_statistics_active =
      state.rotation_stage == RotationStage::kCandidate;
  if (phase_statistics_active &&
      state.phase_estimate.reset_serial !=
          state.rotation_phase_stat_reset_serial) {
    state.rotation_phase_stat_reset_serial =
        state.phase_estimate.reset_serial;
    state.rotation_phase_recovery_active = true;
    state.rotation_phase_recovery_valid_frames = 0;
  }
  if (phase_statistics_active &&
      state.rotation_phase_recovery_active) {
    if (rotation_lead_ready) {
      ++state.rotation_phase_recovery_valid_frames;
      if (state.rotation_phase_recovery_valid_frames >=
          kRotationPhaseRecoveryValidFrames) {
        state.rotation_phase_recovery_active = false;
      }
    } else {
      state.rotation_phase_recovery_valid_frames = 0;
    }
  }
  const bool count_phase_frame =
      !phase_statistics_active ||
      !state.rotation_phase_recovery_active;
  if (!count_phase_frame) {
    ++state.rotation_phase_paused_frames;
  } else {
    ++state.rotation_phase_evaluated_frames;
    if (rotation_lead_ready) {
      ++state.rotation_stage_valid_frames;
      const int direction = state.target_yaw_rate >= 0.0 ? 1 : -1;
      if (state.rotation_direction_sign != 0 &&
          direction != state.rotation_direction_sign) {
        ++state.rotation_direction_switches;
      }
      state.rotation_direction_sign = direction;
    }
  }
  if (center_ready) {
    ++state.rotation_stage_center_valid_frames;
  }
  if (candidateCenterRatioWindowActive(state)) {
    ++state.rotation_candidate_center_ratio_frames;
    if (center_ready) {
      ++state.rotation_candidate_center_ratio_valid_frames;
    }
  }
  if (dynamic_ready) {
    ++state.rotation_stage_dynamic_valid_frames;
  }

  const double stage_seconds =
      std::chrono::duration<double>(
          timestamp - state.rotation_stage_started)
          .count();
  const double phase_ratio =
      frameRatio(state.rotation_stage_valid_frames,
                 state.rotation_phase_evaluated_frames);
  const double center_ratio =
      frameRatio(centerRatioValidFrames(state), centerRatioFrames(state));
  const double dynamic_ratio =
      frameRatio(state.rotation_stage_dynamic_valid_frames,
                 state.rotation_stage_frames);

  if (state.rotation_stage == RotationStage::kCandidate) {
    const bool direction_stable =
        state.rotation_direction_switches <=
        kRotationCandidateMaxDirectionSwitches;
    unsigned fast_fail = 0;
    if (stage_seconds < kRotationCandidateFastSeconds) {
      fast_fail |= kRotationGateStageTime;
    }
    if (state.rotation_stage_valid_frames <
        kRotationCandidateMinValidFrames) {
      fast_fail |= kRotationGateValidFrames;
    }
    if (!direction_stable) fast_fail |= kRotationGateDirection;
    if (phase_ratio < kRotationCandidateStrongRatio) {
      fast_fail |= kRotationGatePhaseRatio;
    }
    if (center_ratio < kRotationCenterFastRatio) {
      fast_fail |= kRotationGateCenterRatio;
    }
    if (dynamic_ratio < kRotationDynamicFastRatio) {
      fast_fail |= kRotationGateDynamicRatio;
    }

    unsigned relaxed_fail = 0;
    if (stage_seconds < 0.7) {
      relaxed_fail |= kRotationGateStageTime;
    }
    if (state.rotation_stage_valid_frames <
        kRotationCandidateRelaxedMinValidFrames) {
      relaxed_fail |= kRotationGateValidFrames;
    }
    if (!direction_stable) relaxed_fail |= kRotationGateDirection;
    if (phase_ratio < kRotationCandidateMinRatio) {
      relaxed_fail |= kRotationGatePhaseRatio;
    }
    if (center_ratio < kRotationCenterRelaxedRatio) {
      relaxed_fail |= kRotationGateCenterRatio;
    }
    if (dynamic_ratio < kRotationDynamicRelaxedRatio) {
      relaxed_fail |= kRotationGateDynamicRatio;
    }

    MotionDecisionDiagnostics& diagnostics =
        state.motion_diagnostics;
    diagnostics.candidate_fast_fail_mask = fast_fail;
    diagnostics.candidate_relaxed_fail_mask = relaxed_fail;
    diagnostics.candidate_stage_ms = stage_seconds * 1000.0;
    diagnostics.candidate_frames = state.rotation_stage_frames;
    diagnostics.candidate_valid_frames =
        state.rotation_stage_valid_frames;
    diagnostics.candidate_phase_frames =
        state.rotation_phase_evaluated_frames;
    diagnostics.candidate_phase_paused_frames =
        state.rotation_phase_paused_frames;
    diagnostics.candidate_phase_ratio = phase_ratio;
    diagnostics.candidate_center_ratio = center_ratio;
    diagnostics.candidate_dynamic_ratio = dynamic_ratio;
    diagnostics.candidate_direction_switches =
        state.rotation_direction_switches;

    const bool high_confidence_center_exception =
        stage_seconds >= kRotationCandidateHighConfidenceSeconds &&
        state.rotation_stage_valid_frames >=
            kRotationCandidateRelaxedMinValidFrames &&
        direction_stable &&
        phase_ratio >= kRotationCandidateHighConfidencePhaseRatio &&
        dynamic_ratio >= kRotationCandidateHighConfidenceDynamicRatio &&
        center_ratio >= kRotationCenterHighConfidenceRatio;
    const bool confirmed =
        fast_fail == 0 || relaxed_fail == 0 ||
        high_confidence_center_exception;
    if (confirmed) {
      enterRotationStage(state, RotationStage::kMature, timestamp,
                         rotation_lead_ready, center_ready, dynamic_ready,
                         RotationStageChangeReason::kRotationConfirmed, true);
      state.motion_mode = TargetMotionMode::kRotating;
      state.candidate_motion_mode = TargetMotionMode::kUnknown;
      state.motion_mode_candidate_frames = 0;
      return true;
    }
    if (stage_seconds >= kRotationCandidateMaxSeconds) {
      recordRotationStageEvent(
          state, RotationStage::kNone,
          RotationStageChangeReason::kCandidateTimeout, timestamp, true);
      resetRotationStage(state, RotationStage::kNone);
      clearRotationCenterState(state);
    }
    return false;
  }

  const MatureStopWindow stop_window =
      evaluateMatureStopWindow(state, timestamp);
  MotionDecisionDiagnostics& diagnostics =
      state.motion_diagnostics;
  diagnostics.stop_window_samples = stop_window.samples;
  diagnostics.stop_window_stop_samples = stop_window.stop_samples;
  diagnostics.stop_window_rotation_samples =
      stop_window.rotation_samples;
  diagnostics.stop_window_span_s = stop_window.span_s;
  diagnostics.stop_window_stop_ratio = stop_window.stop_ratio;
  diagnostics.stop_window_rotation_ratio =
      stop_window.rotation_ratio;
  diagnostics.stop_window_satisfied = stop_window.satisfied;
  const bool position_static_exit =
      state.position_stop.static_evidence_ready;
  if (state.rotation_stage == RotationStage::kMature &&
      (stop_window.satisfied || position_static_exit)) {
    exitRotationMode(
        state, timestamp,
        position_static_exit
            ? RotationStageChangeReason::kPositionStopped
            : RotationStageChangeReason::kRotationStopped,
        true);
    return false;
  }
  return state.rotation_stage == RotationStage::kMature;
}

void holdUniformRotationState(TimePoint timestamp, TrackingState& state) {
  updateRotationStageTimeouts(timestamp, state);
  if (state.last_rotation_update.time_since_epoch().count() == 0) return;
  const double age =
      std::chrono::duration<double>(timestamp - state.last_rotation_update)
          .count();
  const double hold_seconds =
      state.rotation_stage == RotationStage::kMature
          ? kRotationMatureNoEvidenceSeconds
          : kDefaultRotationPhaseTimeoutSeconds;
  if (!std::isfinite(age) || age <= hold_seconds) return;

  if (state.rotation_stage != RotationStage::kNone) {
    abortMatureRotation(
        state, timestamp,
        RotationStageChangeReason::kPhaseTimeout, false);
    state.phase_estimate.reset_reason =
        PhaseWindowResetReason::kHoldTimeout;
    return;
  }
  if (enterUnknownMotionMode(state)) {
    state.phase_estimate.reset_reason =
        PhaseWindowResetReason::kHoldTimeout;
  }
}

bool updateMotionMode(TrackingState& state, double observed_world_speed,
                      bool center_ready, TimePoint timestamp) {
  if (!std::isfinite(observed_world_speed)) observed_world_speed = 0.0;
  const bool was_unknown =
      state.motion_mode == TargetMotionMode::kUnknown;
  MotionDecisionDiagnostics& diagnostics =
      state.motion_diagnostics;
  const double absolute_yaw_rate = std::abs(state.target_yaw_rate);
  const bool rotation_lead_ready =
      state.uniform_rotation_ready &&
      absolute_yaw_rate >= kMinUniformRotationRateRadps &&
      state.yaw_rate_confidence >= kMinRotationConfidence;
  const bool dynamic_ready =
      observed_world_speed >= kRotationMinDynamicSpeedMps;
  if (rotation_lead_ready) {
    state.last_rotation_evidence = timestamp;
  }
  const bool stop_evidence =
      state.yaw_rate_confidence >= kStaticExitRotationConfidence &&
      absolute_yaw_rate <= kStaticModeMaxYawRateRadps;
  const bool phase_stable =
      state.armor_phase_samples.size() >= kStaticMinPhaseSamples &&
      state.yaw_rate_confidence >= kStaticMinPhaseConfidence;
  const bool static_evidence =
      phase_stable &&
      absolute_yaw_rate <= kStaticModeMaxYawRateRadps &&
      observed_world_speed <= kStaticModeMaxLinearSpeedMps;
  const bool translation_evidence =
      absolute_yaw_rate <= kTranslatingModeMaxYawRateRadps &&
      observed_world_speed >= kTranslatingModeMinLinearSpeedMps;
  const bool trans_rotation_hold =
      state.motion_mode == TargetMotionMode::kTranslating &&
      (rotation_lead_ready ||
       state.rotation_stage == RotationStage::kCandidate);

  diagnostics.rotation_lead_ready = rotation_lead_ready;
  diagnostics.center_ready = center_ready;
  diagnostics.dynamic_ready = dynamic_ready;
  diagnostics.phase_stable = phase_stable;
  diagnostics.stop_evidence = stop_evidence;
  diagnostics.static_evidence = static_evidence;
  diagnostics.translation_evidence = translation_evidence;
  diagnostics.trans_rotation_hold = trans_rotation_hold;
  diagnostics.observed_world_speed_mps = observed_world_speed;
  diagnostics.mature_mode_evaluated =
      state.rotation_stage == RotationStage::kMature;
  TargetMotionMode evidence = TargetMotionMode::kUnknown;
  if (static_evidence) {
    evidence = TargetMotionMode::kStatic;
  } else if (translation_evidence) {
    evidence = TargetMotionMode::kTranslating;
  }
  bool motion_mode_switch_input = false;
  bool static_rotation_exit = false;
  if (state.motion_mode == TargetMotionMode::kStatic) {
    const bool translation_exit =
        observed_world_speed > kStaticModeExitLinearSpeedMps;
    static_rotation_exit =
        state.uniform_rotation_ready &&
        absolute_yaw_rate > kStaticModeExitYawRateRadps &&
        state.yaw_rate_confidence >=
            kStaticExitRotationConfidence &&
        observed_world_speed >=
            kStaticExitRotationMinLinearSpeedMps;
    motion_mode_switch_input =
        translation_exit || static_rotation_exit;
  } else if (state.motion_mode == TargetMotionMode::kTranslating) {
    motion_mode_switch_input =
        !trans_rotation_hold &&
        evidence != TargetMotionMode::kTranslating;
  }
  recordRotationEvidence(state, timestamp, rotation_lead_ready,
                         stop_evidence);
  const bool pause_rotation_stage =
      motion_mode_switch_input &&
      state.rotation_stage != RotationStage::kMature;
  if (pause_rotation_stage) {
    state.rotation_suspicion_frames = 0;
  }
  const bool rotation_mode_active =
      !pause_rotation_stage &&
      advanceRotationStage(state, timestamp, rotation_lead_ready,
                           center_ready, dynamic_ready);
  if (!was_unknown &&
      state.motion_mode == TargetMotionMode::kUnknown) {
    return true;
  }
  state.rotation_lead_valid =
      rotation_lead_ready && rotation_mode_active;
  diagnostics.translation_ignored_by_rotation =
      rotation_mode_active && translation_evidence;
  if (rotation_mode_active) {
    state.motion_mode = TargetMotionMode::kRotating;
    state.motion_mode_candidate_frames = 0;
    return false;
  }

  if (state.motion_mode != TargetMotionMode::kUnknown) {
    if (state.motion_mode == TargetMotionMode::kRotating) {
      enterUnknownMotionMode(state);
      return true;
    }
    if (state.motion_mode == TargetMotionMode::kStatic) {
      const bool translation_exit =
          observed_world_speed > kStaticModeExitLinearSpeedMps;
      if (!translation_exit && !static_rotation_exit) {
        state.motion_mode_candidate_frames = 0;
        return false;
      }
      if (++state.motion_mode_candidate_frames >=
          kExitMotionModeFrames) {
        enterUnknownMotionMode(state);
        return true;
      }
      return false;
    }
    if (trans_rotation_hold) {
      state.motion_mode_candidate_frames = 0;
      return false;
    }
    if (evidence == state.motion_mode) {
      state.motion_mode_candidate_frames = 0;
      return false;
    }
    if (++state.motion_mode_candidate_frames >=
        kExitMotionModeFrames) {
      enterUnknownMotionMode(state);
      return true;
    }
    return false;
  }

  if (evidence == TargetMotionMode::kUnknown) {
    state.candidate_motion_mode = TargetMotionMode::kUnknown;
    state.motion_mode_candidate_frames = 0;
    return false;
  }
  if (state.candidate_motion_mode != evidence) {
    state.candidate_motion_mode = evidence;
    state.motion_mode_candidate_frames = 1;
    return false;
  }
  ++state.motion_mode_candidate_frames;
  const unsigned required_frames =
      evidence == TargetMotionMode::kStatic
          ? kEnterStaticFrames
          : kEnterTranslatingFrames;
  if (state.motion_mode_candidate_frames >= required_frames) {
    // unknown 入口已经完成一次硬重置；后续确认 static/trans 时保留
    // 当前候选证据，让候选自行决定成熟或超时。
    state.motion_mode = evidence;
    state.motion_mode_candidate_frames = 0;
    state.rotation_lead_valid = false;
  }
  return false;
}

struct ArmorSelection {
  std::size_t index = 0;
  cv::Point2f center{};
  double area = 0.0;
  double score = -1.0;
  bool near_locked_armor = false;
  bool provisional_only = false;
};

struct PnpObservation {
  ArmorSelection selection;
  Armor armor;
  cv::Vec3d rvec{};
  cv::Vec3d tvec{};
  Eigen::Vector3d position_imu = Eigen::Vector3d::Zero();
  std::optional<Eigen::Vector3d> normal_imu;
  std::optional<double> phase;
  double phase_error = std::numeric_limits<double>::infinity();
  double horizontal_innovation = 0.0;
  double vertical_innovation = 0.0;
  double normalized_position_score = 0.0;
  double size_consistency = 0.0;
  double depth_change_ratio = 0.0;
  bool strict_position_association = false;
};

bool isAnomalousTranslatingVelocity(
    const Eigen::Vector3d& measured_world_velocity,
    const Eigen::Vector3d& estimated_world_velocity, double dt) {
  if (!measured_world_velocity.allFinite() ||
      !estimated_world_velocity.allFinite() || !std::isfinite(dt) ||
      dt <= 0.0) {
    return true;
  }
  if (measured_world_velocity.norm() > kMaxPlausibleTargetSpeed) {
    return true;
  }

  const Eigen::Vector3d velocity_jump =
      measured_world_velocity - estimated_world_velocity;
  const double horizontal_jump =
      std::hypot(velocity_jump.x(), velocity_jump.y());
  const double vertical_jump = std::abs(velocity_jump.z());
  const double horizontal_jump_limit =
      std::max(kMinHorizontalSpeedJumpMps,
               kTranslatingMaxHorizontalAccelerationMps2 * dt);
  const double vertical_jump_limit =
      std::max(kMinVerticalSpeedJumpMps,
               kTranslatingMaxVerticalAccelerationMps2 * dt);
  if (horizontal_jump > horizontal_jump_limit ||
      vertical_jump > vertical_jump_limit) {
    return true;
  }

  const Eigen::Vector2d measured_horizontal(
      measured_world_velocity.x(), measured_world_velocity.y());
  const Eigen::Vector2d estimated_horizontal(
      estimated_world_velocity.x(), estimated_world_velocity.y());
  const double measured_speed = measured_horizontal.norm();
  const double estimated_speed = estimated_horizontal.norm();
  if (measured_speed >= kSpeedDirectionCheckMinMps &&
      estimated_speed >= kSpeedDirectionCheckMinMps) {
    const double cosine =
        std::clamp(measured_horizontal.dot(estimated_horizontal) /
                       (measured_speed * estimated_speed),
                   -1.0, 1.0);
    if (std::acos(cosine) > kSpeedDirectionReversalRad) {
      return true;
    }
  }
  return false;
}

struct ShadowCenterGate {
  double horizontal = kShadowCenterHorizontalGateM;
  double vertical = kShadowCenterVerticalGateM;
};

ShadowCenterGate shadowCenterGate(const TrackingState& state,
                                  TimePoint timestamp) {
  ShadowCenterGate gate;
  if (state.pending_switch_frames == 0 ||
      state.pending_switch_timestamp.time_since_epoch().count() == 0) {
    return gate;
  }

  const double age =
      std::chrono::duration<double>(
          timestamp - state.pending_switch_timestamp)
          .count();
  if (!std::isfinite(age) || age < 0.0) return gate;
  if (age < kShadowCenterSwitchEarlySeconds) {
    gate.horizontal = kShadowCenterSwitchEarlyHorizontalGateM;
    gate.vertical = kShadowCenterSwitchEarlyVerticalGateM;
  } else if (age < kShadowCenterSwitchMiddleSeconds) {
    gate.horizontal = kShadowCenterSwitchMiddleHorizontalGateM;
    gate.vertical = kShadowCenterSwitchMiddleVerticalGateM;
  } else {
    gate.horizontal = kShadowCenterSwitchLateHorizontalGateM;
    gate.vertical = kShadowCenterSwitchLateVerticalGateM;
  }
  return gate;
}

double medianValue(std::vector<double> values) {
  if (values.empty()) return 0.0;
  const std::size_t middle = values.size() / 2;
  std::nth_element(values.begin(), values.begin() + middle, values.end());
  return values[middle];
}

struct OrbitCenterResidual {
  double horizontal = std::numeric_limits<double>::infinity();
  double vertical = std::numeric_limits<double>::infinity();
};

std::optional<OrbitCenterResidual> orbitCenterResidual(
    const PnpObservation& observation, const TrackingState& state) {
  if ((!state.shadow_center_initialized &&
       !state.shadow_center_ever_initialized) ||
      !observation.normal_imu ||
      !state.shadow_center_imu.allFinite()) {
    return std::nullopt;
  }

  const double normal_sign =
      outwardNormalSign(observation.position_imu, *observation.normal_imu,
                        state.shadow_normal_sign);
  const Eigen::Vector3d center =
      observation.position_imu -
      normal_sign * kShadowArmorCenterRadiusM * *observation.normal_imu;
  const Eigen::Vector3d innovation =
      center - state.shadow_center_imu;
  return OrbitCenterResidual{
      std::hypot(innovation.x(), innovation.y()),
      std::abs(innovation.z())};
}

struct ShadowCenterUpdate {
  bool center_continuous = false;
  bool phase_continuous = false;
  bool board_switched = false;
  std::size_t armor_index = std::numeric_limits<std::size_t>::max();
  double best_phase_error_deg = std::numeric_limits<double>::quiet_NaN();
  double best_horizontal_innovation_m =
      std::numeric_limits<double>::quiet_NaN();
  double best_vertical_innovation_m =
      std::numeric_limits<double>::quiet_NaN();
};

ShadowCenterUpdate updateShadowCenter(
    const std::vector<PnpObservation>& observations,
    TimePoint timestamp, double dt,
    TrackingState& state) {
  ShadowCenterUpdate update;
  state.shadow_last_center_continuous = false;
  state.shadow_last_phase_continuous = false;
  if (state.rotation_stage != RotationStage::kNone) {
    ++state.rotation_center_diagnostics.frames;
  }
  const bool center_was_initialized =
      state.shadow_center_initialized;
  const unsigned previous_board_index = state.shadow_center_board_index;
  if (observations.empty()) {
    if (state.rotation_stage != RotationStage::kNone) {
      ++state.rotation_center_diagnostics.rejected_no_observation;
    }
    state.shadow_phase_reject_frames = 0;
    if (state.shadow_center_initialized &&
        ++state.shadow_center_misses > kShadowCenterMaxMissedFrames) {
      state.shadow_center_initialized = false;
      state.shadow_center_misses = 0;
      state.rotation_center_drift_m =
          std::numeric_limits<double>::infinity();
      state.shadow_pending_board_frames = 0;
      state.shadow_center_recent.clear();
    }
    return update;
  }

  Eigen::Vector3d predicted_center = Eigen::Vector3d::Zero();
  if (state.shadow_center_initialized) {
    predicted_center = state.shadow_center_imu;
  }
  // 角速度只由主跟踪维护；相位按距上次成功更新的完整时间差传播。
  double phase_age = dt;
  if (state.shadow_center_initialized &&
      state.shadow_phase_last_update.time_since_epoch().count() != 0) {
    phase_age =
        std::chrono::duration<double>(
            timestamp - state.shadow_phase_last_update)
            .count();
    if (!std::isfinite(phase_age) || phase_age < 0.0) {
      phase_age = dt;
    }
  }
  const double predicted_phase =
      state.shadow_center_phase + state.target_yaw_rate * phase_age;
  const ShadowCenterGate gate = shadowCenterGate(state, timestamp);

  struct Candidate {
    const PnpObservation* observation = nullptr;
    Eigen::Vector3d center_imu = Eigen::Vector3d::Zero();
    double normal_sign = 1.0;
    double phase = 0.0;
    unsigned board_index = 0;
    double horizontal_innovation = 0.0;
    double vertical_innovation = 0.0;
    double phase_error = 0.0;
    double cost = std::numeric_limits<double>::infinity();
  };

  std::optional<Candidate> best;
  for (const auto& observation : observations) {
    if (!observation.normal_imu) continue;
    const Eigen::Vector3d& normal = *observation.normal_imu;
    const double full_normal_phase =
        std::atan2(normal.y(), normal.x());
    const double normal_sign =
        outwardNormalSign(observation.position_imu, normal,
                          state.shadow_normal_sign);
    const Eigen::Vector3d center_imu =
        observation.position_imu -
        normal_sign * kShadowArmorCenterRadiusM * normal;

    for (unsigned board_index = 0; board_index < 4; ++board_index) {
        const double phase =
            full_normal_phase -
            board_index * 0.5 * kPi;
        const Eigen::Vector3d innovation =
            center_imu - predicted_center;
        const double horizontal_innovation =
            std::hypot(innovation.x(), innovation.y());
        const double vertical_innovation = std::abs(innovation.z());
        const double phase_error =
            state.shadow_center_initialized
                ? std::abs(wrapAngleRad(phase - predicted_phase))
                : 0.0;

        double cost =
            -0.10 * observation.armor.confidence;
        if (state.shadow_center_initialized) {
          cost +=
              std::pow(horizontal_innovation /
                           kShadowCenterHorizontalGateM,
                       2.0) +
              std::pow(vertical_innovation /
                           kShadowCenterVerticalGateM,
                       2.0) +
              std::pow(phase_error / kPhaseContinuityGateRad, 2.0);
          const unsigned index_delta =
              board_index > state.shadow_center_board_index
                  ? board_index - state.shadow_center_board_index
                  : state.shadow_center_board_index - board_index;
          const unsigned circular_delta =
              std::min(index_delta, 4U - index_delta);
          if (circular_delta > 1) cost += 4.0;
        } else {
          // 初始帧选择让中心落在装甲板后方的一侧。
          cost -= center_imu.norm() - observation.position_imu.norm();
        }
        if (!best || cost < best->cost) {
          best = Candidate{&observation,
                           center_imu,
                           normal_sign,
                           phase,
                           board_index,
                           horizontal_innovation,
                           vertical_innovation,
                           phase_error,
                           cost};
        }
    }
  }

  if (!best) {
    if (state.rotation_stage != RotationStage::kNone) {
      ++state.rotation_center_diagnostics.rejected_no_normal;
    }
    return update;
  }
  update.armor_index = best->observation->selection.index;
  update.best_phase_error_deg =
      best->phase_error * 180.0 / kPi;
  update.best_horizontal_innovation_m =
      best->horizontal_innovation;
  update.best_vertical_innovation_m =
      best->vertical_innovation;
  state.rotation_center_diagnostics.normal_dot =
      best->observation->position_imu.x() *
          best->observation->normal_imu->x() +
      best->observation->position_imu.y() *
          best->observation->normal_imu->y();
  state.rotation_center_diagnostics.normal_sign = best->normal_sign;
  Eigen::Vector3d center_measurement = best->center_imu;
  state.rotation_center_jitter_m =
      std::numeric_limits<double>::infinity();
  bool robust_outlier = false;
  if (state.shadow_center_initialized &&
      state.shadow_center_recent.size() >= 3) {
    std::vector<Eigen::Vector3d> samples(
        state.shadow_center_recent.begin(),
        state.shadow_center_recent.end());
    samples.push_back(best->center_imu);
    std::vector<double> xs;
    std::vector<double> ys;
    std::vector<double> zs;
    xs.reserve(samples.size());
    ys.reserve(samples.size());
    zs.reserve(samples.size());
    for (const auto& sample : samples) {
      xs.push_back(sample.x());
      ys.push_back(sample.y());
      zs.push_back(sample.z());
    }
    const Eigen::Vector3d recent_median(
        medianValue(std::move(xs)), medianValue(std::move(ys)),
        medianValue(std::move(zs)));
    const Eigen::Vector3d robust_innovation =
        best->center_imu - recent_median;
    const double robust_horizontal =
        std::hypot(robust_innovation.x(), robust_innovation.y());
    const double robust_vertical = std::abs(robust_innovation.z());
    std::vector<double> horizontal_deviations;
    std::vector<double> vertical_deviations;
    horizontal_deviations.reserve(samples.size());
    vertical_deviations.reserve(samples.size());
    for (const auto& sample : samples) {
      const Eigen::Vector3d deviation = sample - recent_median;
      horizontal_deviations.push_back(
          std::hypot(deviation.x(), deviation.y()));
      vertical_deviations.push_back(std::abs(deviation.z()));
    }
    const double horizontal_mad =
        1.4826 * medianValue(std::move(horizontal_deviations));
    const double vertical_mad =
        1.4826 * medianValue(std::move(vertical_deviations));
    state.rotation_center_mad_m = horizontal_mad;
    state.rotation_center_jitter_m = robust_horizontal;
    const double horizontal_limit =
        std::max(kRotationCenterMADFloorM, 3.0 * horizontal_mad);
    const double vertical_limit =
        std::max(kRotationCenterMADFloorM, 3.0 * vertical_mad);
    robust_outlier =
        robust_horizontal > horizontal_limit ||
        robust_vertical > vertical_limit;
    if (!robust_outlier) {
      center_measurement = recent_median;
    }
  }
  const bool hard_outlier =
      state.shadow_center_initialized &&
      (std::hypot(best->center_imu.x() - predicted_center.x(),
                  best->center_imu.y() - predicted_center.y()) >
           kShadowCenterHardHorizontalGateM ||
       std::abs(best->center_imu.z() - predicted_center.z()) >
           kShadowCenterHardVerticalGateM);
  const bool candidate_anchor_ready =
      state.rotation_stage == RotationStage::kCandidate &&
      state.rotation_candidate_center_anchor_initialized;
  const Eigen::Vector3d& center_reference =
      candidate_anchor_ready
          ? state.rotation_candidate_center_anchor_imu
          : state.shadow_center_imu;
  const Eigen::Vector3d center_drift =
      center_measurement - center_reference;
  state.rotation_center_drift_m =
      state.shadow_center_initialized &&
              (state.rotation_stage != RotationStage::kCandidate ||
               candidate_anchor_ready)
          ? std::hypot(center_drift.x(), center_drift.y())
          : std::numeric_limits<double>::infinity();
  const bool drift_ok =
      state.rotation_stage != RotationStage::kCandidate ||
      !candidate_anchor_ready ||
      state.rotation_center_drift_m <= kRotationCenterFixedDriftM;
  const bool center_measurement_ok =
      !state.shadow_center_initialized ||
      (!hard_outlier && !robust_outlier &&
       best->horizontal_innovation <= gate.horizontal &&
       best->vertical_innovation <= gate.vertical);
  const bool center_model_update_ok =
      center_measurement_ok && drift_ok;
  const bool center_accepted = center_measurement_ok;
  if (state.rotation_stage != RotationStage::kNone) {
    if (center_accepted) {
      ++state.rotation_center_diagnostics.accepted_samples;
    } else if (hard_outlier) {
      ++state.rotation_center_diagnostics.rejected_hard_outlier;
    } else if (robust_outlier) {
      ++state.rotation_center_diagnostics.rejected_robust_outlier;
    } else if (!(best->horizontal_innovation <= gate.horizontal &&
                 best->vertical_innovation <= gate.vertical)) {
      ++state.rotation_center_diagnostics.rejected_innovation;
    }
    if (center_accepted && !drift_ok) {
      ++state.rotation_center_diagnostics.rejected_drift;
    }
  }
  bool phase_accepted = false;
  bool phase_ok = false;
  bool branch_confirmed = false;
  bool phase_reanchored = false;
  bool immediate_board_switch = false;

  if (center_accepted) {
    if (!state.shadow_center_initialized) {
      const bool warm_reinitialized = state.shadow_center_ever_initialized;
      state.shadow_center_initialized = true;
      state.shadow_center_ever_initialized = true;
      state.shadow_center_imu = center_measurement;
      state.shadow_normal_sign = best->normal_sign;
      state.shadow_center_phase =
          warm_reinitialized ? predicted_phase : best->phase;
      if (!warm_reinitialized) {
        state.shadow_center_board_index = best->board_index;
      }
      state.shadow_pending_board_index =
          state.shadow_center_board_index;
      state.shadow_pending_board_frames = 0;
      phase_ok = true;
      branch_confirmed = true;
      phase_accepted = true;
      state.shadow_phase_last_update = timestamp;
      state.shadow_phase_reject_frames = 0;
    } else {
      phase_ok =
          best->phase_error <= kPhaseContinuityGateRad;
      if (state.rotation_stage == RotationStage::kCandidate) {
        state.shadow_center_imu = center_measurement;
      } else if (state.rotation_stage == RotationStage::kMature &&
                 center_model_update_ok) {
        Eigen::Vector3d correction =
            kRotationCenterMatureFilterGain *
            (center_measurement - state.shadow_center_imu);
        const double correction_norm = correction.norm();
        if (correction_norm > kRotationCenterMatureMaxCorrectionM) {
          correction *=
              kRotationCenterMatureMaxCorrectionM / correction_norm;
        }
        state.shadow_center_imu += correction;
      }
      branch_confirmed = phase_ok;
      if (best->board_index != state.shadow_center_board_index) {
        const unsigned index_delta =
            best->board_index > state.shadow_center_board_index
                ? best->board_index - state.shadow_center_board_index
                : state.shadow_center_board_index - best->board_index;
        const unsigned circular_delta =
            std::min(index_delta, 4U - index_delta);
        if (circular_delta > 1) {
          branch_confirmed = false;
          state.shadow_pending_board_index = best->board_index;
          state.shadow_pending_board_frames = 1;
        } else {
          if (phase_ok &&
              best->phase_error <=
                  kShadowImmediateBoardSwitchPhaseRad) {
            immediate_board_switch = true;
            branch_confirmed = true;
          } else if (state.shadow_pending_board_index ==
                     best->board_index) {
            ++state.shadow_pending_board_frames;
          } else if (state.shadow_pending_board_frames > 0) {
            --state.shadow_pending_board_frames;
            if (state.shadow_pending_board_frames == 0) {
              state.shadow_pending_board_index = best->board_index;
              state.shadow_pending_board_frames = 1;
            }
          } else {
            state.shadow_pending_board_index = best->board_index;
            state.shadow_pending_board_frames = 1;
          }
          if (!immediate_board_switch) {
            branch_confirmed =
                phase_ok &&
                state.shadow_pending_board_frames >=
                    kShadowBoardConfirmFrames;
          }
        }
      } else {
        state.shadow_pending_board_index = best->board_index;
        state.shadow_pending_board_frames = 0;
      }
      const unsigned raw_board_delta =
          best->board_index > state.shadow_center_board_index
              ? best->board_index - state.shadow_center_board_index
              : state.shadow_center_board_index - best->board_index;
      const unsigned board_delta =
          std::min(raw_board_delta, 4U - raw_board_delta);
      const bool measured_phase_accepted =
          phase_ok && branch_confirmed;
      if (measured_phase_accepted) {
        state.shadow_phase_reject_frames = 0;
      } else {
        ++state.shadow_phase_reject_frames;
      }
      phase_reanchored =
          !measured_phase_accepted &&
          board_delta <= 1 &&
          state.shadow_phase_reject_frames >=
              kShadowPhaseReanchorFrames;
      phase_accepted = measured_phase_accepted || phase_reanchored;
      if (phase_accepted) {
        const double phase_step =
            wrapAngleRad(best->phase - predicted_phase);
        state.shadow_center_phase = predicted_phase + phase_step;
        state.shadow_center_board_index = best->board_index;
        state.shadow_pending_board_index = best->board_index;
        state.shadow_pending_board_frames = 0;
        state.shadow_phase_last_update = timestamp;
        state.shadow_phase_reject_frames = 0;
        if (phase_reanchored) {
          branch_confirmed = true;
        }
      }
    }
    state.shadow_center_recent.push_back(center_measurement);
    while (state.shadow_center_recent.size() >
           kShadowCenterRecentSamples) {
      state.shadow_center_recent.pop_front();
    }
    if (state.rotation_stage == RotationStage::kCandidate &&
        !state.rotation_candidate_center_anchor_initialized &&
        state.shadow_center_recent.size() >=
            kRotationCandidateCenterInitSamples) {
      state.shadow_center_imu = center_measurement;
      state.rotation_candidate_center_anchor_imu =
          state.shadow_center_imu;
      state.rotation_candidate_center_anchor_initialized = true;
      state.rotation_candidate_center_ratio_frames = 0;
      state.rotation_candidate_center_ratio_valid_frames = 0;
      state.rotation_candidate_center_ratio_started = timestamp;
      state.rotation_center_drift_m = 0.0;
    }
    state.shadow_center_misses = 0;
  } else {
    ++state.shadow_center_misses;
    if (state.shadow_center_misses > kShadowCenterMaxMissedFrames) {
      state.shadow_center_initialized = false;
      state.shadow_center_misses = 0;
      state.rotation_center_drift_m =
          std::numeric_limits<double>::infinity();
      state.shadow_pending_board_frames = 0;
      state.shadow_center_recent.clear();
    }
  }
  state.shadow_last_center_continuous =
      center_was_initialized && center_accepted &&
      (state.rotation_stage != RotationStage::kMature ||
       center_model_update_ok);
  state.shadow_last_phase_continuous =
      state.shadow_last_center_continuous && phase_accepted;
  update.center_continuous = state.shadow_last_center_continuous;
  update.phase_continuous = state.shadow_last_phase_continuous;
  update.board_switched =
      center_was_initialized && phase_accepted &&
      best->board_index != previous_board_index;
  return update;
}

void prioritizeLockedArmor(std::vector<ArmorSelection>& candidates) {
  if (candidates.size() < 2) return;

  std::size_t preferred = 0;
  for (std::size_t i = 1; i < candidates.size(); ++i) {
    if (!candidates[i].near_locked_armor) continue;
    if (!candidates[preferred].near_locked_armor ||
        candidates[i].score > candidates[preferred].score) {
      preferred = i;
    }
  }
  if (preferred != 0 && candidates[preferred].near_locked_armor &&
      candidates[0].score <=
          candidates[preferred].score + kArmorSwitchScoreMargin) {
    std::swap(candidates[0], candidates[preferred]);
  }
}

// armor.confidence 已由第三讲综合灯条和配对质量，本函数只负责目标排序，
// 不再重复计算装甲板几何置信度。
std::vector<ArmorSelection> rankArmors(
    const std::vector<Armor>& armors,
    const CameraCalibration& calibration,
    const TrackingState& state,
    DetectionDiagnostics* diagnostics) {
  if (armors.empty()) return {};

  double largest_area = 0.0;
  for (std::size_t i = 0; i < armors.size(); ++i) {
    const bool normal_observation = validImageObservation(armors[i]);
    const bool provisional_observation =
        !normal_observation &&
        validProvisionalImageObservation(armors[i], state);
    if (!normal_observation && !provisional_observation) {
      if (diagnostics) {
        const bool geometry_ok =
            std::all_of(armors[i].corners.begin(), armors[i].corners.end(),
                        finitePoint) &&
            polygonArea(armors[i].corners) >= 8.0;
        if (geometry_ok) {
          ++diagnostics->rank_confidence_rejected;
        } else {
          ++diagnostics->rank_geometry_rejected;
        }
      }
      continue;
    }
    largest_area = std::max(largest_area, polygonArea(armors[i].corners));
  }
  if (largest_area <= 0.0) return {};

  const double image_width =
      calibration.width > 0 ? static_cast<double>(calibration.width) : 1440.0;
  const double image_height =
      calibration.height > 0 ? static_cast<double>(calibration.height) : 1080.0;
  const double image_diagonal =
      std::max(std::hypot(image_width, image_height), 1.0);
  std::vector<ArmorSelection> candidates;
  candidates.reserve(armors.size());

  if (state.initialized && state.locked_armor_area > 1e-6) {
    const double equivalent_size =
        std::sqrt(state.locked_armor_area);
    const double max_center_jump = std::clamp(
        kLockedCenterScaleFactor * equivalent_size,
        kMinLockedCenterJumpPx, kMaxLockedCenterJumpPx);
    for (std::size_t i = 0; i < armors.size(); ++i) {
      const bool normal_observation = validImageObservation(armors[i]);
      const bool provisional_observation =
          !normal_observation &&
          validProvisionalImageObservation(armors[i], state);
      if (!normal_observation && !provisional_observation) continue;
      const cv::Point2f center = armorCenter(armors[i]);
      const double center_jump = cv::norm(center - state.locked_armor_center);

      const double area = polygonArea(armors[i].corners);
      const double size_consistency =
          std::min(area, state.locked_armor_area) /
          std::max({area, state.locked_armor_area, 1e-6});
      const double position_continuity =
          std::clamp(1.0 - center_jump / max_center_jump, 0.0, 1.0);
      const bool near_locked_armor =
          center_jump <= kArmorSwitchCenterRatio * max_center_jump &&
          size_consistency >= kArmorSwitchMinSizeConsistency;
      const double score =
          kLockedConfidenceWeight * armors[i].confidence +
          kLockedPositionWeight * position_continuity +
          kLockedSizeWeight * size_consistency;
      const double handoff_adjusted_score =
          state.handoff_latch_until.time_since_epoch().count() != 0 &&
                  !near_locked_armor
              ? score - 0.25
              : score;
      candidates.push_back({i, center, area, handoff_adjusted_score,
                            near_locked_armor,
                            provisional_observation});
    }
  } else {
    const cv::Point2f image_center(
        static_cast<float>(image_width * 0.5),
        static_cast<float>(image_height * 0.5));
    for (std::size_t i = 0; i < armors.size(); ++i) {
      if (!validImageObservation(armors[i])) continue;
      const double area = polygonArea(armors[i].corners);
      const cv::Point2f center = armorCenter(armors[i]);
      const double area_score =
          std::clamp(area / std::max(largest_area, 1e-6), 0.0, 1.0);
      const double center_score = std::clamp(
          1.0 - cv::norm(center - image_center) / (0.5 * image_diagonal),
          0.0, 1.0);
      const double score =
          kCaptureConfidenceWeight * armors[i].confidence +
          kCaptureAreaWeight * area_score +
          kCaptureCenterWeight * center_score;
      candidates.push_back({i, center, area, score, false, false});
    }
  }

  std::sort(candidates.begin(), candidates.end(),
            [](const ArmorSelection& a, const ArmorSelection& b) {
              if (a.score != b.score) return a.score > b.score;
              return a.index < b.index;
            });
  prioritizeLockedArmor(candidates);
  if (diagnostics) {
    diagnostics->ranked_candidates = candidates.size();
  }
  return candidates;
}

// 验算位姿
double reprojectionError(const std::vector<cv::Point3f>& object_points,
                         const std::vector<cv::Point2f>& image_points,
                         const cv::Vec3d& rvec, const cv::Vec3d& tvec,
                         const CameraCalibration& calibration) {
  std::vector<cv::Point2f> projected;
  cv::projectPoints(object_points, rvec, tvec, calibration.matrix,
                    calibration.distortion, projected);

  double squared_error = 0.0;
  for (std::size_t i = 0; i < image_points.size(); ++i) {
    const cv::Point2f delta = projected[i] - image_points[i];
    squared_error += delta.dot(delta);
  }
  return std::sqrt(squared_error / image_points.size());
}

// 求解位姿，并判断是否成功求解
bool solveSelectedArmor(const Armor& armor,
                        const CameraCalibration& calibration,
                        cv::Vec3d& rvec, cv::Vec3d& tvec) {  // 引用，直接更改位姿，在主函数定义
  const auto object_points = armorObjectPoints(armor);  // 生成3D模型点
  // 格式转换 cv::solvePnP 要求下格式，armor.corners 为 std::array<cv::Point2f,4>
  const std::vector<cv::Point2f> image_points(armor.corners.begin(),
                                               armor.corners.end());

  std::vector<cv::Vec3d> rvecs;
  std::vector<cv::Vec3d> tvecs;
  if (!cv::solvePnPGeneric(object_points, image_points, calibration.matrix,
                           calibration.distortion, rvecs, tvecs, false,
                           cv::SOLVEPNP_IPPE)) {
    return false;
  }

  const double reprojection_limit = std::clamp(
      kReprojectionDiagonalRatio * armorPixelDiagonal(armor),
      kMinReprojectionErrorPx, kMaxReprojectionErrorPx);
  double best_error = std::numeric_limits<double>::infinity();
  bool found = false;

  for (std::size_t i = 0; i < rvecs.size(); ++i) {
    cv::Vec3d candidate_rvec = rvecs[i];
    cv::Vec3d candidate_tvec = tvecs[i];
    cv::solvePnPRefineLM(object_points, image_points, calibration.matrix,
                         calibration.distortion, candidate_rvec,
                         candidate_tvec);

    bool finite = true;
    for (int axis = 0; axis < 3; ++axis) {
      finite = finite && std::isfinite(candidate_rvec[axis]) &&
               std::isfinite(candidate_tvec[axis]);
    }
    if (!finite ||
        candidate_tvec[2] < kMinTargetDepthM ||
        candidate_tvec[2] > kMaxTargetDepthM) {
      continue;
    }

    const double error =
        reprojectionError(object_points, image_points, candidate_rvec,
                          candidate_tvec, calibration);
    if (!std::isfinite(error) || error > reprojection_limit) continue;
    if (error < best_error) {
      best_error = error;
      rvec = candidate_rvec;
      tvec = candidate_tvec;
      found = true;
    }
  }

  return found;
}

// 坐标系转换
std::optional<Eigen::Vector3d> cameraToImu(
    const Eigen::Vector3d& position_camera,
    const CameraCalibration& calibration,
    const Eigen::Quaterniond& imu_q) {
  if (!calibration.valid() || !imu_q.coeffs().allFinite() ||
      !calibration.camera_to_gimbal.allFinite() ||
      !calibration.camera_to_gimbal_translation.allFinite()) {
    return std::nullopt;
  }
  const Eigen::Matrix3d& rotation = calibration.camera_to_gimbal;
  if (std::abs(rotation.determinant()) < 1e-6) return std::nullopt;

  const Eigen::Vector3d position_gimbal =
      rotation * position_camera + calibration.camera_to_gimbal_translation;
  const Eigen::Vector3d position_imu = imu_q.normalized() * position_gimbal;
  if (!position_imu.allFinite()) return std::nullopt;
  return position_imu;
}

std::optional<Eigen::Vector3d> imuToCamera(
    const Eigen::Vector3d& position_imu,
    const CameraCalibration& calibration,
    const Eigen::Quaterniond& imu_q) {
  if (!calibration.valid() || !imu_q.coeffs().allFinite() ||
      !position_imu.allFinite() ||
      !calibration.camera_to_gimbal.allFinite()) {
    return std::nullopt;
  }
  const Eigen::Matrix3d& rotation = calibration.camera_to_gimbal;
  if (std::abs(rotation.determinant()) < 1e-6) return std::nullopt;

  const Eigen::Vector3d position_gimbal =
      imu_q.normalized().conjugate() * position_imu;
  const Eigen::Vector3d position_camera =
      rotation.transpose() *
      (position_gimbal - calibration.camera_to_gimbal_translation);
  if (!position_camera.allFinite()) return std::nullopt;
  return position_camera;
}

void resetTracking(TrackingState& state) {
  if (state.rotation_stage != RotationStage::kNone) {
    recordRotationStageEvent(
        state, RotationStage::kNone,
        RotationStageChangeReason::kTrackingReset, state.last_timestamp,
        false);
  }
  resetTargetStateForUnknown(
      state, PhaseWindowResetReason::kTrackingReset);
}

void registerMissedFrame(TrackingState& state, TimePoint timestamp) {
  ++state.missed_frames;
  state.consecutive_speed_anomalies = 0;
  if (state.rotation_stage != RotationStage::kMature) {
    return;
  }
  const double coast_age =
      state.initialized
          ? std::chrono::duration<double>(timestamp - state.last_timestamp)
                .count()
          : std::numeric_limits<double>::infinity();
  if (state.missed_frames >= 1000U ||
      !std::isfinite(coast_age) ||
      coast_age > kRotatingMatureMaxCoastSeconds) {
    abortMatureRotation(
        state, timestamp,
        RotationStageChangeReason::kTrackingLost, false);
  }
}

bool hasMatureRotationCenter(const TrackingState& state) {
  return state.rotation_stage == RotationStage::kMature &&
         state.shadow_center_initialized &&
         state.shadow_center_misses <= 5 &&
         state.shadow_center_imu.allFinite();
}

void updateMatureDetectionRoi(
    TrackingState& state, const CameraCalibration& calibration,
    const Eigen::Quaterniond& imu_q) {
  state.local_detection_roi = {};
  if (!state.shadow_center_initialized ||
      calibration.matrix.rows < 2 || calibration.matrix.cols < 3) {
    return;
  }
  const auto center_camera = imuToCamera(
      state.shadow_center_imu, calibration, imu_q);
  if (!center_camera || center_camera->z() <= 0.1) return;
  const double fx = calibration.matrix.at<double>(0, 0);
  const double fy = calibration.matrix.at<double>(1, 1);
  const double cx = calibration.matrix.at<double>(0, 2);
  const double cy = calibration.matrix.at<double>(1, 2);
  const int half_width = cvRound(std::clamp(
      fx * 0.62 / center_camera->z(), 140.0, 420.0));
  const int half_height = cvRound(std::clamp(
      fy * 0.32 / center_camera->z(), 80.0, 260.0));
  const cv::Point2f center(
      static_cast<float>(
          cx + fx * center_camera->x() / center_camera->z()),
      static_cast<float>(
          cy + fy * center_camera->y() / center_camera->z()));
  state.local_detection_roi = cv::Rect(
      cvRound(center.x) - half_width,
      cvRound(center.y) - half_height,
      2 * half_width, 2 * half_height);
}

std::optional<Eigen::Vector3d> matureCrossArmorPosition(
    const TrackingState& state, TimePoint timestamp) {
  if (!hasMatureRotationCenter(state) ||
      state.shadow_phase_last_update.time_since_epoch().count() == 0) {
    return std::nullopt;
  }
  const double phase_age =
      std::chrono::duration<double>(
          timestamp - state.shadow_phase_last_update)
          .count();
  const double phase = state.shadow_center_phase +
                       state.target_yaw_rate * phase_age;
  const Eigen::Vector3d to_shooter =
      -state.shadow_center_imu;
  if (std::hypot(to_shooter.x(), to_shooter.y()) < 1e-6) {
    return std::nullopt;
  }
  const double shooter_angle = std::atan2(to_shooter.y(), to_shooter.x());
  double best_error = std::numeric_limits<double>::infinity();
  Eigen::Vector3d best_position = state.position_imu;
  for (unsigned board = 0; board < 4; ++board) {
    const double normal_angle = phase + board * 0.5 * kPi;
    const double error =
        std::abs(wrapAngleRad(normal_angle - shooter_angle));
    if (error < best_error) {
      best_error = error;
      best_position =
          state.shadow_center_imu +
          Eigen::Vector3d(kArmorOrbitRadiusM * std::cos(normal_angle),
                          kArmorOrbitRadiusM * std::sin(normal_angle),
                          0.0);
    }
  }
  return best_position;
}

double matureModelAgeMs(const TrackingState& state, TimePoint timestamp) {
  if (state.last_rotation_anchor.time_since_epoch().count() == 0) {
    return std::numeric_limits<double>::infinity();
  }
  return std::chrono::duration<double, std::milli>(
             timestamp - state.last_rotation_anchor)
      .count();
}

std::optional<Target> makeMatureRotationTarget(
    TimePoint timestamp, const Eigen::Vector3d& self_velocity,
    const TrackingState& state, bool pose_fresh) {
  const auto position = matureCrossArmorPosition(state, timestamp);
  if (!position) return std::nullopt;
  Target target;
  target.position = *position;
  target.velocity = state.target_velocity_world - self_velocity;
  target.rotation_center = state.shadow_center_imu;
  target.has_rotation_center = true;
  target.yaw_rate = state.target_yaw_rate;
  target.yaw_rate_confidence = state.yaw_rate_confidence;
  target.uniform_rotation = state.uniform_rotation_ready;
  target.motion_mode = TargetMotionMode::kRotating;
  target.armor_half_width =
      (state.locked_large_armor ? kLargeArmorWidthM : kSmallArmorWidthM) *
      0.5;
  target.armor_half_height = kArmorHeightM * 0.5;
  target.model_age_ms = matureModelAgeMs(state, timestamp);
  target.pose_age_ms = target.model_age_ms;
  target.pose_fresh = pose_fresh;
  target.predicted_fire_valid =
      target.model_age_ms <= kMaxPredictedFireAgeSeconds * 1000.0 &&
      (state.rotation_health == RotationHealth::kStable ||
       (pose_fresh &&
        state.rotation_health != RotationHealth::kCritical));
  return target;
}

Eigen::Vector3d predictTrackedRelativePosition(
    const TrackingState& state,
    const Eigen::Vector3d& self_velocity_world, double dt) {
  if (hasMatureRotationCenter(state)) {
    const auto orbiting_position = predictOrbitingArmorPosition(
        state.position_imu, state.shadow_center_imu,
        state.target_yaw_rate, dt);
    if (orbiting_position) return *orbiting_position;
    return state.position_imu;
  }
  if (state.motion_mode == TargetMotionMode::kStatic) {
    return predictRelativeStaticPosition(
        state.position_imu, self_velocity_world, dt);
  }
  if (state.motion_mode == TargetMotionMode::kTranslating) {
    return predictRelativeLinearPosition(
        state.position_imu,
        state.target_velocity_world - self_velocity_world, dt);
  }
  return state.position_imu;
}

std::optional<Target> makeCoastedTarget(TimePoint timestamp,
                                        const Eigen::Vector3d& self_velocity,
                                        const TrackingState& state) {
  if (!state.initialized || !state.target_velocity_world.allFinite() ||
      !self_velocity.allFinite()) {
    return std::nullopt;
  }
  const double dt =
      std::chrono::duration<double>(timestamp - state.last_timestamp).count();
  if (!std::isfinite(dt) || dt < 0.0) return std::nullopt;

  const Eigen::Vector3d average_self_velocity =
      0.5 * (state.last_self_velocity + self_velocity);
  if (state.rotation_stage == RotationStage::kMature) {
    return makeMatureRotationTarget(
        timestamp, self_velocity, state, false);
  }
  Target target;
  target.velocity = state.target_velocity_world - self_velocity;
  target.position =
      predictTrackedRelativePosition(state, average_self_velocity, dt);
  if (hasMatureRotationCenter(state)) {
    target.rotation_center = state.shadow_center_imu;
    target.has_rotation_center = true;
  }
  target.yaw_rate = state.target_yaw_rate;
  target.yaw_rate_confidence = state.yaw_rate_confidence;
  target.uniform_rotation = state.uniform_rotation_ready;
  target.motion_mode = state.motion_mode;
  target.armor_half_width =
      (state.locked_large_armor ? kLargeArmorWidthM : kSmallArmorWidthM) *
      0.5;
  target.armor_half_height = kArmorHeightM * 0.5;
  target.pose_age_ms = dt * 1000.0;
  target.pose_fresh = false;
  const bool rotation_prediction_valid =
      target.motion_mode != TargetMotionMode::kRotating ||
      (target.uniform_rotation &&
       target.yaw_rate_confidence >= kMinRotationConfidence);
  const double current_pair_age =
      state.current_pair_last_observed.time_since_epoch().count() != 0
          ? std::chrono::duration<double>(
                timestamp - state.current_pair_last_observed)
                .count()
          : std::numeric_limits<double>::infinity();
  target.predicted_fire_valid =
      dt <= kMaxPredictedFireAgeSeconds &&
      current_pair_age <= kMaxPredictedFireAgeSeconds &&
      state.missed_frames < 8 &&
      rotation_prediction_valid;
  if (!target.position.allFinite()) return std::nullopt;
  return target;
}

void startSwitchHypothesis(const PnpObservation& observation,
                           TimePoint timestamp, TrackingState& state) {
  state.pending_switch_frames = 1;
  state.switch_window_frames = 1;
  state.pending_switch_timestamp = timestamp;
  state.pending_switch_position = observation.position_imu;
  state.pending_switch_large_armor =
      observation.armor.large_armor;
}

bool sameSwitchHypothesis(const PnpObservation& observation,
                          TimePoint timestamp,
                          const TrackingState& state) {
  if (state.pending_switch_frames == 0 ||
      state.pending_switch_timestamp.time_since_epoch().count() == 0) {
    return false;
  }
  const double age =
      std::chrono::duration<double>(
          timestamp - state.pending_switch_timestamp)
          .count();
  if (!std::isfinite(age) || age < 0.0 ||
      age > kSwitchWindowSeconds) {
    return false;
  }
  constexpr double kEvidencePositionToleranceM = 0.20;
  return state.pending_switch_large_armor ==
             observation.armor.large_armor &&
         (observation.position_imu -
          state.pending_switch_position)
                 .norm() <=
             kEvidencePositionToleranceM;
}

bool advanceSwitchHypothesis(bool evidence,
                             const PnpObservation* observation,
                             TimePoint timestamp,
                             TrackingState& state) {
  if (state.pending_switch_frames == 0) return true;
  ++state.switch_window_frames;
  if (evidence && observation) {
    ++state.pending_switch_frames;
    state.pending_switch_position = observation->position_imu;
  }

  if (state.pending_switch_frames >= kSwitchEvidenceFrames) {
    state.pending_switch_frames = 0;
    state.switch_window_frames = 0;
    state.pending_switch_timestamp = {};
    return true;
  }

  const double age =
      std::chrono::duration<double>(
          timestamp - state.pending_switch_timestamp)
          .count();
  if (state.switch_window_frames >= kSwitchWindowFrames ||
      !std::isfinite(age) || age > kSwitchWindowSeconds) {
    // 普通漏检和换板假设超时不应清空整个目标跟踪状态。
    // 旋转阶段只取消当前换板假设；基础目标状态由输入/时间异常处理。
    state.pending_switch_frames = 0;
    state.switch_window_frames = 0;
    state.pending_switch_timestamp = {};
    return true;
  }
  return true;
}

void beginNextArmorHandoff(const PnpObservation& observation,
                           TimePoint timestamp, TrackingState& state) {
  if (observation.armor.role != ArmorDetectionRole::kNextArmor) return;
  state.handoff_latch_until =
      timestamp + std::chrono::milliseconds(150);
  state.next_anchor = {};
  state.next_anchor_last_seen = {};
}

void drawPolygon(cv::Mat& image, const std::vector<cv::Point2f>& points,
                 const cv::Scalar& color, int thickness) {
  if (points.size() != 4) return;
  std::vector<cv::Point> integer_points;
  integer_points.reserve(points.size());
  for (const auto& point : points) {
    integer_points.emplace_back(cvRound(point.x), cvRound(point.y));
  }
  cv::polylines(image, integer_points, true, color, thickness, cv::LINE_AA);
}
}  // namespace

// 第四讲：位姿、坐标与基础跟踪
//
// 输入格式：
//   armors     : const std::vector<Armor>&，第三讲输出的本帧装甲板观测。
//   timestamp  : TimePoint，本帧图像时刻；只能与其他 TimePoint 求时间差。
//   imu_q      : const Eigen::Quaterniond&，图像时刻的归一化姿态四元数。
//   self_velocity: 己方底盘在IMU/世界系中的线速度，用于分离自车运动。
//   calibration: const CameraCalibration&：
//                matrix=3x3 CV_64F 相机内参；distortion=1x5 CV_64F 畸变；
//                camera_to_gimbal=相机到云台的 3x3 旋转矩阵；
//                camera_to_gimbal_translation=相机到云台平移，单位 m。
//   state      : TrackingState&，仅本讲使用的跨帧状态；函数需要原地更新。
// 输出格式：
//   std::optional<Target>。有目标时：
//   - position : IMU 稳定参考系中、相对云台原点的目标向量，单位 m；
//   - velocity : 同一参考坐标系中的目标速度，单位 m/s。
//   本课程统一使用 x 向前、y 向左、z 向上的右手坐标系。
//   已有轨迹但短时没有有效 PnP 时，返回 pose_fresh=false 的预测目标；
//   轨迹失效或尚未建立时返回 std::nullopt。
std::optional<Target> lesson04_tracking(const std::vector<Armor>& armors,
    TimePoint timestamp, const Eigen::Quaterniond& imu_q,
    const Eigen::Vector3d& self_velocity,
    const CameraCalibration& calibration, TrackingState& state,
    DetectionDiagnostics* detection_diagnostics) {
  state.motion_diagnostics = MotionDecisionDiagnostics{};
  state.phase_estimate.fit_valid = false;
  // 输入合法性检查
  if (!calibration.valid() || !imu_q.coeffs().allFinite() ||
      !self_velocity.allFinite()) {
    if (state.rotation_stage == RotationStage::kMature) {
      ++state.rotation_model_fault_frames;
      state.rotation_health = RotationHealth::kDegraded;
      updateMatureFaultTimer(state, timestamp);
      return std::nullopt;
    }
    resetTracking(state);
    return std::nullopt;
  }
  const Eigen::Quaterniond normalized_imu_q = imu_q.normalized();
  const double self_speed =
      std::hypot(self_velocity.x(), self_velocity.y());
  double dt = 0.0;
  if (state.initialized) {
    dt =
        std::chrono::duration<double>(timestamp - state.last_timestamp).count();
    if (!std::isfinite(dt) || dt <= 0.0 || dt > kMaxFrameGapSeconds) {
      if (state.rotation_stage == RotationStage::kMature) {
        ++state.rotation_model_fault_frames;
        state.rotation_health = RotationHealth::kDegraded;
        updateMatureFaultTimer(state, timestamp);
        return std::nullopt;
      }
      resetTracking(state);
    }
  }
  holdUniformRotationState(timestamp, state);
  const bool next_pair_from_history =
      detection_diagnostics &&
      detection_diagnostics->local_next_pair_from_history;
  if (state.handoff_latch_until.time_since_epoch().count() != 0 &&
      timestamp >= state.handoff_latch_until) {
    state.handoff_latch_until = {};
  }
  if (detection_diagnostics) {
    if (detection_diagnostics->local_current_pair_accepted > 0) {
      state.current_pair_last_observed = timestamp;
    }
    if (detection_diagnostics->next_anchor_observed) {
      const bool same_anchor =
          state.next_anchor.valid &&
          state.next_anchor.side ==
              detection_diagnostics->next_anchor_side;
      state.next_anchor.center =
          detection_diagnostics->next_anchor_center;
      state.next_anchor.length =
          detection_diagnostics->next_anchor_length;
      state.next_anchor.side =
          detection_diagnostics->next_anchor_side;
      state.next_anchor.evidence_frames =
          same_anchor
              ? std::min(state.next_anchor.evidence_frames + 1, 10U)
              : 1U;
      state.next_anchor.valid = true;
      state.next_anchor_last_seen = timestamp;
    } else if (state.next_anchor.valid &&
               std::chrono::duration<double>(
                   timestamp - state.next_anchor_last_seen)
                       .count() > 0.120) {
      state.next_anchor = {};
      state.next_anchor_last_seen = {};
    }
  }

  // 按优先级排序候选，并逐个执行 PnP、相位与三维连续性检查。
  const auto candidates =
      rankArmors(armors, calibration, state, detection_diagnostics);
  if (candidates.empty()) {
    if (state.rotation_stage == RotationStage::kMature) {
      updatePositionStopEvidence(state, timestamp, self_velocity,
                                 std::nullopt);
      if (state.position_stop.static_evidence_ready) {
        exitRotationMode(
            state, timestamp,
            RotationStageChangeReason::kPositionStopped, false);
        return std::nullopt;
      }
      updateShadowCenter({}, timestamp, dt, state);
      updateMatureDetectionRoi(
          state, calibration, normalized_imu_q);
      ++state.rotation_model_fault_frames;
      if (matureModelAgeMs(state, timestamp) > 300.0) {
        state.rotation_health = RotationHealth::kDegraded;
      }
      if (updateMatureFaultTimer(state, timestamp)) {
        return std::nullopt;
      }
      registerMissedFrame(state, timestamp);
      return makeCoastedTarget(timestamp, self_velocity, state);
    }
    if (!advanceSwitchHypothesis(false, nullptr, timestamp, state)) {
      return std::nullopt;
    }
    registerMissedFrame(state, timestamp);
    return makeCoastedTarget(timestamp, self_velocity, state);
  }

  std::optional<PnpObservation> selected;
  std::optional<PnpObservation> continuous_candidate;
  std::optional<PnpObservation> provisional_switch_candidate;
  std::optional<PnpObservation> coasting_phase_candidate;
  std::vector<PnpObservation> pnp_observations;
  std::vector<PnpObservation> shadow_observations;
  bool armor_switched = false;
  bool start_rate_inheritance = false;
  bool allow_velocity_update = true;
  Eigen::Vector3d predicted_position = Eigen::Vector3d::Zero();
  double horizontal_innovation_gate = 0.0;
  double vertical_innovation_gate = 0.0;
  std::optional<double> predicted_phase;
  if (state.initialized) {
    const Eigen::Vector3d average_self_velocity =
        0.5 * (state.last_self_velocity + self_velocity);
    predicted_position =
        predictTrackedRelativePosition(state, average_self_velocity, dt);
    horizontal_innovation_gate = std::clamp(
        kHorizontalInnovationBaseM +
            kHorizontalInnovationAcceleration * dt * dt,
        kHorizontalInnovationBaseM, kMaxHorizontalInnovationM);
    const double previous_self_speed =
        std::hypot(state.last_self_velocity.x(),
                   state.last_self_velocity.y());
    const double self_speed_for_gate =
        std::max(self_speed, previous_self_speed);
    const double self_motion_extra =
        std::min(kMaxSelfMotionInnovationM,
                 kSelfMotionInnovationPerMps *
                     std::max(0.0, self_speed_for_gate -
                                      kSelfMotionInnovationStartMps));
    horizontal_innovation_gate =
        std::min(kMaxHorizontalInnovationM + kMaxSelfMotionInnovationM,
                 horizontal_innovation_gate + self_motion_extra);
    vertical_innovation_gate = std::clamp(
        kVerticalInnovationBaseM +
            kVerticalInnovationAcceleration * dt * dt,
        kVerticalInnovationBaseM, kMaxVerticalInnovationM);
    if (state.last_armor_phase) {
      predicted_phase =
          *state.last_armor_phase + state.target_yaw_rate * dt;
    }
  }

  const std::size_t attempt_count =
      std::min(candidates.size(), kMaxPnpCandidates);
  for (std::size_t i = 0; i < attempt_count; ++i) {
    Armor candidate_armor = armors[candidates[i].index];
    applyArmorSizeHysteresis(candidate_armor, state);
    cv::Vec3d candidate_rvec;
    cv::Vec3d candidate_tvec;
    if (detection_diagnostics) ++detection_diagnostics->pnp_attempts;
    if (!solveSelectedArmor(candidate_armor, calibration, candidate_rvec,
                            candidate_tvec)) {
      continue;
    }
    if (detection_diagnostics) ++detection_diagnostics->pnp_successes;

    const Eigen::Vector3d position_camera(candidate_tvec[0],
                                          candidate_tvec[1],
                                          candidate_tvec[2]);
    const auto position_imu =
        cameraToImu(position_camera, calibration, normalized_imu_q);
    if (!position_imu || !position_imu->allFinite()) {
      continue;
    }

    PnpObservation observation;
    observation.selection = candidates[i];
    observation.armor = candidate_armor;
    observation.rvec = candidate_rvec;
    observation.tvec = candidate_tvec;
    observation.position_imu = *position_imu;
    observation.normal_imu = armorNormalFromPnp(
        candidate_rvec, calibration, normalized_imu_q);
    if (observation.normal_imu) {
      observation.phase =
          armorPhaseFromNormal(*observation.normal_imu);
    }
    pnp_observations.push_back(observation);

    if (state.rotation_stage == RotationStage::kMature) {
      if (observation.normal_imu) {
        shadow_observations.push_back(observation);
      }
      continue;
    }

    if (!state.initialized) {
      if (observation.normal_imu) {
        shadow_observations.push_back(observation);
      }
      selected = std::move(observation);
      break;
    }

    const Eigen::Vector3d innovation =
        *position_imu - predicted_position;
    observation.horizontal_innovation =
        std::hypot(innovation.x(), innovation.y());
    observation.vertical_innovation = std::abs(innovation.z());
    observation.normalized_position_score =
        std::pow(observation.horizontal_innovation /
                     horizontal_innovation_gate,
                 2.0) +
        std::pow(observation.vertical_innovation /
                     vertical_innovation_gate,
                 2.0);
    observation.size_consistency =
        std::min(candidates[i].area, state.locked_armor_area) /
        std::max({candidates[i].area, state.locked_armor_area, 1e-6});
    if (state.pnp_tvec.z() > 1e-6) {
      observation.depth_change_ratio =
          std::abs(candidate_tvec[2] - state.pnp_tvec.z()) /
          state.pnp_tvec.z();
    }
    if (observation.normal_imu) {
      shadow_observations.push_back(observation);
    }

    // 相位观测与位置关联解耦：候选的相位可以作为旋转模型的合法观测，
    // 但只有其三维位置通过关联后才允许更新位置、速度和开火。
    const bool valid_coasting_phase =
        observation.phase.has_value() &&
        observation.size_consistency >=
            kArmorSwitchMinSizeConsistency &&
        observation.vertical_innovation <=
            1.5 * vertical_innovation_gate &&
        observation.horizontal_innovation <=
            kMaxArmorSwitchInnovationM &&
        observation.depth_change_ratio <=
            kMaxArmorSwitchDepthRatio;
    if (valid_coasting_phase &&
        (!coasting_phase_candidate ||
         (candidates[i].near_locked_armor &&
          !coasting_phase_candidate->selection.near_locked_armor))) {
      coasting_phase_candidate = observation;
    }

    const bool phase_gate_active =
        (state.uniform_rotation_ready ||
         state.angular_rate_inheritance_active) &&
        predicted_phase.has_value();
    const bool phase_available = observation.phase.has_value();
    if (phase_gate_active && phase_available) {
      observation.phase_error =
          std::abs(wrapQuarterTurnPhase(*observation.phase -
                                        *predicted_phase));
    }
    const bool phase_ok =
        !phase_gate_active ||
        (phase_available &&
         observation.phase_error <= kPhaseContinuityGateRad);
    const auto orbit_residual =
        orbitCenterResidual(observation, state);
    const ShadowCenterGate switch_center_gate =
        shadowCenterGate(state, timestamp);
    const bool orbit_ok =
        orbit_residual.has_value() &&
        orbit_residual->horizontal <= switch_center_gate.horizontal &&
        orbit_residual->vertical <=
            kProvisionalSwitchMaxVerticalInnovationM;
    const bool provisional_quality_ok =
        !candidates[i].provisional_only || orbit_ok;
    const bool position_ok =
        innovation.allFinite() &&
        observation.normalized_position_score <= 1.0 &&
        (!candidates[i].provisional_only ||
         candidates[i].near_locked_armor) &&
        provisional_quality_ok;
    observation.strict_position_association = position_ok && phase_ok;
    const bool relaxed_position_ok =
        phase_gate_active && phase_ok && candidates[i].near_locked_armor &&
        provisional_quality_ok &&
        observation.size_consistency >=
            kArmorSwitchMinSizeConsistency &&
        observation.horizontal_innovation <=
            kRelaxedPositionGateScale * horizontal_innovation_gate &&
        observation.vertical_innovation <=
            1.5 * vertical_innovation_gate;
    if (detection_diagnostics) {
      detection_diagnostics->position_rejected +=
          !position_ok && phase_ok ? 1U : 0U;
      detection_diagnostics->phase_rejected +=
          position_ok && !phase_ok ? 1U : 0U;
      detection_diagnostics->phase_missing +=
          phase_gate_active && !phase_available ? 1U : 0U;
    }
    if (position_ok && phase_ok) {
      if (!continuous_candidate) {
        continuous_candidate = observation;
      }
      continue;
    }
    if (relaxed_position_ok) {
      if (!continuous_candidate) {
        continuous_candidate = observation;
        allow_velocity_update = false;
      }
      continue;
    }
    const bool switch_velocity_reacquire_ok =
        state.velocity_reacquire_pending && phase_gate_active && phase_ok &&
        phase_available &&
        observation.size_consistency >=
            kArmorSwitchMinSizeConsistency &&
        observation.horizontal_innovation <=
            kMaxArmorSwitchInnovationM &&
        observation.vertical_innovation <=
            1.5 * vertical_innovation_gate &&
        observation.depth_change_ratio <=
            kMaxArmorSwitchDepthRatio;
    if (switch_velocity_reacquire_ok) {
      if (!continuous_candidate) {
        continuous_candidate = observation;
      }
      continue;
    }

    const bool provisional_switch =
        phase_gate_active && phase_ok && phase_available &&
        !candidates[i].near_locked_armor &&
        observation.horizontal_innovation >=
            std::max(kProvisionalSwitchMinInnovationM,
                     3.0 * horizontal_innovation_gate) &&
        observation.horizontal_innovation <=
            kProvisionalSwitchMaxInnovationM &&
        observation.vertical_innovation <=
            kProvisionalSwitchMaxVerticalInnovationM &&
        observation.size_consistency >=
            kProvisionalSwitchMinSizeConsistency &&
        observation.depth_change_ratio <=
            kProvisionalSwitchMaxDepthRatio &&
        orbit_ok;
    if (provisional_switch) {
      const double candidate_cost =
          observation.horizontal_innovation /
              kProvisionalSwitchMaxInnovationM +
          observation.phase_error / kPhaseContinuityGateRad +
          observation.depth_change_ratio;
      if (!provisional_switch_candidate ||
          candidate_cost <
              provisional_switch_candidate->horizontal_innovation /
                      kProvisionalSwitchMaxInnovationM +
                  provisional_switch_candidate->phase_error /
                      kPhaseContinuityGateRad +
                  provisional_switch_candidate->depth_change_ratio) {
        provisional_switch_candidate = observation;
      }
    }
  }

  const ShadowCenterUpdate shadow_update =
      updateShadowCenter(shadow_observations, timestamp, dt, state);
  if (state.rotation_stage == RotationStage::kMature) {
    const PnpObservation* position_evidence = nullptr;
    PositionStopDiagnostics& position_stop = state.position_stop;
    if (!position_stop.armor_locked) {
      const std::size_t preferred_index =
          shadow_update.armor_index != std::numeric_limits<std::size_t>::max()
              ? shadow_update.armor_index
              : state.selected_armor_index;
      for (const auto& observation : pnp_observations) {
        if (observation.selection.index == preferred_index) {
          position_evidence = &observation;
          position_stop.armor_locked = true;
          position_stop.locked_armor_index = preferred_index;
          break;
        }
      }
    } else {
      for (const auto& observation : pnp_observations) {
        if (observation.selection.index ==
            position_stop.locked_armor_index) {
          position_evidence = &observation;
          break;
        }
      }
    }
    updatePositionStopEvidence(
        state, timestamp, self_velocity,
        position_evidence
            ? std::optional<Eigen::Vector3d>(
                  position_evidence->position_imu)
            : std::nullopt);
    if (state.position_stop.static_evidence_ready) {
      exitRotationMode(
          state, timestamp,
          RotationStageChangeReason::kPositionStopped,
          position_evidence != nullptr);
      return std::nullopt;
    }
  }
  const double shadow_center_residual_m =
      std::isfinite(shadow_update.best_horizontal_innovation_m) &&
              std::isfinite(shadow_update.best_vertical_innovation_m)
          ? std::hypot(shadow_update.best_horizontal_innovation_m,
                       shadow_update.best_vertical_innovation_m)
          : std::numeric_limits<double>::infinity();
  const double shadow_phase_residual_deg =
      shadow_update.best_phase_error_deg;
  const bool shadow_metrics_valid =
      std::isfinite(shadow_center_residual_m) &&
      std::isfinite(shadow_phase_residual_deg);
  if (shadow_metrics_valid) {
    state.rotation_center_residual_m = shadow_center_residual_m;
    state.rotation_phase_residual_deg = shadow_phase_residual_deg;
  }
  const bool shadow_center_ready =
      shadow_metrics_valid && shadow_update.center_continuous &&
      shadow_update.phase_continuous &&
      shadow_center_residual_m <= kRotationCenterStableResidualM &&
      shadow_phase_residual_deg <= kRotationPhaseStableResidualDeg &&
      state.rotation_center_drift_m <= kRotationCenterFixedDriftM;

  if (state.rotation_stage == RotationStage::kMature) {
    if (shadow_metrics_valid) {
      updateMatureModelHealth(state, state.rotation_center_drift_m,
                              shadow_phase_residual_deg);
    }
    if (updateMatureFaultTimer(state, timestamp)) {
      return std::nullopt;
    }
    const PnpObservation* anchor = nullptr;
    if (shadow_update.center_continuous && shadow_update.phase_continuous) {
      for (const auto& observation : shadow_observations) {
        if (observation.selection.index == shadow_update.armor_index &&
            observation.phase.has_value()) {
          anchor = &observation;
          break;
        }
      }
    }

    if (anchor) {
      state.motion_diagnostics.mature_anchor_observed = true;
      const Eigen::Vector3d average_self_velocity =
          0.5 * (state.last_self_velocity + self_velocity);
      if (state.initialized && dt > 0.0) {
        const Eigen::Vector3d measured_relative_velocity =
            (anchor->position_imu - state.position_imu) / dt;
        const Eigen::Vector3d measured_world_velocity =
            measured_relative_velocity + average_self_velocity;
        if (measured_world_velocity.allFinite() &&
            measured_world_velocity.norm() <= kMaxPlausibleTargetSpeed) {
          state.target_velocity_world = measured_world_velocity;
        }
      }
      updateUniformRotationEstimate(state, timestamp, *anchor->phase);
      if (updateMotionMode(
              state,
              std::hypot(state.target_velocity_world.x(),
                         state.target_velocity_world.y()),
              shadow_center_ready, timestamp)) {
        return std::nullopt;
      }
      state.position_imu = anchor->position_imu;
      state.last_self_velocity = self_velocity;
      state.last_timestamp = timestamp;
      state.last_rotation_anchor = timestamp;
      state.initialized = true;
      state.missed_frames = 0;
      state.continuous_valid_frames = kStableFramesBeforeOutput;
      state.selected_armor_index = anchor->selection.index;
      state.locked_armor_center = anchor->selection.center;
      state.locked_armor_area = anchor->selection.area;
      state.locked_large_armor = anchor->armor.large_armor;
      state.pnp_rvec = Eigen::Vector3d(
          anchor->rvec[0], anchor->rvec[1], anchor->rvec[2]);
      state.pnp_tvec = Eigen::Vector3d(
          anchor->tvec[0], anchor->tvec[1], anchor->tvec[2]);
    } else {
      if (state.rotation_health == RotationHealth::kStable) {
        ++state.rotation_model_fault_frames;
      }
      const double model_age_ms =
          matureModelAgeMs(state, timestamp);
      if (!shadow_metrics_valid && model_age_ms > 300.0 &&
          state.rotation_health == RotationHealth::kStable) {
        state.rotation_health = RotationHealth::kDegraded;
      }
      updateMatureFaultTimer(state, timestamp);
      registerMissedFrame(state, timestamp);
    }
    if (state.rotation_stage != RotationStage::kMature) {
      return std::nullopt;
    }
    updateMatureDetectionRoi(state, calibration, normalized_imu_q);
    return makeMatureRotationTarget(
        timestamp, self_velocity, state, anchor != nullptr);
  }
  if (detection_diagnostics) {
    detection_diagnostics->continuous_candidate =
        continuous_candidate.has_value();
    detection_diagnostics->provisional_candidate =
        provisional_switch_candidate.has_value();
  }

  const bool phase_gate_active =
      (state.uniform_rotation_ready ||
       state.angular_rate_inheritance_active) &&
      predicted_phase.has_value();
  if (continuous_candidate) {
    selected = continuous_candidate;
  } else if (provisional_switch_candidate) {
    selected = provisional_switch_candidate;
  }

  if (selected && provisional_switch_candidate &&
      selected->selection.index ==
          provisional_switch_candidate->selection.index) {
    const auto orbit_residual =
        orbitCenterResidual(*selected, state);
    const bool shadow_supported_handoff =
        shadow_update.board_switched &&
        shadow_update.phase_continuous &&
        shadow_update.armor_index == selected->selection.index &&
        selected->armor.role == ArmorDetectionRole::kNextArmor &&
        selected->phase.has_value() &&
        selected->phase_error <= kPhaseContinuityGateRad &&
        selected->horizontal_innovation <=
            kMaxArmorSwitchInnovationM &&
        selected->vertical_innovation <=
            kProvisionalSwitchMaxVerticalInnovationM &&
        selected->size_consistency >=
            kProvisionalSwitchMinSizeConsistency &&
        selected->depth_change_ratio <=
            kMaxArmorSwitchDepthRatio &&
        orbit_residual.has_value() &&
        orbit_residual->horizontal <=
            kShadowCenterSwitchEarlyHorizontalGateM &&
        orbit_residual->vertical <=
            kShadowCenterSwitchEarlyVerticalGateM;
    const bool fast_switch =
        (phase_gate_active &&
         selected->phase.has_value() &&
         selected->phase_error <= kSwitchFastPhaseGateRad &&
         selected->horizontal_innovation <=
             kSwitchFastMaxInnovationM &&
         selected->vertical_innovation <=
             kSwitchFastMaxVerticalInnovationM &&
         selected->size_consistency >=
             kArmorSwitchMinSizeConsistency &&
         selected->depth_change_ratio <=
             kMaxArmorSwitchDepthRatio &&
         selected->armor.confidence >= kSwitchFastConfidence &&
         orbit_residual.has_value() &&
         orbit_residual->horizontal <=
             kSwitchFastOrbitHorizontalGateM &&
         orbit_residual->vertical <=
             kSwitchFastOrbitVerticalGateM) ||
        (phase_gate_active && next_pair_from_history &&
         selected->armor.role == ArmorDetectionRole::kNextArmor &&
         selected->phase.has_value() &&
         selected->phase_error <= kPhaseContinuityGateRad &&
         selected->vertical_innovation <=
             kProvisionalSwitchMaxVerticalInnovationM &&
         selected->size_consistency >=
             kProvisionalSwitchMinSizeConsistency &&
         selected->armor.confidence >= 0.50 &&
         orbit_residual.has_value() &&
         orbit_residual->horizontal <=
             kShadowCenterSwitchEarlyHorizontalGateM &&
         orbit_residual->vertical <=
             kProvisionalSwitchMaxVerticalInnovationM) ||
        shadow_supported_handoff;
    const bool continuing_hypothesis =
        state.pending_switch_frames > 0 &&
        sameSwitchHypothesis(*selected, timestamp, state);
    if (fast_switch) {
      state.pending_switch_frames = 0;
      state.switch_window_frames = 0;
      state.pending_switch_timestamp = {};
      start_rate_inheritance = true;
      armor_switched = true;
      allow_velocity_update = false;
    } else if (continuing_hypothesis) {
      if (!advanceSwitchHypothesis(true, &*selected, timestamp, state)) {
        return std::nullopt;
      }
      armor_switched = false;
      allow_velocity_update = true;
    } else {
      startSwitchHypothesis(*selected, timestamp, state);
      start_rate_inheritance = true;
      armor_switched = true;
      allow_velocity_update = false;
    }
  } else if (selected && state.pending_switch_frames > 0) {
    if (sameSwitchHypothesis(*selected, timestamp, state)) {
      if (!advanceSwitchHypothesis(true, &*selected, timestamp, state)) {
        return std::nullopt;
      }
      armor_switched = false;
      allow_velocity_update = true;
    } else {
      startSwitchHypothesis(*selected, timestamp, state);
      start_rate_inheritance = true;
      armor_switched = true;
      allow_velocity_update = false;
    }
  }

  if (!selected) {
    if (!advanceSwitchHypothesis(false, nullptr, timestamp, state)) {
      return std::nullopt;
    }
    if (shadow_update.phase_continuous) {
      updateUniformRotationEstimate(
          state, timestamp, state.shadow_center_phase);
    } else if (coasting_phase_candidate &&
               coasting_phase_candidate->phase) {
      updateUniformRotationEstimate(
          state, timestamp, *coasting_phase_candidate->phase);
    }
    registerMissedFrame(state, timestamp);
    return makeCoastedTarget(timestamp, self_velocity, state);
  }

  const Eigen::Vector3d position_camera(selected->tvec[0],
                                        selected->tvec[1],
                                        selected->tvec[2]);
  Eigen::Vector3d tracked_position_imu = selected->position_imu;
  bool reject_position_and_speed = false;
  double observed_world_speed =
      std::hypot(state.target_velocity_world.x(),
                 state.target_velocity_world.y());
  if (state.initialized) {
    if (!armor_switched) {
      const Eigen::Vector3d average_self_velocity =
          0.5 * (state.last_self_velocity + self_velocity);
      const Eigen::Vector3d predicted =
          predictTrackedRelativePosition(
              state, average_self_velocity, dt);
      const Eigen::Vector3d innovation =
          selected->position_imu - predicted;
      if (state.velocity_reacquire_pending) {
        tracked_position_imu = selected->position_imu;
      } else {
        tracked_position_imu =
            predicted +
            Eigen::Vector3d(kAlphaBetaPositionGain * innovation.x(),
                            kAlphaBetaPositionGain * innovation.y(),
                            innovation.z());
      }

      const Eigen::Vector3d measured_relative_velocity =
          (selected->position_imu - state.position_imu) / dt;
      const Eigen::Vector3d measured_world_velocity =
          measured_relative_velocity + average_self_velocity;
      const bool check_translating_speed =
          state.motion_mode == TargetMotionMode::kTranslating &&
          !state.velocity_reacquire_pending;
      bool speed_anomaly = false;
      if (check_translating_speed) {
        speed_anomaly = isAnomalousTranslatingVelocity(
            measured_world_velocity, state.target_velocity_world, dt);
        if (speed_anomaly) {
          ++state.consecutive_speed_anomalies;
          if (!selected->strict_position_association) {
            reject_position_and_speed = true;
          }
        } else if (state.consecutive_speed_anomalies > 0) {
          state.consecutive_speed_anomalies = 0;
        }
      } else {
        state.consecutive_speed_anomalies = 0;
      }

      if (allow_velocity_update) {
        if (state.velocity_reacquire_pending) {
          if (measured_relative_velocity.allFinite() &&
              measured_world_velocity.allFinite() &&
              measured_world_velocity.norm() <=
                  kMaxPlausibleTargetSpeed) {
            state.target_velocity_world = measured_world_velocity;
            state.velocity_reacquire_pending = false;
            observed_world_speed =
                std::hypot(measured_world_velocity.x(),
                           measured_world_velocity.y());
          }
        } else if (!speed_anomaly) {
          Eigen::Vector3d corrected_world_velocity =
              state.target_velocity_world;
          corrected_world_velocity.x() +=
              kAlphaBetaVelocityGain * innovation.x() / dt;
          corrected_world_velocity.y() +=
              kAlphaBetaVelocityGain * innovation.y() / dt;
          corrected_world_velocity.z() =
              kVerticalVelocitySmoothing * measured_world_velocity.z() +
              (1.0 - kVerticalVelocitySmoothing) *
                  state.target_velocity_world.z();
          if (innovation.allFinite() &&
              measured_relative_velocity.allFinite() &&
              corrected_world_velocity.allFinite() &&
              corrected_world_velocity.norm() <=
                  kMaxPlausibleTargetSpeed) {
            state.target_velocity_world = corrected_world_velocity;
            observed_world_speed =
                std::hypot(corrected_world_velocity.x(),
                           corrected_world_velocity.y());
          }
        }
      }
    }
  }

  if (reject_position_and_speed) {
    if (!advanceSwitchHypothesis(false, nullptr, timestamp, state)) {
      return std::nullopt;
    }
    registerMissedFrame(state, timestamp);
    return makeCoastedTarget(timestamp, self_velocity, state);
  }

  if (start_rate_inheritance) {
    beginNextArmorHandoff(*selected, timestamp, state);
    beginAngularRateInheritance(state, timestamp, selected->phase);
  } else if (selected->phase) {
    updateUniformRotationEstimate(state, timestamp, *selected->phase);
  } else if (shadow_update.phase_continuous) {
    updateUniformRotationEstimate(
        state, timestamp, state.shadow_center_phase);
  }
  if (updateMotionMode(state, observed_world_speed, shadow_center_ready,
                       timestamp)) {
    return std::nullopt;
  }
  if (state.motion_mode == TargetMotionMode::kStatic) {
    state.target_velocity_world.setZero();
    state.target_yaw_rate = 0.0;
    state.angular_rate_inheritance_active = false;
    state.inherited_yaw_rate_consistent_fits = 0;
    state.inherited_yaw_rate_inconsistent_fits = 0;
    state.velocity_reacquire_pending = false;
  }
  state.velocity_imu = state.target_velocity_world - self_velocity;
  state.velocity_imu.z() =
      std::clamp(state.velocity_imu.z(),
                 -kMaxVerticalVelocityMps, kMaxVerticalVelocityMps);
  if (std::abs(state.velocity_imu.z()) <
      kVerticalVelocityDeadbandMps) {
    state.velocity_imu.z() = 0.0;
  }

  // 更新追踪状态
  state.initialized = true;
  state.missed_frames = 0;
  state.last_timestamp = timestamp;
  state.position_imu = tracked_position_imu;
  state.last_self_velocity = self_velocity;
  state.current_pair_last_observed = timestamp;
  state.selected_armor_index = selected->selection.index;
  state.locked_armor_center = selected->selection.center;
  state.locked_armor_area = selected->selection.area;
  state.locked_large_armor = selected->armor.large_armor;
  const auto& tracked_corners = selected->armor.corners;
  state.locked_bar_hints.left_center =
      0.5F * (tracked_corners[0] + tracked_corners[3]);
  state.locked_bar_hints.right_center =
      0.5F * (tracked_corners[1] + tracked_corners[2]);
  state.locked_bar_hints.left_length =
      cv::norm(tracked_corners[3] - tracked_corners[0]);
  state.locked_bar_hints.right_length =
      cv::norm(tracked_corners[2] - tracked_corners[1]);
  state.locked_bar_hints.pair_spacing =
      std::abs(state.locked_bar_hints.right_center.x -
               state.locked_bar_hints.left_center.x);
  state.locked_bar_hints.valid =
      state.locked_bar_hints.pair_spacing > 1.0F &&
      state.locked_bar_hints.left_length > 1.0F &&
      state.locked_bar_hints.right_length > 1.0F;
  state.pnp_rvec = Eigen::Vector3d(selected->rvec[0], selected->rvec[1],
                                   selected->rvec[2]);
  state.pnp_tvec = position_camera;
  state.continuous_valid_frames =
      std::min(state.continuous_valid_frames + 1, kStableFramesBeforeOutput);
  state.local_detection_roi = {};
  const bool local_detection_active =
      state.motion_mode == TargetMotionMode::kRotating ||
      state.uniform_rotation_ready ||
      state.angular_rate_inheritance_active;
  if (local_detection_active && position_camera.z() > 0.1 &&
      calibration.matrix.rows >= 2 &&
      calibration.matrix.cols >= 2) {
    const double fx = calibration.matrix.at<double>(0, 0);
    const double fy = calibration.matrix.at<double>(1, 1);
    const double cx = calibration.matrix.at<double>(0, 2);
    const double cy = calibration.matrix.at<double>(1, 2);
    cv::Point2f roi_center = selected->selection.center;
    double roi_depth = position_camera.z();
    const bool model_centered =
        state.rotation_stage == RotationStage::kMature &&
        state.shadow_center_initialized;
    if (model_centered) {
      const auto center_camera = imuToCamera(
          state.shadow_center_imu, calibration, normalized_imu_q);
      if (center_camera && center_camera->z() > 0.1) {
        roi_center = cv::Point2f(
            static_cast<float>(cx + fx * center_camera->x() /
                                        center_camera->z()),
            static_cast<float>(cy + fy * center_camera->y() /
                                        center_camera->z()));
        roi_depth = center_camera->z();
      }
    }
    const double horizontal_radius_m =
        model_centered ? 0.62 : 0.42;
    const double vertical_radius_m =
        model_centered ? 0.32 : 0.24;
    const int half_width = cvRound(std::clamp(
        fx * horizontal_radius_m / roi_depth, 120.0, 420.0));
    const int half_height = cvRound(std::clamp(
        fy * vertical_radius_m / roi_depth, 70.0, 260.0));
    state.local_detection_roi = cv::Rect(
        cvRound(roi_center.x) - half_width,
        cvRound(roi_center.y) - half_height,
        2 * half_width, 2 * half_height);
  }

  // 速度兜底与生成预测
  if (!state.velocity_imu.allFinite()) {
    state.velocity_imu.setZero();
  }
  if (state.continuous_valid_frames < kStableFramesBeforeOutput) {
    return std::nullopt;
  }

  // 构造并返回结果
  Target target;
  target.position = tracked_position_imu;
  target.velocity = state.velocity_imu;
  if (hasMatureRotationCenter(state)) {
    target.rotation_center = state.shadow_center_imu;
    target.has_rotation_center = true;
  }
  target.yaw_rate = state.target_yaw_rate;
  target.yaw_rate_confidence = state.yaw_rate_confidence;
  target.uniform_rotation = state.uniform_rotation_ready;
  target.motion_mode = state.motion_mode;
  target.armor_half_width =
      (selected->armor.large_armor ? kLargeArmorWidthM : kSmallArmorWidthM) *
      0.5;
  target.armor_half_height = kArmorHeightM * 0.5;
  target.pose_age_ms = 0.0;
  target.pose_fresh = true;
  target.predicted_fire_valid = false;
  return target;
}

// 将结果可视化
void lesson04_draw(cv::Mat& image, const std::vector<Armor>& armors,
                   const std::optional<Target>& target,
                   const Eigen::Quaterniond& imu_q,
                   const CameraCalibration& calibration,
                   const TrackingState& state) {
  if (image.empty() || !calibration.valid()) return;

  if (target && state.initialized) {
    if (state.rotation_stage == RotationStage::kMature &&
        target->motion_mode == TargetMotionMode::kRotating &&
        target->has_rotation_center) {
      Eigen::Vector3d predicted_endpoint = target->position;
      const auto orbiting_endpoint = predictOrbitingArmorPosition(
          target->position, target->rotation_center,
          target->yaw_rate, kPredictionSeconds);
      if (orbiting_endpoint) {
        predicted_endpoint = *orbiting_endpoint;
      }
      const auto predicted_camera = imuToCamera(
          predicted_endpoint, calibration, imu_q.normalized());
      if (!predicted_camera || predicted_camera->z() <= 0.1) return;
      const cv::Vec3d zero(0.0, 0.0, 0.0);
      std::vector<cv::Point2f> projected_center;
      cv::projectPoints(
          std::vector<cv::Point3f>{
              cv::Point3f(static_cast<float>((*predicted_camera).x()),
                          static_cast<float>((*predicted_camera).y()),
                          static_cast<float>((*predicted_camera).z()))},
          zero, zero, calibration.matrix, calibration.distortion,
          projected_center);
      if (projected_center.empty()) return;
      cv::circle(
          image,
          cv::Point(cvRound(projected_center.front().x),
                    cvRound(projected_center.front().y)),
          5, cv::Scalar(0, 255, 255), cv::FILLED, cv::LINE_AA);
      return;
    }

    Armor armor;
    armor.large_armor = state.locked_large_armor;
    if (target->pose_fresh && state.selected_armor_index < armors.size()) {
      armor = armors[state.selected_armor_index];
      armor.large_armor = state.locked_large_armor;
      const std::vector<cv::Point2f> current_box(armor.corners.begin(),
                                                  armor.corners.end());
      drawPolygon(image, current_box, cv::Scalar(0, 255, 0), 2);

      const cv::Point2f current_center = armorCenter(armor);
      cv::circle(image,
                 cv::Point(cvRound(current_center.x),
                           cvRound(current_center.y)),
                 4, cv::Scalar(0, 255, 0), -1, cv::LINE_AA);
    }

    const Eigen::Quaterniond normalized_imu_q = imu_q.normalized();
    const Eigen::Vector3d predicted_imu =
        target->position + target->velocity * kPredictionSeconds;
    const auto predicted_camera =
        imuToCamera(predicted_imu, calibration, normalized_imu_q);
    if (!predicted_camera) return;

    const cv::Vec3d rvec(state.pnp_rvec.x(), state.pnp_rvec.y(),
                         state.pnp_rvec.z());
    const cv::Vec3d predicted_tvec(predicted_camera->x(),
                                   predicted_camera->y(),
                                   predicted_camera->z());
    std::vector<cv::Point2f> predicted_box;
    cv::projectPoints(armorObjectPoints(armor), rvec, predicted_tvec,
                      calibration.matrix, calibration.distortion,
                      predicted_box);
    drawPolygon(image, predicted_box, cv::Scalar(0, 255, 255), 2);

    const cv::Point2f predicted_center =
        (predicted_box[0] + predicted_box[1] + predicted_box[2] +
         predicted_box[3]) *
        0.25F;
    cv::circle(image,
               cv::Point(cvRound(predicted_center.x),
                         cvRound(predicted_center.y)),
               4, cv::Scalar(0, 255, 255), -1, cv::LINE_AA);
  }

}
}  // namespace training
