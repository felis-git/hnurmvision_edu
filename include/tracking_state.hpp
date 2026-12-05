#pragma once

#include "types.hpp"

#include <Eigen/Geometry>
#include <cstddef>
#include <deque>
#include <limits>
#include <optional>

namespace training {
struct ArmorPhaseSample {
  TimePoint timestamp{};
  double unwrapped_phase = 0.0;
};

struct RotationEvidenceSample {
  TimePoint timestamp{};
  bool valid_rotation = false;
  bool stop_evidence = false;
};

// 仅第四讲使用；由学员设计跨帧状态，其余讲不接收它。
struct TrackingState {
  bool initialized = false;
  unsigned missed_frames = 0;
  unsigned continuous_valid_frames = 0;

  TimePoint last_timestamp{};
  Eigen::Vector3d position_imu = Eigen::Vector3d::Zero();
  Eigen::Vector3d velocity_imu = Eigen::Vector3d::Zero();
  Eigen::Vector3d target_velocity_world = Eigen::Vector3d::Zero();
  Eigen::Vector3d last_self_velocity = Eigen::Vector3d::Zero();
  double target_yaw_rate = 0.0;
  double yaw_rate_confidence = 0.0;
  bool uniform_rotation_ready = false;
  bool rotation_lead_valid = false;
  TimePoint last_rotation_evidence{};
  unsigned consecutive_phase_outliers = 0;
  RotationStage rotation_stage = RotationStage::kNone;
  RotationHealth rotation_health = RotationHealth::kStable;
  TimePoint rotation_stage_started{};
  TimePoint last_rotation_anchor{};
  unsigned rotation_stage_frames = 0;
  unsigned rotation_stage_valid_frames = 0;
  unsigned rotation_phase_evaluated_frames = 0;
  unsigned rotation_phase_paused_frames = 0;
  unsigned rotation_phase_recovery_valid_frames = 0;
  unsigned rotation_phase_stat_reset_serial = 0;
  bool rotation_phase_recovery_active = false;
  unsigned rotation_stage_center_valid_frames = 0;
  unsigned rotation_candidate_center_ratio_frames = 0;
  unsigned rotation_candidate_center_ratio_valid_frames = 0;
  TimePoint rotation_candidate_center_ratio_started{};
  unsigned rotation_stage_dynamic_valid_frames = 0;
  unsigned rotation_direction_switches = 0;
  int rotation_direction_sign = 0;
  unsigned rotation_suspicion_frames = 0;
  unsigned rotation_model_fault_frames = 0;
  unsigned rotation_consecutive_mismatch_frames = 0;
  TimePoint rotation_fault_started{};
  double rotation_center_residual_m =
      std::numeric_limits<double>::infinity();
  double rotation_phase_residual_deg = 180.0;
  std::deque<RotationEvidenceSample> rotation_evidence_samples;
  std::deque<RotationStageEvent> rotation_stage_events;
  MotionDecisionDiagnostics motion_diagnostics;
  PositionStopDiagnostics position_stop;
  TargetMotionMode motion_mode = TargetMotionMode::kUnknown;
  TargetMotionMode candidate_motion_mode = TargetMotionMode::kUnknown;
  unsigned motion_mode_candidate_frames = 0;
  std::deque<ArmorPhaseSample> armor_phase_samples;
  PhaseEstimateDiagnostics phase_estimate;
  std::optional<double> last_armor_phase;
  double unwrapped_armor_phase = 0.0;
  TimePoint last_rotation_update{};

  // 换板后暂时沿用换板前角速度，待新板相位窗口稳定后再验证。
  bool angular_rate_inheritance_active = false;
  double inherited_target_yaw_rate = 0.0;
  double inherited_yaw_rate_confidence = 0.0;
  unsigned inherited_yaw_rate_consistent_fits = 0;
  unsigned inherited_yaw_rate_inconsistent_fits = 0;
  unsigned consecutive_speed_anomalies = 0;

  // 临时候选先参与跟踪和开火，后台累计有限帧证据决定是否正式换板。
  unsigned pending_switch_frames = 0;
  unsigned switch_window_frames = 0;
  TimePoint pending_switch_timestamp{};
  Eigen::Vector3d pending_switch_position = Eigen::Vector3d::Zero();
  bool pending_switch_large_armor = false;
  bool velocity_reacquire_pending = false;

  // 固定旋转中心估计：中心参考点在IMU/世界系中保持固定，
  // 仅允许固定漂移范围内的滤波修正，不进行中心平移预测。
  bool shadow_center_initialized = false;
  bool shadow_center_ever_initialized = false;
  Eigen::Vector3d shadow_center_imu = Eigen::Vector3d::Zero();
  double rotation_center_drift_m =
      std::numeric_limits<double>::infinity();
  double rotation_center_jitter_m =
      std::numeric_limits<double>::infinity();
  double rotation_center_mad_m =
      std::numeric_limits<double>::infinity();
  bool rotation_candidate_center_anchor_initialized = false;
  Eigen::Vector3d rotation_candidate_center_anchor_imu =
      Eigen::Vector3d::Zero();
  RotationCenterDiagnostics rotation_center_diagnostics;
  double shadow_normal_sign = -1.0;
  double shadow_center_phase = 0.0;
  TimePoint shadow_phase_last_update{};
  unsigned shadow_phase_reject_frames = 0;
  unsigned shadow_center_board_index = 0;
  unsigned shadow_pending_board_index = 0;
  unsigned shadow_pending_board_frames = 0;
  unsigned shadow_center_misses = 0;
  bool shadow_last_center_continuous = false;
  bool shadow_last_phase_continuous = false;
  std::deque<Eigen::Vector3d> shadow_center_recent;

  // 保留当前帧的 PnP 和装甲板选择结果，供第四讲绘制使用。
  std::size_t selected_armor_index = 0;
  cv::Point2f locked_armor_center{};
  cv::Rect local_detection_roi{};
  ArmorBarHints locked_bar_hints;
  NextAnchorHints next_anchor;
  TimePoint next_anchor_last_seen{};
  TimePoint current_pair_last_observed{};
  TimePoint handoff_latch_until{};
  double locked_armor_area = 0.0;
  bool locked_large_armor = false;
  Eigen::Vector3d pnp_rvec = Eigen::Vector3d::Zero();
  Eigen::Vector3d pnp_tvec = Eigen::Vector3d::Zero();

};
}  // namespace training
