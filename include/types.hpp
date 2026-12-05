#pragma once
#include <Eigen/Geometry>
#include <opencv2/core.hpp>
#include <array>
#include <chrono>
#include <cstddef>
#include <deque>
#include <optional>

namespace training {
using Clock = std::chrono::steady_clock;
using TimePoint = Clock::time_point;
constexpr double kPi = 3.14159265358979323846;

// IO 提供的算法输入；错误、连接状态和设备模式留在 IO 层。
struct CameraCalibration {
  cv::Mat matrix; // 3x3 CV_64F，相机光学坐标系
  cv::Mat distortion;
  Eigen::Matrix3d camera_to_gimbal = Eigen::Matrix3d::Identity();
  Eigen::Vector3d camera_to_gimbal_translation = Eigen::Vector3d::Zero();
  Eigen::Vector3d muzzle_to_gimbal = Eigen::Vector3d::Zero();
  unsigned width=0, height=0;
  bool valid() const { return !matrix.empty(); }
};

struct SensorData {
  cv::Mat image;  // CV_8UC3，BGR，独立拥有像素内存
  TimePoint timestamp{};
  Eigen::Quaterniond imu_q = Eigen::Quaterniond::Identity();
  double bullet_speed = 0;  // m/s
  Eigen::Vector3d self_velocity = Eigen::Vector3d::Zero();  // ROS/IMU世界系，m/s
  double self_yaw_rate = 0;  // rad/s，绕竖直轴
  double sensor_skew_ms = 0;  // 图像时刻 - 匹配反馈时刻；正值表示反馈更旧
};

// 第三讲输出：一块装甲板的图像观测。
enum class ArmorDetectionSource {
  kGlobalStrict,
  kLocalRelaxed,
};

enum class ArmorDetectionRole {
  kUnknown,
  kCurrentArmor,
  kNextArmor,
};

struct ArmorBarHints {
  cv::Point2f left_center{};
  cv::Point2f right_center{};
  float left_length = 0.0F;
  float right_length = 0.0F;
  float pair_spacing = 0.0F;
  bool valid = false;
};

struct NextAnchorHints {
  cv::Point2f center{};
  float length = 0.0F;
  int side = 0;  // -1=left, +1=right
  unsigned evidence_frames = 0;
  bool valid = false;
};

struct DetectionHints {
  std::optional<cv::Rect> local_roi;
  ArmorBarHints current_armor;
  NextAnchorHints next_anchor;
  bool run_global_strict = true;
  bool fallback_global_on_local_miss = false;
};

struct Armor {
  std::array<cv::Point2f, 4> corners{};  // 左上、右上、右下、左下
  bool large_armor = false;
  double confidence = 0;
  ArmorDetectionSource source = ArmorDetectionSource::kGlobalStrict;
  double pattern_score = 0.0;
  double pattern_bright_fraction = 0.0;
  double pattern_component_fraction = 0.0;
  double pattern_center_score = 0.0;
  double pattern_contrast = 0.0;
  double pattern_central_mean = 0.0;
  int pattern_central_max = 0;
  double pattern_otsu_threshold = 0.0;
  int pattern_bright_threshold = 0;
  int pattern_bright_pixels = 0;
  int pattern_saturated_bright_pixels = 0;
  int pattern_gray_above_threshold = 0;
  int pattern_center_gray = 0;
  double pattern_saturated_hue_mean_deg = -1.0;
  int pattern_saturated_blue_pixels = 0;
  int pattern_saturated_green_pixels = 0;
  int pattern_saturated_red_pixels = 0;
  int pattern_saturated_magenta_pixels = 0;
  double pattern_saturated_component_fraction = 0.0;
  double pattern_saturated_component_dx = 0.0;
  double pattern_saturated_component_dy = 0.0;
  bool pattern_saturated_component_at_center = false;
  double pattern_size_reliability = 0.0;
  double pattern_blue_fraction = 0.0;
  double shape_score = 0.0;
  double geometric_confidence = 0.0;
  ArmorDetectionRole role = ArmorDetectionRole::kUnknown;
};

// 检测与跟踪之间的必要状态通信。
struct DetectionDiagnostics {
  std::size_t local_armors = 0;
  bool local_detection_ran = false;
  std::size_t local_current_pair_accepted = 0;
  std::size_t local_next_pair_accepted = 0;
  bool local_next_pair_from_history = false;
  bool next_anchor_observed = false;
  cv::Point2f next_anchor_center{};
  float next_anchor_length = 0.0F;
  int next_anchor_side = 0;
  bool global_detection_ran = false;
  std::size_t global_armors = 0;
  std::size_t rank_geometry_rejected = 0;
  std::size_t rank_confidence_rejected = 0;
  std::size_t ranked_candidates = 0;
  std::size_t pnp_attempts = 0;
  std::size_t pnp_successes = 0;
  std::size_t position_rejected = 0;
  std::size_t phase_rejected = 0;
  std::size_t phase_missing = 0;
  bool continuous_candidate = false;
  bool provisional_candidate = false;
};

enum class RotationStage {
  kNone,
  kCandidate,
  kMature,
};

enum class RotationHealth {
  kStable,
  kDegraded,
  kCritical,
};

enum class RotationStageChangeReason {
  kNone,
  kCandidateEntered,
  kRotationConfirmed,
  kCandidateTimeout,
  kRotationStopped,
  kPositionStopped,
  kRotationTimeout,
  kModelFault,
  kTrackingLost,
  kPhaseTimeout,
  kTrackingReset,
};

struct RotationCenterDiagnostics {
  unsigned frames = 0;
  unsigned accepted_samples = 0;
  unsigned rejected_no_observation = 0;
  unsigned rejected_no_normal = 0;
  unsigned rejected_hard_outlier = 0;
  unsigned rejected_robust_outlier = 0;
  unsigned rejected_innovation = 0;
  unsigned rejected_drift = 0;
  double normal_dot = 0.0;
  double normal_sign = 0.0;
};

struct RotationStageEvent {
  RotationStage previous = RotationStage::kNone;
  RotationStage current = RotationStage::kNone;
  RotationStageChangeReason reason = RotationStageChangeReason::kNone;
  RotationHealth health_before = RotationHealth::kStable;
  double yaw_rate = 0.0;
  double yaw_rate_confidence = 0.0;
  double valid_ratio = 0.0;
  double center_valid_ratio = 0.0;
  double dynamic_valid_ratio = 0.0;
  double stage_age_ms = 0.0;
  double center_ratio_window_ms = 0.0;
  double center_residual_m = 0.0;
  double center_drift_m = 0.0;
  double center_jitter_m = 0.0;
  double center_mad_m = 0.0;
  double phase_residual_deg = 0.0;
  double model_age_ms = 0.0;
  double fault_age_ms = 0.0;
  unsigned valid_frames = 0;
  unsigned phase_frames = 0;
  unsigned phase_paused_frames = 0;
  unsigned center_ratio_valid_frames = 0;
  unsigned center_ratio_frames = 0;
  unsigned direction_switches = 0;
  unsigned model_fault_frames = 0;
  unsigned consecutive_mismatch_frames = 0;
  bool center_anchor_ready = false;
  std::size_t center_samples = 0;
  RotationCenterDiagnostics center_diagnostics;
  bool pose_fresh = false;
};

enum class PhaseWindowResetReason {
  kNone,
  kSampleGap,
  kStepOutlier,
  kStepOutlierLimit,
  kHandoff,
  kHoldTimeout,
  kTrackingReset,
  kUnknownReset,
};

struct PhaseEstimateDiagnostics {
  unsigned reset_serial = 0;
  PhaseWindowResetReason reset_reason = PhaseWindowResetReason::kNone;
  unsigned samples = 0;
  unsigned inliers = 0;
  double span_s = 0.0;
  double measured_yaw_rate_radps = 0.0;
  double confidence = 0.0;
  double residual_rad = 0.0;
  bool fit_valid = false;
};

struct PositionStopSegmentEvidence {
  TimePoint completed{};
  bool static_segment = false;
};

struct PositionStopDiagnostics {
  bool segment_initialized = false;
  TimePoint segment_started{};
  TimePoint last_update{};
  bool armor_locked = false;
  std::size_t locked_armor_index = 0;
  Eigen::Vector3d self_motion_offset = Eigen::Vector3d::Zero();
  Eigen::Vector3d last_self_velocity = Eigen::Vector3d::Zero();
  bool has_last_self_velocity = false;
  bool has_last_accepted_position = false;
  Eigen::Vector3d last_accepted_position = Eigen::Vector3d::Zero();
  std::deque<Eigen::Vector3d> segment_positions;
  std::deque<PositionStopSegmentEvidence> segment_history;
  unsigned static_segments_0_5_s = 0;
  unsigned static_segments_1_0_s = 0;
  unsigned last_segment_samples = 0;
  double last_horizontal_delta_m = 0.0;
  double last_vertical_delta_m = 0.0;
  double last_frame_jump_m = 0.0;
  unsigned consecutive_position_outliers = 0;
  unsigned discarded_position_outliers = 0;
  bool last_segment_valid = false;
  bool last_segment_static = false;
  bool static_evidence_ready = false;
};

constexpr unsigned kRotationGateStageTime = 1U << 0;
constexpr unsigned kRotationGateValidFrames = 1U << 1;
constexpr unsigned kRotationGateDirection = 1U << 2;
constexpr unsigned kRotationGatePhaseRatio = 1U << 3;
constexpr unsigned kRotationGateCenterRatio = 1U << 4;
constexpr unsigned kRotationGateDynamicRatio = 1U << 5;

// 第四讲单帧决策快照，供低频诊断日志读取，不参与算法控制。
struct MotionDecisionDiagnostics {
  unsigned candidate_fast_fail_mask = 0;
  unsigned candidate_relaxed_fail_mask = 0;
  double candidate_stage_ms = 0.0;
  unsigned candidate_frames = 0;
  unsigned candidate_valid_frames = 0;
  unsigned candidate_phase_frames = 0;
  unsigned candidate_phase_paused_frames = 0;
  double candidate_phase_ratio = 0.0;
  double candidate_center_ratio = 0.0;
  double candidate_dynamic_ratio = 0.0;
  unsigned candidate_direction_switches = 0;

  bool rotation_lead_ready = false;
  bool center_ready = false;
  bool dynamic_ready = false;
  bool phase_stable = false;
  bool stop_evidence = false;
  bool stop_window_satisfied = false;
  unsigned stop_window_samples = 0;
  unsigned stop_window_stop_samples = 0;
  unsigned stop_window_rotation_samples = 0;
  double stop_window_span_s = 0.0;
  double stop_window_stop_ratio = 0.0;
  double stop_window_rotation_ratio = 0.0;

  bool static_evidence = false;
  bool translation_evidence = false;
  bool translation_ignored_by_rotation = false;
  bool trans_rotation_hold = false;
  bool mature_anchor_observed = false;
  bool mature_mode_evaluated = false;
  double observed_world_speed_mps = 0.0;
};

enum class TargetMotionMode {
  kUnknown,
  kStatic,
  kTranslating,
  kRotating,
};

// 第四讲输出：当前时刻的单目标状态。短时预测时 pose_fresh=false。
struct Target {
  Eigen::Vector3d position = Eigen::Vector3d::Zero();  // m，IMU稳定系中相对云台原点的目标向量
  Eigen::Vector3d velocity = Eigen::Vector3d::Zero();  // m/s，目标相对己方原点的速度，已包含自车运动影响
  double yaw_rate = 0.0;  // rad/s，由装甲板PnP法向相位估计的目标转向角速度
  double yaw_rate_confidence = 0.0;  // 0~1，匀角速度相位拟合可信度
  bool uniform_rotation = false;  // 是否已稳定进入匀角速度预测模式
  TargetMotionMode motion_mode = TargetMotionMode::kUnknown;
  double armor_half_width = 0.0675;  // m
  double armor_half_height = 0.0275;  // m
  Eigen::Vector3d rotation_center = Eigen::Vector3d::Zero();
  bool has_rotation_center = false;
  double model_age_ms = 0.0;
  double pose_age_ms = 0.0;  // 距最后一次有效PnP的时间
  bool pose_fresh = true;  // 当前帧是否获得了通过的 PnP；短时预测时为 false
  bool predicted_fire_valid = false;  // 短时预测仍允许受控发射
};

// 第五讲输出：绝对角使用 rad，IO 边界统一转换单位和方向。
struct Command {
  bool control = false;
  bool shoot = false;
  TargetMotionMode motion_mode = TargetMotionMode::kUnknown;
  double yaw = 0;
  double pitch = 0;  // 仿真器命令约定：向下为正
  double target_distance = 0;  // m，水平距离
  double armor_half_width = 0.0675;  // m
  double armor_half_height = 0.0275;  // m
  double pose_age_ms = 0.0;
  bool predicted_fire_valid = false;
};
}  // namespace training
