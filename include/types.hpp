#pragma once
#include <Eigen/Geometry>
#include <opencv2/core.hpp>
#include <array>
#include <chrono>
#include <cstddef>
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
  bool local_next_pair_from_history = false;
  bool next_anchor_observed = false;
  cv::Point2f next_anchor_center{};
  float next_anchor_length = 0.0F;
  int next_anchor_side = 0;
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
