#include "lessons.hpp"
#include "target_motion.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

namespace training {
namespace {
constexpr double kGravity = 9.81;
constexpr double kMountPitchDownRad = 25.0 * kPi / 180.0;
constexpr double kLaunchPitchBiasDownRad = 0.0;
// 实测FIRE发布到弹丸生成的中位延迟约5 ms。
constexpr double kSimulationFireDelaySeconds = 0.005;
// 实测命令发布到云台反馈进入容差的中位延迟约18 ms。
constexpr double kGimbalResponseSeconds = 0.018;
constexpr double kConvergenceSeconds = 1e-3;
constexpr double kMaxProcessingDelaySeconds = 0.500;
constexpr double kMaxPitchRad = 45.0 * kPi / 180.0;
constexpr int kMaxIterations = 8;
constexpr double kMinRotationLeadConfidence = 0.35;

struct BallisticSolution {
  double pitch_up_rad = 0.0;  // ROS约定：相对水平面向上为正
  double flight_time = 0.0;
};

double normalizeAngle(double angle) {
  while (angle > kPi) angle -= 2.0 * kPi;
  while (angle < -kPi) angle += 2.0 * kPi;
  return angle;
}

std::optional<BallisticSolution> solveBallistic(double speed,
                                                double horizontal_distance,
                                                double relative_height) {
  if (!std::isfinite(speed) || speed <= 0.0 ||
      !std::isfinite(horizontal_distance) || horizontal_distance <= 1e-6 ||
      !std::isfinite(relative_height)) {
    return std::nullopt;
  }

  const double a =
      kGravity * horizontal_distance * horizontal_distance /
      (2.0 * speed * speed);

  double tan_pitch = 0.0;
  if (std::abs(a) < 1e-12) {
    tan_pitch = relative_height / horizontal_distance;
  } else {
    const double discriminant =
        horizontal_distance * horizontal_distance -
        4.0 * a * (a + relative_height);
    if (!std::isfinite(discriminant) || discriminant < 0.0) {
      return std::nullopt;
    }

    const double sqrt_discriminant = std::sqrt(discriminant);
    const double tan_low =
        (horizontal_distance - sqrt_discriminant) / (2.0 * a);
    const double tan_high =
        (horizontal_distance + sqrt_discriminant) / (2.0 * a);

    const double pitch_low = std::atan(tan_low);
    const double pitch_high = std::atan(tan_high);
    const double time_low =
        horizontal_distance / (speed * std::cos(pitch_low));
    const double time_high =
        horizontal_distance / (speed * std::cos(pitch_high));

    if (std::isfinite(time_low) && time_low > 0.0 &&
        (!std::isfinite(time_high) || time_high <= 0.0 ||
         time_low <= time_high)) {
      tan_pitch = tan_low;
    } else {
      tan_pitch = tan_high;
    }
  }

  const double pitch = std::atan(tan_pitch);
  const double cosine = std::cos(pitch);
  if (!std::isfinite(pitch) || cosine <= 1e-9) return std::nullopt;

  const double flight_time = horizontal_distance / (speed * cosine);
  if (!std::isfinite(flight_time) || flight_time <= 0.0) {
    return std::nullopt;
  }
  return BallisticSolution{pitch, flight_time};
}

struct AimPrediction {
  Eigen::Vector3d relative_position = Eigen::Vector3d::Zero();
  bool rotation_facing_ok = true;
};

AimPrediction predictAimedArmorPosition(
    const Target& target, const Eigen::Vector3d& self_velocity,
    const Eigen::Vector3d& muzzle_position_imu, double prediction_time) {
  if (target.motion_mode == TargetMotionMode::kRotating &&
      target.has_rotation_center) {
    const Eigen::Vector3d offset =
        target.position - target.rotation_center;
    const double to_muzzle_x =
        muzzle_position_imu.x() - target.rotation_center.x();
    const double to_muzzle_y =
        muzzle_position_imu.y() - target.rotation_center.y();
    if (std::hypot(to_muzzle_x, to_muzzle_y) > 1e-6) {
      const double shooter_angle = std::atan2(to_muzzle_y, to_muzzle_x);
      const double phase =
          std::atan2(offset.y(), offset.x()) +
          target.yaw_rate * prediction_time;
      double best_error = std::numeric_limits<double>::infinity();
      Eigen::Vector3d best_position = target.position;
      for (unsigned board = 0; board < 4; ++board) {
        const double normal_angle = phase + board * 0.5 * kPi;
        const double error =
            std::abs(wrapAngleRad(normal_angle - shooter_angle));
        if (error < best_error) {
          best_error = error;
          best_position =
              target.rotation_center +
              Eigen::Vector3d(kArmorOrbitRadiusM * std::cos(normal_angle),
                              kArmorOrbitRadiusM * std::sin(normal_angle),
                              offset.z());
        }
      }
      return {best_position - muzzle_position_imu,
              best_error <= 42.5 * kPi / 180.0};
    }
  }
  if (target.motion_mode == TargetMotionMode::kStatic) {
    return {
        target.position - self_velocity * prediction_time -
            muzzle_position_imu,
        true};
  }
  if (target.motion_mode == TargetMotionMode::kTranslating) {
    return {
        target.position + target.velocity * prediction_time -
            muzzle_position_imu,
        true};
  }
  return {target.position - muzzle_position_imu, true};
}
}  // namespace

// 第五讲：弹道解算
//
// 输入格式：
//   target       : const Target&；position 单位 m，velocity 单位 m/s，二者均采用
//                  第四讲规定的 x 向前、y 向左、z 向上坐标系。
//   timestamp    : TimePoint，target 对应的图像时刻，用于计算预测时间。
//   bullet_speed : double，弹丸初速度，单位 m/s，必须为有限正数。
//   self_velocity: 己方底盘在IMU/世界系中的线速度，仅用于诊断；目标速度已是相对量。
//   muzzle_position_imu: 枪口相对云台原点在IMU/世界系中的位置。
// 输出格式：
//   Command：
//   - control : true 表示请求云台跟随；无法产生安全解时必须为 false；
//   - shoot   : 请求发射，最终由 IO 根据位姿年龄和落点安全区门控；
//   - yaw     : 世界/IMU 参考系下的绝对偏航角，单位 rad；
//   - pitch   : 仿真器命令角，单位 rad，向下为正。
// 验收：仿真器完成静止靶、平移靶任务。
Command lesson05_aiming(const Target& target, TimePoint timestamp,
                        double bullet_speed,
                        const Eigen::Vector3d& self_velocity,
                        const Eigen::Vector3d& muzzle_position_imu) {
  if (!target.position.allFinite() || !target.velocity.allFinite() ||
      !std::isfinite(target.yaw_rate) ||
      !std::isfinite(target.yaw_rate_confidence) ||
      !self_velocity.allFinite() || !muzzle_position_imu.allFinite() ||
      !std::isfinite(bullet_speed) || bullet_speed <= 0.0) {
    return Command{};
  }

  const double processing_delay =
      std::clamp(std::chrono::duration<double>(Clock::now() - timestamp).count(),
                 0.0, kMaxProcessingDelaySeconds);
  const double fixed_delay =
      processing_delay + kGimbalResponseSeconds +
      kSimulationFireDelaySeconds;
  double flight_time = 0.0;
  Eigen::Vector3d predicted_position;
  bool rotation_facing_ok = true;
  std::optional<BallisticSolution> solution;

  for (int iteration = 0; iteration < kMaxIterations; ++iteration) {
    const AimPrediction prediction = predictAimedArmorPosition(
        target, self_velocity, muzzle_position_imu,
        fixed_delay + flight_time);
    predicted_position = prediction.relative_position;
    rotation_facing_ok = prediction.rotation_facing_ok;

    const double horizontal_distance =
        std::hypot(predicted_position.x(), predicted_position.y());
    solution = solveBallistic(bullet_speed, horizontal_distance,
                              predicted_position.z());
    if (!solution) return Command{};

    if (std::abs(solution->flight_time - flight_time) <
        kConvergenceSeconds) {
      flight_time = solution->flight_time;
      const AimPrediction final_prediction = predictAimedArmorPosition(
          target, self_velocity, muzzle_position_imu,
          fixed_delay + flight_time);
      predicted_position = final_prediction.relative_position;
      rotation_facing_ok = final_prediction.rotation_facing_ok;
      break;
    }
    flight_time = solution->flight_time;
  }

  if (!solution) return Command{};

  const double horizontal_distance =
      std::hypot(predicted_position.x(), predicted_position.y());
  solution = solveBallistic(bullet_speed, horizontal_distance,
                            predicted_position.z());
  if (!solution || horizontal_distance <= 0.0 ||
      !std::isfinite(horizontal_distance)) {
    return Command{};
  }

  const double yaw =
      normalizeAngle(std::atan2(predicted_position.y(),
                                predicted_position.x()));
  const double launch_pitch_up_rad = solution->pitch_up_rad;
  // 25°是仿真器水平发射时的命令零位；弹道向上时应减小向下命令。
  const double command_pitch_down_rad =
      kMountPitchDownRad - launch_pitch_up_rad +
      kLaunchPitchBiasDownRad;
  if (!std::isfinite(yaw) || !std::isfinite(command_pitch_down_rad) ||
      std::abs(command_pitch_down_rad) > kMaxPitchRad) {
    return Command{};
  }

  Command command;
  command.control = true;
  const bool motion_mode_known =
      target.motion_mode != TargetMotionMode::kUnknown;
  const bool needs_rotation_lead =
      target.motion_mode == TargetMotionMode::kRotating;
  const bool rotation_prediction_ready =
      !needs_rotation_lead ||
      (target.uniform_rotation &&
       target.yaw_rate_confidence >= kMinRotationLeadConfidence &&
       target.has_rotation_center &&
       target.model_age_ms <= 80.0 &&
       target.predicted_fire_valid);
  const bool prediction_ready =
      motion_mode_known && rotation_prediction_ready &&
      rotation_facing_ok;
  command.shoot = prediction_ready;
  command.motion_mode = target.motion_mode;
  command.yaw = yaw;
  command.pitch = command_pitch_down_rad;
  command.target_distance = horizontal_distance;
  command.armor_half_width = target.armor_half_width;
  command.armor_half_height = target.armor_half_height;
  command.pose_age_ms = target.pose_age_ms;
  command.predicted_fire_valid = target.predicted_fire_valid;

  return command;
}
}  // namespace training
