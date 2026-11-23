#include "lessons.hpp"

#include <algorithm>
#include <cmath>
#include <optional>

namespace training {
namespace {
constexpr double kGravity = 9.81;
constexpr double kMountPitchRad = 25.0 * kPi / 180.0;
constexpr double kSimulationFireDelaySeconds = 0.0;
constexpr double kConvergenceSeconds = 1e-3;
constexpr double kMaxProcessingDelaySeconds = 0.500;
constexpr double kMaxPitchRad = 45.0 * kPi / 180.0;
constexpr double kMaxAimHeightM = 0.10;
constexpr int kMaxIterations = 8;

struct BallisticSolution {
  double pitch_above_horizontal = 0.0;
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
}  // namespace

// 第五讲：弹道解算
//
// 输入格式：
//   target       : const Target&；position 单位 m，velocity 单位 m/s，二者均采用
//                  第四讲规定的 x 向前、y 向左、z 向上坐标系。
//   timestamp    : TimePoint，target 对应的图像时刻，用于计算预测时间。
//   bullet_speed : double，弹丸初速度，单位 m/s，必须为有限正数。
// 输出格式：
//   Command：
//   - control : true 表示请求云台跟随；无法产生安全解时必须为 false；
//   - shoot   : true 表示请求发射，最终仍受 IO 层 allow_fire 和有效性门控；
//   - yaw     : 世界/IMU 参考系下的绝对偏航角，单位 rad；
//   - pitch   : 世界/IMU 参考系下的绝对俯仰角，单位 rad。
// 验收：仿真器完成静止靶、平移靶任务。
Command lesson05_aiming(const Target& target, TimePoint timestamp, double bullet_speed) {
  if (!target.position.allFinite() || !target.velocity.allFinite() ||
      !std::isfinite(bullet_speed) || bullet_speed <= 0.0) {
    return Command{};
  }

  const double processing_delay =
      std::clamp(std::chrono::duration<double>(Clock::now() - timestamp).count(),
                 0.0, kMaxProcessingDelaySeconds);
  const double fixed_delay =
      processing_delay + kSimulationFireDelaySeconds;

  double flight_time = 0.0;
  Eigen::Vector3d predicted_position = target.position;
  std::optional<BallisticSolution> solution;

  for (int iteration = 0; iteration < kMaxIterations; ++iteration) {
    predicted_position =
        target.position + target.velocity * (fixed_delay + flight_time);

    const double horizontal_distance =
        std::hypot(predicted_position.x(), predicted_position.y());
    solution = solveBallistic(bullet_speed, horizontal_distance,
                              predicted_position.z());
    if (!solution) return Command{};

    if (std::abs(solution->flight_time - flight_time) <
        kConvergenceSeconds) {
      flight_time = solution->flight_time;
      predicted_position =
          target.position +
          target.velocity * (fixed_delay + flight_time);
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

  // 当前训练靶与观察者近似等高；PnP高度会偶发跳变，限制其进入弹道解算。
  predicted_position.z() =
      std::clamp(predicted_position.z(), -kMaxAimHeightM, kMaxAimHeightM);
  solution = solveBallistic(bullet_speed, horizontal_distance,
                            predicted_position.z());
  if (!solution) return Command{};

  const double yaw =
      normalizeAngle(std::atan2(predicted_position.y(),
                                predicted_position.x()));
  // 仿真器固定安装零位为25°，加上相对水平面的弹道仰角。
  const double pitch = kMountPitchRad + solution->pitch_above_horizontal;
  if (!std::isfinite(yaw) || !std::isfinite(pitch) ||
      std::abs(pitch) > kMaxPitchRad) {
    return Command{};
  }

  Command command;
  command.control = true;
  command.shoot = true;
  command.yaw = yaw;
  command.pitch = pitch;
  command.target_distance = horizontal_distance;
  return command;
}
}  // namespace training
