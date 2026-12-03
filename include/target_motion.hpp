#pragma once

#include "types.hpp"

#include <Eigen/Core>

#include <algorithm>
#include <cmath>

namespace training {

inline double wrapAngleRad(double angle) {
  while (angle > kPi) angle -= 2.0 * kPi;
  while (angle < -kPi) angle += 2.0 * kPi;
  return angle;
}

// 水平面恒定速度、恒定转向角速度模型。角速度较小或速度不足时退化为直线。
inline Eigen::Vector3d predictTargetDisplacementWorld(
    const Eigen::Vector3d& velocity_world, double yaw_rate, double dt) {
  if (!velocity_world.allFinite() || !std::isfinite(yaw_rate) ||
      !std::isfinite(dt) || dt <= 0.0) {
    return Eigen::Vector3d::Zero();
  }

  const double speed = std::hypot(velocity_world.x(), velocity_world.y());
  if (speed < 1e-6 || std::abs(yaw_rate) < 1e-5) {
    return velocity_world * dt;
  }

  const double heading = std::atan2(velocity_world.y(), velocity_world.x());
  const double next_heading = heading + yaw_rate * dt;
  const Eigen::Vector3d horizontal_displacement(
      speed / yaw_rate *
          (std::sin(next_heading) - std::sin(heading)),
      -speed / yaw_rate *
          (std::cos(next_heading) - std::cos(heading)),
      0.0);
  Eigen::Vector3d displacement = horizontal_displacement;
  displacement.z() = velocity_world.z() * dt;
  return displacement;
}

inline Eigen::Vector3d predictRelativeTargetPosition(
    const Eigen::Vector3d& relative_position,
    const Eigen::Vector3d& target_velocity_world, double target_yaw_rate,
    const Eigen::Vector3d& self_velocity_world, double dt) {
  if (!relative_position.allFinite() ||
      !target_velocity_world.allFinite() ||
      !self_velocity_world.allFinite() || !std::isfinite(target_yaw_rate) ||
      !std::isfinite(dt) || dt <= 0.0) {
    return relative_position;
  }
  return relative_position +
         predictTargetDisplacementWorld(target_velocity_world,
                                        target_yaw_rate, dt) -
         self_velocity_world * dt;
}

}  // namespace training
