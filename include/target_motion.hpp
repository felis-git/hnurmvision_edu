#pragma once

#include "types.hpp"

#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <optional>

namespace training {

constexpr double kArmorOrbitRadiusM = 0.210;

inline double wrapAngleRad(double angle) {
  while (angle > kPi) angle -= 2.0 * kPi;
  while (angle < -kPi) angle += 2.0 * kPi;
  return angle;
}

inline Eigen::Vector3d predictRelativeStaticPosition(
    const Eigen::Vector3d& relative_position,
    const Eigen::Vector3d& self_velocity_world, double dt) {
  if (!relative_position.allFinite() || !self_velocity_world.allFinite() ||
      !std::isfinite(dt) || dt < 0.0) {
    return relative_position;
  }
  return relative_position - self_velocity_world * dt;
}

inline Eigen::Vector3d predictRelativeLinearPosition(
    const Eigen::Vector3d& relative_position,
    const Eigen::Vector3d& relative_velocity, double dt) {
  if (!relative_position.allFinite() || !relative_velocity.allFinite() ||
      !std::isfinite(dt) || dt < 0.0) {
    return relative_position;
  }
  return relative_position + relative_velocity * dt;
}

inline std::optional<Eigen::Vector3d> predictOrbitingArmorPosition(
    const Eigen::Vector3d& armor_position,
    const Eigen::Vector3d& rotation_center, double yaw_rate, double dt) {
  if (!armor_position.allFinite() || !rotation_center.allFinite() ||
      !std::isfinite(yaw_rate) || !std::isfinite(dt) || dt < 0.0) {
    return std::nullopt;
  }
  const Eigen::Vector3d offset = armor_position - rotation_center;
  const double radius = std::hypot(offset.x(), offset.y());
  if (!std::isfinite(radius) || radius < 0.05 || radius > 0.35) {
    return std::nullopt;
  }
  if (std::abs(yaw_rate) < 1e-5) {
    return rotation_center +
           Eigen::Vector3d(offset.x(), offset.y(), 0.0).normalized() *
               kArmorOrbitRadiusM +
           Eigen::Vector3d(0.0, 0.0, offset.z());
  }
  const double angle = yaw_rate * dt;
  const double cosine = std::cos(angle);
  const double sine = std::sin(angle);
  const Eigen::Vector3d rotated_offset(
      kArmorOrbitRadiusM *
          (cosine * offset.x() - sine * offset.y()) / radius,
      kArmorOrbitRadiusM *
          (sine * offset.x() + cosine * offset.y()) / radius,
      offset.z());
  return rotation_center + rotated_offset;
}

}  // namespace training
