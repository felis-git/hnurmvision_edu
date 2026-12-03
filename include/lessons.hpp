#pragma once
#include "types.hpp"
#include "tracking_state.hpp"
#include <optional>
#include <vector>

namespace training {
std::vector<Armor> lesson03_detection(
    const cv::Mat& image,
    DetectionDiagnostics* diagnostics = nullptr,
    const DetectionHints& hints = {});
std::optional<Target> lesson04_tracking(const std::vector<Armor>& armors,
    TimePoint timestamp, const Eigen::Quaterniond& imu_q,
    const Eigen::Vector3d& self_velocity,
    const CameraCalibration& calibration, TrackingState& state,
    DetectionDiagnostics* detection_diagnostics = nullptr);
void lesson04_draw(cv::Mat& image, const std::vector<Armor>& armors,
    const std::optional<Target>& target, const Eigen::Quaterniond& imu_q,
    const CameraCalibration& calibration, const TrackingState& state);
Command lesson05_aiming(const Target& target, TimePoint timestamp,
    double bullet_speed, const Eigen::Vector3d& self_velocity,
    const Eigen::Vector3d& muzzle_position_imu);
}  // namespace training
