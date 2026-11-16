#pragma once
#include "types.hpp"
#include "tracking_state.hpp"
#include <optional>
#include <vector>

namespace training {
std::vector<Armor> lesson03_detection(const cv::Mat& image);
std::optional<Target> lesson04_tracking(const std::vector<Armor>& armors,
    TimePoint timestamp, const Eigen::Quaterniond& imu_q, const CameraCalibration& calibration, TrackingState& state);
std::optional<double> lesson04_ground_truth_error(
    const Target& target, const Eigen::Quaterniond& imu_q);
void lesson04_draw(cv::Mat& image, const std::vector<Armor>& armors,
    const std::optional<Target>& target, const Eigen::Quaterniond& imu_q,
    const CameraCalibration& calibration, const TrackingState& state);
Command lesson05_aiming(const Target& target, TimePoint timestamp, double bullet_speed);
}  // namespace training
