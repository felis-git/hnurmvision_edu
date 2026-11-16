#pragma once

#include "types.hpp"

#include <Eigen/Geometry>
#include <cstddef>
#include <deque>
#include <optional>

namespace training {
struct PendingTargetPrediction {
  TimePoint due{};
  Eigen::Vector3d position_imu = Eigen::Vector3d::Zero();
};

// 仅第四讲使用；由学员设计跨帧状态，其余讲不接收它。
struct TrackingState {
  bool initialized = false;
  unsigned missed_frames = 0;

  TimePoint last_timestamp{};
  Eigen::Vector3d position_imu = Eigen::Vector3d::Zero();
  Eigen::Vector3d velocity_imu = Eigen::Vector3d::Zero();

  // 保留当前帧的 PnP 和装甲板选择结果，供第四讲绘制使用。
  std::size_t selected_armor_index = 0;
  Eigen::Vector3d pnp_rvec = Eigen::Vector3d::Zero();
  Eigen::Vector3d pnp_tvec = Eigen::Vector3d::Zero();
  bool has_locked_armor_center = false;
  cv::Point2f locked_armor_center{};
  double locked_armor_area = 0.0;

  // 每个元素表示“到 due 时刻时，这个目标应到达哪里”。
  std::deque<PendingTargetPrediction> pending_predictions;
  std::optional<double> static_pnp_error_m;
  std::optional<double> prediction_error_m;
};
}  // namespace training
