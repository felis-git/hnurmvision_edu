#include "io_context.hpp"

#include <opencv2/imgproc.hpp>

#include <chrono> //时间处理
#include <cstdint>
#include <cmath>
#include <limits>
#include <thread> //图像处理

namespace training::io {
namespace {
constexpr double kDeg2Rad = 0.017453292519943295;
constexpr double kRad2Deg = 57.29577951308232;
// 云台俯仰机械限位（仿真器 gimbal_pitch_limit = 0.785 rad，约 45°）。
constexpr double kPitchLimitRad = 0.7853981633974483;
// 预计落点需要位于装甲板安全区域内。
constexpr double kArmorSafetyFactor = 0.80;
// 短时预测最多允许30ms的旧PnP参与发射。
constexpr double kMaxFirePoseAgeMs = 30.0;
// 旋转模型连续可信时，允许用最长80ms的短时预测参与发射。
constexpr double kMaxPredictedFirePoseAgeMs = 80.0;
// 反馈超过该时长视为“输入过期”，写指令时按停止处理。
constexpr auto kStaleTimeout = std::chrono::milliseconds(500);
constexpr auto kMaxSensorStampSkew = std::chrono::milliseconds(20);
constexpr auto kMaxAngularRateSampleSpan = std::chrono::milliseconds(80);
constexpr double kMaxGimbalAngularRateRadps = 20.0;
constexpr std::size_t kMaxRecvHistory = 64;

std::int64_t stampNanoseconds(const builtin_interfaces::msg::Time& stamp) {
  return static_cast<std::int64_t>(stamp.sec) * 1000000000LL +
         static_cast<std::int64_t>(stamp.nanosec);
}

// 消息里的角度制 YXZ 欧拉角 -> 姿态四元数。
// 仿真器按 YXZ 提取姿态：yaw 绕 Y、pitch 绕 X、roll 绕 Z；消息里的 pitch 已取反，故用 -p。
// 正确性在第 4 讲用“正前方靶 -> x 大、y/z≈0”实测校正。
Eigen::Quaterniond imuFromYpr(double yaw_deg, double pitch_deg, double roll_deg) {
  const Eigen::Quaterniond bevy_q =
      Eigen::AngleAxisd(yaw_deg * kDeg2Rad, Eigen::Vector3d::UnitY()) *
      Eigen::AngleAxisd(-pitch_deg * kDeg2Rad, Eigen::Vector3d::UnitX()) *
      Eigen::AngleAxisd(roll_deg * kDeg2Rad, Eigen::Vector3d::UnitZ());
  static const Eigen::Quaterniond bevy_to_ros(
      (Eigen::Matrix3d() << 0.0, 0.0, -1.0,
                            -1.0, 0.0, 0.0,
                            0.0, 1.0, 0.0)
          .finished());
  return (bevy_to_ros * bevy_q * bevy_to_ros.conjugate()).normalized();
}

double shortestAngleDistance(double a, double b) {
  return std::abs(std::remainder(a - b, 2.0 * kPi));
}

}  // namespace

void IoContext::open() {
  if (node_) return;  // 已打开

  context_ = std::make_shared<rclcpp::Context>();
  context_->init(0, nullptr);

  node_ = std::make_shared<rclcpp::Node>("training_io",
                                         rclcpp::NodeOptions().context(context_));

  rclcpp::ExecutorOptions options;
  options.context = context_;
  executor_ = std::make_shared<rclcpp::executors::SingleThreadedExecutor>(options);

  // 图像：仿真器用默认（Reliable）QoS，这里保持一致。
  image_sub_ = node_->create_subscription<sensor_msgs::msg::Image>(
      "/image_raw", rclcpp::QoS(10),
      [this](sensor_msgs::msg::Image::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        latest_image_ = msg;
      });

  // 云台反馈与指令：仿真器用 SensorDataQoS（BestEffort）。
  recv_sub_ = node_->create_subscription<hnurm_interfaces::msg::VisionRecvData>(
      "/vision_receive_data", rclcpp::SensorDataQoS(),
      [this](hnurm_interfaces::msg::VisionRecvData::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        latest_recv_ = msg;
        recv_history_.push_back({msg->header.stamp, msg});
        while (recv_history_.size() > kMaxRecvHistory) {
          recv_history_.pop_front();
        }
        last_feedback_ = Clock::now();
      });

  send_pub_ = node_->create_publisher<hnurm_interfaces::msg::VisionSendData>(
      "/vision_send_data", rclcpp::SensorDataQoS());

  executor_->add_node(node_);
}

std::optional<SensorData> IoContext::read() {
  last_read_status_ = ReadStatus::kNoInput;
  if (!node_) return std::nullopt;
  executor_->spin_some();  // 非阻塞地处理当前已就绪的回调，保证能随主循环退出

  sensor_msgs::msg::Image::SharedPtr image;
  hnurm_interfaces::msg::VisionRecvData::SharedPtr recv;
  std::int64_t matched_skew_ns = 0;
  std::optional<TimestampedRecv> rate_before;
  std::optional<TimestampedRecv> rate_after;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    // 没有输入，或图像与上次交给算法的是同一帧：不重复交付。
    if (!latest_image_ || recv_history_.empty()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      return std::nullopt;
    }
    const auto& stamp = latest_image_->header.stamp;
    if (delivered_any_ && stamp.sec == last_delivered_stamp_.sec &&
        stamp.nanosec == last_delivered_stamp_.nanosec) {
      last_read_status_ = ReadStatus::kDuplicateFrame;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      return std::nullopt;
    }

    const std::int64_t image_stamp_ns = stampNanoseconds(stamp);
    std::size_t matched_index = 0;
    std::uint64_t best_distance =
        std::numeric_limits<std::uint64_t>::max();
    for (std::size_t i = 0; i < recv_history_.size(); ++i) {
      const auto& sample = recv_history_[i];
      const std::int64_t delta =
          stampNanoseconds(sample.stamp) - image_stamp_ns;
      const std::uint64_t distance =
          delta >= 0 ? static_cast<std::uint64_t>(delta)
                     : static_cast<std::uint64_t>(-delta);
      if (distance < best_distance) {
        best_distance = distance;
        recv = sample.message;
        matched_index = i;
      }
    }
    const auto max_skew_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            kMaxSensorStampSkew)
            .count();
    if (!recv || best_distance >
                     static_cast<std::uint64_t>(max_skew_ns)) {
      last_read_status_ = ReadStatus::kTimestampMismatch;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      return std::nullopt;
    }

    const auto& matched_sample = recv_history_[matched_index];
    matched_skew_ns =
        image_stamp_ns - stampNanoseconds(matched_sample.stamp);
    if (matched_index > 0 &&
        matched_index + 1 < recv_history_.size()) {
      rate_before = recv_history_[matched_index - 1];
      rate_after = recv_history_[matched_index + 1];
    } else if (matched_index > 0) {
      rate_before = recv_history_[matched_index - 1];
      rate_after = matched_sample;
    } else if (matched_index + 1 < recv_history_.size()) {
      rate_before = matched_sample;
      rate_after = recv_history_[matched_index + 1];
    }
    last_delivered_stamp_ = stamp;
    delivered_any_ = true;
    image = latest_image_;
  }

  // 图像转 BGR，独立拥有像素内存。仿真器固定发布 rgb8。
  if (image->encoding != "rgb8" && image->encoding != "bgr8") {
    last_read_status_ = ReadStatus::kInvalidEncoding;
    return std::nullopt;
  }
  last_read_status_ = ReadStatus::kReady;
  cv::Mat src(image->height, image->width, CV_8UC3,
              const_cast<uint8_t*>(image->data.data()));
  cv::Mat bgr;
  if (image->encoding == "rgb8") {
    cv::cvtColor(src, bgr, cv::COLOR_RGB2BGR);
  } else {
    bgr = src.clone();
  }

  SensorData data;
  data.image = bgr;
  data.timestamp = to_steady(image->header.stamp);
  double image_yaw_deg = recv->yaw;
  double image_pitch_deg = recv->pitch;
  double image_roll_deg = recv->roll;
  if (rate_before && rate_after && rate_before->message &&
      rate_after->message) {
    const auto rate_span_ns =
        stampNanoseconds(rate_after->stamp) -
        stampNanoseconds(rate_before->stamp);
    const auto max_rate_span_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            kMaxAngularRateSampleSpan)
            .count();
    if (rate_span_ns > 0 && rate_span_ns <= max_rate_span_ns) {
      const double rate_span_seconds =
          static_cast<double>(rate_span_ns) / 1e9;
      const auto estimateRateDegPerSec =
          [&](auto value_of, bool wrap_degrees) {
            double difference =
                value_of(*rate_after->message) -
                value_of(*rate_before->message);
            if (wrap_degrees) {
              difference = std::remainder(difference, 360.0);
            }
            const double rate = difference / rate_span_seconds;
            const double max_rate_deg_per_sec =
                kMaxGimbalAngularRateRadps * kRad2Deg;
            return std::isfinite(rate) &&
                           std::abs(rate) <= max_rate_deg_per_sec
                       ? rate
                       : 0.0;
          };
      const double feedback_to_image_seconds =
          static_cast<double>(matched_skew_ns) / 1e9;
      const double yaw_rate = estimateRateDegPerSec(
          [](const auto& message) { return message.yaw; }, true);
      const double pitch_rate = estimateRateDegPerSec(
          [](const auto& message) { return message.pitch; }, false);
      const double roll_rate = estimateRateDegPerSec(
          [](const auto& message) { return message.roll; }, false);
      image_yaw_deg += yaw_rate * feedback_to_image_seconds;
      image_pitch_deg += pitch_rate * feedback_to_image_seconds;
      image_roll_deg += roll_rate * feedback_to_image_seconds;
    }
  }
  data.imu_q =
      imuFromYpr(image_yaw_deg, image_pitch_deg, image_roll_deg);
  data.bullet_speed = static_cast<double>(recv->bullet_speed.data);
  data.self_velocity = Eigen::Vector3d(
      static_cast<double>(recv->vel_x),
      static_cast<double>(recv->vel_y), 0.0);
  data.self_yaw_rate = static_cast<double>(recv->vel_yaw);
  data.sensor_skew_ms =
      static_cast<double>(matched_skew_ns) / 1000000.0;

  return data;
}

void IoContext::write(const Command& command) {
  if (!node_ || !send_pub_) return;

  bool feedback_ok = false;
  bool auto_aim = false;
  double feedback_yaw = 0.0;
  double feedback_pitch = 0.0;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    feedback_ok = latest_recv_ != nullptr;
    if (feedback_ok) {
      auto_aim = (latest_recv_->work_mode.data == 0);  // 0 = AUTO_AIM
      feedback_yaw = latest_recv_->yaw * kDeg2Rad;
      feedback_pitch = latest_recv_->pitch * kDeg2Rad;
    }
  }
  const TimePoint now = Clock::now();
  const bool stale = (now - last_feedback_ > kStaleTimeout);
  const bool finite =
      std::isfinite(command.yaw) && std::isfinite(command.pitch) &&
      std::isfinite(command.target_distance) &&
      std::isfinite(command.armor_half_width) &&
      std::isfinite(command.armor_half_height) &&
      std::isfinite(command.pose_age_ms);
  const bool pitch_ok = std::abs(command.pitch) <= kPitchLimitRad;
  const bool distance_ok = command.target_distance > 0.0;
  const bool armor_ok =
      command.armor_half_width > 0.0 && command.armor_half_height > 0.0;

  const double yaw_error =
      feedback_ok ? shortestAngleDistance(feedback_yaw, command.yaw) : 0.0;
  const double pitch_error =
      feedback_ok ? std::abs(feedback_pitch - command.pitch) : 0.0;
  const double yaw_limit =
      distance_ok
          ? std::atan(command.armor_half_width * kArmorSafetyFactor /
                      command.target_distance)
          : 0.0;
  const double pitch_limit =
      distance_ok
          ? std::atan(command.armor_half_height * kArmorSafetyFactor /
                      command.target_distance)
          : 0.0;
  const char* stop_reason = nullptr;
  if (!command.control) stop_reason = "no_control";
  else if (!feedback_ok) stop_reason = "no_feedback";
  else if (!auto_aim) stop_reason = "manual_mode";
  else if (stale) stop_reason = "feedback_stale";
  else if (!finite) stop_reason = "invalid_command";
  else if (!pitch_ok) stop_reason = "pitch_limit";
  else if (!distance_ok) stop_reason = "invalid_distance";
  else if (!armor_ok) stop_reason = "invalid_armor_size";
  if (stop_reason) {
    publish_stop();
    return;
  }

  const bool yaw_ready = yaw_error <= yaw_limit;
  const bool pitch_ready = pitch_error <= pitch_limit;

  hnurm_interfaces::msg::VisionSendData msg;
  const auto command_stamp = node_->get_clock()->now();
  msg.header.stamp = command_stamp;
  msg.header.frame_id = "gimbal_link";
  // 绝对角 rad -> 消息 deg。仿真器订阅端会自行转换 Bevy 的俯仰方向。
  msg.yaw = static_cast<float>(command.yaw * kRad2Deg);
  msg.pitch = static_cast<float>(command.pitch * kRad2Deg);
  msg.target_distance = static_cast<float>(command.target_distance);
  msg.target_state.data = 1;  // CONVERGING：控制但不发射
  const bool pose_ready =
      command.pose_age_ms >= 0.0 &&
      command.pose_age_ms <=
          (command.predicted_fire_valid
               ? kMaxPredictedFirePoseAgeMs
               : kMaxFirePoseAgeMs);
  if (command.shoot && config.allow_fire && pose_ready &&
      yaw_ready && pitch_ready) {
    msg.target_state.data = 2;  // FIRE：控制并发射
  }

  send_pub_->publish(msg);
}

void IoContext::close() {
  if (!node_) return;
  publish_stop();  // 退出前发送停止指令
  if (executor_) executor_->remove_node(node_);
  context_->shutdown("close");  // 结束回调处理
  node_.reset();
  executor_.reset();
  image_sub_.reset();
  recv_sub_.reset();
  send_pub_.reset();
  context_.reset();
}

void IoContext::publish_stop() {
  if (!node_ || !send_pub_) return;
  hnurm_interfaces::msg::VisionSendData msg;
  msg.header.stamp = node_->get_clock()->now();
  msg.header.frame_id = "gimbal_link";
  msg.target_state.data = 0;   // LOST_TARGET：不控制
  msg.target_type.data = 0;    // NONE
  msg.target_distance = 0.0f;  // 讲义：停止时填 0
  send_pub_->publish(msg);
}

TimePoint IoContext::to_steady(const builtin_interfaces::msg::Time& stamp) const {
  // 把 ROS 系统时间戳映射到程序使用的 steady_clock：二者同速率，仅纪元不同。
  const auto now_steady = Clock::now();
  const auto now_ros = node_->get_clock()->now();  // RCL_SYSTEM_TIME
  const auto latency_ns = (now_ros - rclcpp::Time(stamp)).nanoseconds();
  return now_steady - std::chrono::nanoseconds(latency_ns > 0 ? latency_ns : 0);
}
}  // namespace training::io
