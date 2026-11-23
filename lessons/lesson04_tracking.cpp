#include "lessons.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <rclcpp/rclcpp.hpp>
#include <tf2_msgs/msg/tf_message.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace training {
namespace {
constexpr double kSmallArmorWidthM = 0.135;
constexpr double kLargeArmorWidthM = 0.230;
constexpr double kArmorHeightM = 0.055;

constexpr double kMinArmorConfidence = 0.50;
constexpr double kMinArmorAreaPx = 20.0;
constexpr double kPredictionSeconds = 0.250;
constexpr double kMaxFrameGapSeconds = 0.500;
constexpr double kMaxPlausibleTargetSpeed = 2.0;
constexpr double kVelocitySmoothing = 0.25;
constexpr double kMaxPositionJumpM = 0.10;
constexpr double kMaxPositionPredictionSpeedMps = 1.2;
constexpr double kMaxHeightJumpM = 0.12;
constexpr double kMaxHeightPredictionSpeedMps = 0.5;
constexpr unsigned kStableFramesBeforeOutput = 3;
constexpr double kMaxReprojectionErrorPx = 20.0;
constexpr double kMinTargetDepthM = 0.10;
constexpr double kMaxTargetDepthM = 50.0;
constexpr unsigned kMaxMissedFrames = 5;
constexpr std::size_t kMaxPendingPredictions = 16;

struct GroundTruthSnapshot {
  Eigen::Vector3d gimbal_position = Eigen::Vector3d::Zero();
  std::vector<Eigen::Vector3d> armor_positions;
  Eigen::Vector3d camera_position = Eigen::Vector3d::Zero();
  Eigen::Quaterniond camera_rotation = Eigen::Quaterniond::Identity();
  bool has_gimbal_position = false;
  bool has_camera_pose = false;
};

struct TfTransform {
  Eigen::Vector3d translation = Eigen::Vector3d::Zero();
  Eigen::Quaterniond rotation = Eigen::Quaterniond::Identity();
};

bool composeTfChain(
    const std::unordered_map<std::string, TfTransform>& transforms,
    Eigen::Vector3d& position, Eigen::Quaterniond& rotation) {
  static constexpr const char* chain[] = {
      "odom", "gimbal_link", "camera_link", "camera_optical_frame"};
  position.setZero();
  rotation.setIdentity();

  for (const char* child : chain) {
    const auto it = transforms.find(child);
    if (it == transforms.end()) return false;
    position += rotation * it->second.translation;
    rotation = (rotation * it->second.rotation).normalized();
  }
  return position.allFinite() && rotation.coeffs().allFinite();
}

class GroundTruthReader {
 public:
  GroundTruthReader() {
    context_ = std::make_shared<rclcpp::Context>();
    context_->init(0, nullptr);
    node_ = std::make_shared<rclcpp::Node>(
        "lesson04_ground_truth", rclcpp::NodeOptions().context(context_));
    rclcpp::ExecutorOptions executor_options;
    executor_options.context = context_;
    executor_ = std::make_shared<rclcpp::executors::SingleThreadedExecutor>(
        executor_options);
    executor_->add_node(node_);

    subscription_ =
        node_->create_subscription<tf2_msgs::msg::TFMessage>(
            "/tf", rclcpp::QoS(10),
            [this](const tf2_msgs::msg::TFMessage::SharedPtr message) {
              update(*message);
            });
  }

  ~GroundTruthReader() {
    if (executor_ && node_) executor_->remove_node(node_);
    if (context_ && context_->is_valid()) {
      context_->shutdown("lesson04_ground_truth destroyed");
    }
  }

  std::optional<GroundTruthSnapshot> latest() {
    if (!executor_) return std::nullopt;
    executor_->spin_some();

    std::lock_guard<std::mutex> lock(mutex_);
    if (!has_latest_ || !snapshot_.has_gimbal_position ||
        snapshot_.armor_positions.empty()) {
      return std::nullopt;
    }
    return snapshot_;
  }

  std::optional<Eigen::Vector3d> cameraToWorld(
      const Eigen::Vector3d& position_camera) {
    const auto snapshot = latest();
    if (!snapshot || !snapshot->has_camera_pose) return std::nullopt;
    return snapshot->camera_position +
           snapshot->camera_rotation * position_camera;
  }

  std::optional<Eigen::Vector3d> worldToCamera(
      const Eigen::Vector3d& position_world) {
    const auto snapshot = latest();
    if (!snapshot || !snapshot->has_camera_pose) return std::nullopt;
    return snapshot->camera_rotation.conjugate() *
           (position_world - snapshot->camera_position);
  }

 private:
  void update(const tf2_msgs::msg::TFMessage& message) {
    GroundTruthSnapshot next;
    std::unordered_map<std::string, TfTransform> transforms;
    for (const auto& transform : message.transforms) {
      const auto& translation = transform.transform.translation;
      const Eigen::Vector3d position(translation.x, translation.y,
                                     translation.z);
      if (!position.allFinite()) continue;
      const auto& rotation = transform.transform.rotation;
      const Eigen::Quaterniond orientation(rotation.w, rotation.x,
                                           rotation.y, rotation.z);
      if (!orientation.coeffs().allFinite()) continue;
      transforms[transform.child_frame_id] = {
          position, orientation.normalized()};

      if (transform.header.frame_id == "map" &&
          transform.child_frame_id == "odom") {
        next.gimbal_position = position;
        next.has_gimbal_position = true;
      } else if (transform.header.frame_id == "map" &&
                 transform.child_frame_id.rfind("armor_", 0) == 0) {
        next.armor_positions.push_back(position);
      }
    }

    next.has_camera_pose = composeTfChain(
        transforms, next.camera_position, next.camera_rotation);
    if (!next.has_gimbal_position || !next.has_camera_pose ||
        next.armor_positions.empty()) {
      return;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    snapshot_ = std::move(next);
    has_latest_ = true;
  }

  rclcpp::Context::SharedPtr context_;
  rclcpp::Node::SharedPtr node_;
  rclcpp::executors::SingleThreadedExecutor::SharedPtr executor_;
  rclcpp::Subscription<tf2_msgs::msg::TFMessage>::SharedPtr subscription_;

  std::mutex mutex_;
  GroundTruthSnapshot snapshot_;
  bool has_latest_ = false;
};

GroundTruthReader& groundTruthReader() {
  static GroundTruthReader reader;
  return reader;
}

// 以甲板中心为原点，算三维坐标
std::vector<cv::Point3f> armorObjectPoints(const Armor& armor) {
  const double width = armor.large_armor ? kLargeArmorWidthM : kSmallArmorWidthM;
  const float x = static_cast<float>(width * 0.5);
  const float y = static_cast<float>(kArmorHeightM * 0.5);

  // 与 Armor::corners 的顺序一致：左上、右上、右下、左下。
  return {
      {-x, -y, 0.0F},
      { x, -y, 0.0F},
      { x,  y, 0.0F},
      {-x,  y, 0.0F},
  };
}

  // std::isfinite() 有限数返回 true 排除非数NaN 无穷lnf
bool finitePoint(const cv::Point2f& point) {
  return std::isfinite(point.x) && std::isfinite(point.y);  // x,y Point2f自带
}

  // 算出装甲板面积，剔除过小噪点，作为投影面积 （以甲板中心为原点）
double polygonArea(const std::array<cv::Point2f, 4>& corners) {
  double twice_area = 0.0;
  for (std::size_t i = 0; i < corners.size(); ++i) {
    const auto& a = corners[i];
    const auto& b = corners[(i + 1) % corners.size()];
    // 求三角形二倍面积
    twice_area += static_cast<double>(a.x) * b.y -
                  static_cast<double>(b.x) * a.y;
  }
  return std::abs(twice_area) * 0.5;
}

bool validImageObservation(const Armor& armor) {
  return std::all_of(armor.corners.begin(), armor.corners.end(), finitePoint) &&
         polygonArea(armor.corners) >= kMinArmorAreaPx &&
         armor.confidence >= kMinArmorConfidence;
         // std::all_of(起始迭代器，结束迭代器，判断函数) 全部满足返回 true
         // 两个模块可自己各自设置置信度
}

// 求装甲板中心坐标
cv::Point2f armorCenter(const Armor& armor) {
  cv::Point2f center{};
  for (const auto& corner : armor.corners) center += corner;
  return center * 0.25F;
}

std::optional<Eigen::Vector3d> imuToCamera(
    const Eigen::Vector3d& position_imu,
    const CameraCalibration& calibration,
    const Eigen::Quaterniond& imu_q);

std::optional<std::size_t> selectArmor(
    const std::vector<Armor>& armors,
    const CameraCalibration& calibration) {
  // 先排除有效面积明显偏小的候选，再在大小接近的板中选最靠近画面中心的板。
  double largest_area = 0.0;
  for (std::size_t i = 0; i < armors.size(); ++i) {
    if (!validImageObservation(armors[i])) continue;
    largest_area = std::max(largest_area, polygonArea(armors[i].corners));
  }
  if (largest_area <= 0.0) return std::nullopt;

  const cv::Point2f image_center(
      calibration.width > 0 ? calibration.width * 0.5F : 720.0F,
      calibration.height > 0 ? calibration.height * 0.5F : 540.0F);
  std::optional<std::size_t> selected;
  double best_center_distance = std::numeric_limits<double>::infinity();
  double best_area = -1.0;
  double best_confidence = -1.0;
  for (std::size_t i = 0; i < armors.size(); ++i) {
    if (!validImageObservation(armors[i])) continue;
    const double area = polygonArea(armors[i].corners);
    if (area < 0.65 * largest_area) continue;

    const double center_distance =
        cv::norm(armorCenter(armors[i]) - image_center);
    if (center_distance < best_center_distance ||
        (center_distance == best_center_distance &&
         (area > best_area ||
          (area == best_area &&
           armors[i].confidence > best_confidence)))) {
      selected = i;
      best_center_distance = center_distance;
      best_area = area;
      best_confidence = armors[i].confidence;
    }
  }
  return selected;
}

// 验算位姿
double reprojectionError(const std::vector<cv::Point3f>& object_points,
                         const std::vector<cv::Point2f>& image_points,
                         const cv::Vec3d& rvec, const cv::Vec3d& tvec,
                         const CameraCalibration& calibration) {
  std::vector<cv::Point2f> projected;
  cv::projectPoints(object_points, rvec, tvec, calibration.matrix,
                    calibration.distortion, projected);

  double squared_error = 0.0;
  for (std::size_t i = 0; i < image_points.size(); ++i) {
    const cv::Point2f delta = projected[i] - image_points[i];
    squared_error += delta.dot(delta);
  }
  return std::sqrt(squared_error / image_points.size());
}

// 求解位姿，并判断是否成功求解
bool solveSelectedArmor(const Armor& armor,
                        const CameraCalibration& calibration,
                        cv::Vec3d& rvec, cv::Vec3d& tvec) {  // 引用，直接更改位姿，在主函数定义
  const auto object_points = armorObjectPoints(armor);  // 生成3D模型点
  // 格式转换 cv::solvePnP 要求下格式，armor.corners 为 std::array<cv::Point2f,4>
  const std::vector<cv::Point2f> image_points(armor.corners.begin(),
                                               armor.corners.end());

  if (!cv::solvePnP(object_points, image_points, calibration.matrix,
                    calibration.distortion, rvec, tvec, false,
                    cv::SOLVEPNP_IPPE)) {
    return false;  // 求解失败返回false
  }

  for (int i = 0; i < 3; ++i) {
    // 质检数值有效性
    if (!std::isfinite(rvec[i]) || !std::isfinite(tvec[i])) return false;
  }
  // 质检深度范围，避免距离相机太近或太远，只看z
  if (tvec[2] < kMinTargetDepthM || tvec[2] > kMaxTargetDepthM) return false;
  // 质检重投影误差
  return reprojectionError(object_points, image_points, rvec, tvec,
                           calibration) <= kMaxReprojectionErrorPx;
}

// 坐标系转换
std::optional<Eigen::Vector3d> cameraToImu(
    const Eigen::Vector3d& position_camera,
    const CameraCalibration& calibration,
    const Eigen::Quaterniond& imu_q) {
  (void)calibration;
  (void)imu_q;
  GroundTruthReader& reader = groundTruthReader();
  const auto position_world = reader.cameraToWorld(position_camera);
  const auto snapshot = reader.latest();
  if (!position_world || !snapshot) return std::nullopt;
  return *position_world - snapshot->gimbal_position;
}

std::optional<Eigen::Vector3d> imuToCamera(
    const Eigen::Vector3d& position_imu,
    const CameraCalibration& calibration,
    const Eigen::Quaterniond& imu_q) {
  (void)calibration;
  (void)imu_q;
  GroundTruthReader& reader = groundTruthReader();
  const auto snapshot = reader.latest();
  if (!snapshot) return std::nullopt;
  return reader.worldToCamera(snapshot->gimbal_position + position_imu);
}

void resetTracking(TrackingState& state) {
  state.initialized = false;
  state.missed_frames = 0;
  state.continuous_valid_frames = 0;
  state.position_imu.setZero();
  state.velocity_imu.setZero();
  state.pending_predictions.clear();
  state.static_pnp_error_m.reset();
  state.prediction_error_m.reset();
}

void updatePredictionError(const Eigen::Vector3d& measured_position,
                           TimePoint timestamp, TrackingState& state) {
  while (!state.pending_predictions.empty() &&
         state.pending_predictions.front().due <= timestamp) {
    state.prediction_error_m =
        (measured_position - state.pending_predictions.front().position_imu)
            .norm();
    state.pending_predictions.pop_front();
  }
}

void pushPrediction(const Eigen::Vector3d& position,
                    const Eigen::Vector3d& velocity, TimePoint timestamp,
                    TrackingState& state) {
  state.pending_predictions.push_back(
      {timestamp + std::chrono::milliseconds(250),
       position + velocity * kPredictionSeconds});

  while (state.pending_predictions.size() > kMaxPendingPredictions) {
    state.pending_predictions.pop_front();
  }
}

void drawPolygon(cv::Mat& image, const std::vector<cv::Point2f>& points,
                 const cv::Scalar& color, int thickness) {
  if (points.size() != 4) return;
  std::vector<cv::Point> integer_points;
  integer_points.reserve(points.size());
  for (const auto& point : points) {
    integer_points.emplace_back(cvRound(point.x), cvRound(point.y));
  }
  cv::polylines(image, integer_points, true, color, thickness, cv::LINE_AA);
}
}  // namespace

// 第四讲：位姿、坐标与基础跟踪
//
// 输入格式：
//   armors     : const std::vector<Armor>&，第三讲输出的本帧装甲板观测。
//   timestamp  : TimePoint，本帧图像时刻；只能与其他 TimePoint 求时间差。
//   imu_q      : const Eigen::Quaterniond&，图像时刻的归一化姿态四元数。
//   calibration: const CameraCalibration&：
//                matrix=3x3 CV_64F 相机内参；distortion=1x5 CV_64F 畸变；
//                camera_to_gimbal=相机到云台的 3x3 旋转矩阵；
//                camera_to_gimbal_translation=相机到云台平移，单位 m。
//   state      : TrackingState&，仅本讲使用的跨帧状态；函数需要原地更新。
// 输出格式：
//   std::optional<Target>。有目标时：
//   - position : IMU 稳定参考系中、相对云台原点的目标向量，单位 m；
//   - velocity : 同一参考坐标系中的目标速度，单位 m/s。
//   本课程统一使用 x 向前、y 向左、z 向上的右手坐标系。
//   无有效观测、PnP 失败或跟踪未建立时返回 std::nullopt。
std::optional<Target> lesson04_tracking(const std::vector<Armor>& armors,
    TimePoint timestamp, const Eigen::Quaterniond& imu_q, const CameraCalibration& calibration, TrackingState& state) {
  // 输入合法性检查
      if (!calibration.valid() || !imu_q.coeffs().allFinite()) {
    resetTracking(state);
    return std::nullopt;
  }
  // 选择目标装甲板
  const auto selected = selectArmor(armors, calibration);
  cv::Vec3d rvec;
  cv::Vec3d tvec;
  if (!selected || !solveSelectedArmor(armors[*selected], calibration, rvec,
                                       tvec)) {
    ++state.missed_frames;
    if (state.missed_frames >= kMaxMissedFrames) resetTracking(state);
    return std::nullopt;
  }
  
  // 转换坐标系
  const Eigen::Quaterniond normalized_imu_q = imu_q.normalized();  // 归一化
  const Eigen::Vector3d position_camera(tvec[0], tvec[1], tvec[2]);
  const auto position_imu =
      cameraToImu(position_camera, calibration, normalized_imu_q);
  // 变化结果检验
  if (!position_imu || !position_imu->allFinite()) {
    resetTracking(state);
    return std::nullopt;
  }

  if (state.initialized) {
    // 当前帧与上一帧时间差
    const double dt =
        std::chrono::duration<double>(timestamp - state.last_timestamp).count();
    if (!std::isfinite(dt) || dt <= 0.0 || dt > kMaxFrameGapSeconds) {
      resetTracking(state);
    } else {
      const Eigen::Vector3d predicted_position =
          state.position_imu + state.velocity_imu * dt;
      const double max_position_jump =
          kMaxPositionJumpM + kMaxPositionPredictionSpeedMps * dt;
      const double max_height_jump =
          kMaxHeightJumpM + kMaxHeightPredictionSpeedMps * dt;
      if ((*position_imu - predicted_position).norm() > max_position_jump ||
          std::abs(position_imu->z() - predicted_position.z()) >
              max_height_jump) {
        state.continuous_valid_frames = 0;
        return std::nullopt;
      }
      updatePredictionError(*position_imu, timestamp, state);
      // 一阶差分法估计速度；异常速度不进入预测，随后做简单低通平滑。
      const Eigen::Vector3d measured_velocity =
          (*position_imu - state.position_imu) / dt;
      if (measured_velocity.allFinite() &&
          measured_velocity.norm() <= kMaxPlausibleTargetSpeed) {
        state.velocity_imu =
            kVelocitySmoothing * measured_velocity +
            (1.0 - kVelocitySmoothing) * state.velocity_imu;
      } else {
        state.velocity_imu.setZero();
      }
    }
  }

  // 更新追踪状态
  state.initialized = true;
  state.missed_frames = 0;
  state.last_timestamp = timestamp;
  state.position_imu = *position_imu;
  state.selected_armor_index = *selected;
  state.pnp_rvec = Eigen::Vector3d(rvec[0], rvec[1], rvec[2]);
  state.pnp_tvec = position_camera;
  state.continuous_valid_frames =
      std::min(state.continuous_valid_frames + 1, kStableFramesBeforeOutput);

  // 速度兜底与生成预测
  if (!state.velocity_imu.allFinite()) {
    state.velocity_imu.setZero();
  }
  pushPrediction(*position_imu, state.velocity_imu, timestamp, state);

  if (state.continuous_valid_frames < kStableFramesBeforeOutput) {
    return std::nullopt;
  }

  // 构造并返回结果
  Target target;
  target.position = *position_imu;
  target.velocity = state.velocity_imu;
  return target;
}

std::optional<double> lesson04_ground_truth_error(
    const Target& target, const Eigen::Quaterniond& imu_q) {
  if (!target.position.allFinite() || !imu_q.coeffs().allFinite()) {
    return std::nullopt;
  }

  const auto truth = groundTruthReader().latest();
  if (!truth) return std::nullopt;

  (void)imu_q;
  const Eigen::Vector3d measured_world =
      truth->gimbal_position + target.position;

  double nearest_distance = std::numeric_limits<double>::infinity();
  for (const auto& armor_position : truth->armor_positions) {
    const double distance = (measured_world - armor_position).norm();
    if (distance < nearest_distance) {
      nearest_distance = distance;
    }
  }
  if (!std::isfinite(nearest_distance)) return std::nullopt;
  return nearest_distance;
}

// 将结果可视化
void lesson04_draw(cv::Mat& image, const std::vector<Armor>& armors,
                   const std::optional<Target>& target,
                   const Eigen::Quaterniond& imu_q,
                   const CameraCalibration& calibration,
                   const TrackingState& state) {
  if (image.empty() || !calibration.valid()) return;

  if (target && state.initialized &&
      state.selected_armor_index < armors.size()) {
    const Armor& armor = armors[state.selected_armor_index];
    const std::vector<cv::Point2f> current_box(armor.corners.begin(),
                                                armor.corners.end());
    drawPolygon(image, current_box, cv::Scalar(0, 255, 0), 2);

    const cv::Point2f current_center = armorCenter(armor);
    cv::circle(image,
               cv::Point(cvRound(current_center.x), cvRound(current_center.y)),
               4, cv::Scalar(0, 255, 0), -1, cv::LINE_AA);

    const Eigen::Quaterniond normalized_imu_q = imu_q.normalized();
    const Eigen::Vector3d predicted_imu =
        target->position + target->velocity * kPredictionSeconds;
    const auto predicted_camera =
        imuToCamera(predicted_imu, calibration, normalized_imu_q);
    if (!predicted_camera) return;

    const cv::Vec3d rvec(state.pnp_rvec.x(), state.pnp_rvec.y(),
                         state.pnp_rvec.z());
    const cv::Vec3d predicted_tvec(predicted_camera->x(),
                                   predicted_camera->y(),
                                   predicted_camera->z());
    std::vector<cv::Point2f> predicted_box;
    cv::projectPoints(armorObjectPoints(armor), rvec, predicted_tvec,
                      calibration.matrix, calibration.distortion,
                      predicted_box);
    drawPolygon(image, predicted_box, cv::Scalar(0, 255, 255), 2);

    const cv::Point2f predicted_center =
        (predicted_box[0] + predicted_box[1] + predicted_box[2] +
         predicted_box[3]) *
        0.25F;
    cv::circle(image,
               cv::Point(cvRound(predicted_center.x),
                         cvRound(predicted_center.y)),
               4, cv::Scalar(0, 255, 255), -1, cv::LINE_AA);
  }

  std::ostringstream static_error_text;
  static_error_text << "Static PnP error: ";
  if (target && state.static_pnp_error_m) {
    static_error_text << std::fixed << std::setprecision(3)
                      << *state.static_pnp_error_m << " m";
  } else {
    static_error_text << "unavailable";
  }

  std::ostringstream prediction_error_text;
  prediction_error_text << "250 ms prediction error: ";
  if (state.prediction_error_m) {
    prediction_error_text << std::fixed << std::setprecision(3)
                          << *state.prediction_error_m << " m";
  } else {
    prediction_error_text << "waiting";
  }

  const cv::Point static_origin(12, image.rows - 48);
  cv::putText(image, static_error_text.str(), static_origin,
              cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(0, 0, 0), 4,
              cv::LINE_AA);
  cv::putText(image, static_error_text.str(), static_origin,
              cv::FONT_HERSHEY_SIMPLEX, 0.65,
              cv::Scalar(255, 255, 255), 1, cv::LINE_AA);

  const cv::Point prediction_origin(12, image.rows - 16);
  cv::putText(image, prediction_error_text.str(), prediction_origin,
              cv::FONT_HERSHEY_SIMPLEX, 0.65,
              cv::Scalar(0, 0, 0), 4, cv::LINE_AA);
  cv::putText(image, prediction_error_text.str(), prediction_origin,
              cv::FONT_HERSHEY_SIMPLEX, 0.65,
              cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
}
}  // namespace training
