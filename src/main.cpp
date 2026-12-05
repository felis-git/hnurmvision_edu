#include "io_context.hpp"
#include "lessons.hpp"

#include <opencv2/highgui.hpp>

#include <chrono>
#include <csignal>

namespace {
volatile std::sig_atomic_t interrupted = 0;
constexpr double kDuplicateFireHoldMs = 30.0;
constexpr double kDuplicateCommandHoldMs = 150.0;
constexpr double kStaticDuplicateCommandHoldMs = 200.0;

void on_signal(int) { interrupted = 1; }

double elapsedMs(training::TimePoint start, training::TimePoint end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}
}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  const auto config =
      training::load_config(argc > 1 ? argv[1] : "configs/simulation.yaml");
  const auto calibration = training::load_calibration(config);
  training::io::IoContext devices{config};
  training::TrackingState tracking;
  training::Command last_input_command;
  training::TimePoint last_input_command_time{};
  bool has_last_input_command = false;
  unsigned detection_cycle = 0;
  unsigned local_detection_miss_streak = 0;
  devices.open();

  while (!interrupted) {
    auto input = devices.read();
    training::Command command{};
    if (input) {
      training::DetectionDiagnostics detection_diagnostics;
      training::DetectionHints detection_hints;
      if (tracking.local_detection_roi.width > 1 &&
          tracking.local_detection_roi.height > 1) {
        detection_hints.local_roi = tracking.local_detection_roi;
      }
      const bool local_detection_requested =
          detection_hints.local_roi.has_value();
      const bool mature_rotation_miss =
          tracking.rotation_stage == training::RotationStage::kMature &&
          tracking.missed_frames >= 2;
      detection_hints.run_global_strict =
          !local_detection_requested || detection_cycle % 5 == 0 ||
          mature_rotation_miss;
      detection_hints.fallback_global_on_local_miss =
          local_detection_requested &&
          (local_detection_miss_streak >= 1 ||
           (tracking.rotation_stage == training::RotationStage::kMature &&
            tracking.missed_frames >= 1));
      ++detection_cycle;
      const auto armors = training::lesson03_detection(
          input->image, &detection_diagnostics, detection_hints);
      if (local_detection_requested &&
          detection_diagnostics.local_detection_ran) {
        if (detection_diagnostics.local_armors == 0) {
          ++local_detection_miss_streak;
        } else {
          local_detection_miss_streak = 0;
        }
      } else {
        local_detection_miss_streak = 0;
      }
      const auto target = training::lesson04_tracking(
          armors, input->timestamp, input->imu_q, input->self_velocity,
          calibration, tracking, &detection_diagnostics);
      if (devices.config.display) {
        training::lesson04_draw(input->image, armors, target, input->imu_q,
                                calibration, tracking);
      }
      if (target) {
        const Eigen::Vector3d muzzle_position_imu =
            input->imu_q.normalized() * calibration.muzzle_to_gimbal;
        command = training::lesson05_aiming(
            *target, input->timestamp, input->bullet_speed,
            input->self_velocity, muzzle_position_imu);
      }
      last_input_command = command;
      last_input_command_time = training::Clock::now();
      has_last_input_command = true;
    } else if (has_last_input_command &&
               (devices.last_read_status() ==
                    training::io::ReadStatus::kDuplicateFrame ||
                (last_input_command.motion_mode ==
                     training::TargetMotionMode::kStatic &&
                 devices.last_read_status() !=
                     training::io::ReadStatus::kInvalidEncoding))) {
      command = last_input_command;
      const double duplicate_hold_ms =
          elapsedMs(last_input_command_time, training::Clock::now());
      command.pose_age_ms += duplicate_hold_ms;
      const bool static_hold =
          last_input_command.motion_mode ==
          training::TargetMotionMode::kStatic;
      const double command_hold_ms =
          static_hold ? kStaticDuplicateCommandHoldMs
                      : kDuplicateCommandHoldMs;
      if (duplicate_hold_ms > command_hold_ms) {
        command = training::Command{};
      } else if (command.pose_age_ms > kDuplicateFireHoldMs) {
        command.shoot = false;
      }
    }
    if (interrupted) break;
    devices.write(command);

    if (input && devices.config.display) {
      cv::imshow("RoboMaster training", input->image);
      const int key = cv::waitKey(1);
      if (key == 27 || key == 'q') break;
    }
  }

  devices.close();
}
