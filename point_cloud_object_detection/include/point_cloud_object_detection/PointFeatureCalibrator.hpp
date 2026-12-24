// Copyright Institute for Automotive Engineering (ika), RWTH Aachen University
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace point_cloud_object_detection {

struct CalibrationConfig {
  bool enable = true;
  bool reset_on_time_jump = true;
  double percentile = 99.0;
  int64_t samples_per_cloud = 2048;
  int64_t minimum_samples = 20000;
  double startup_duration_sec = 30.0;
  bool continuous = true;
  std::string reference_frame = "map";
  std::string vehicle_frame = "base_link";
  double sample_distance_m = 5.0;
  double window_distance_m = 500.0;
  double update_distance_m = 50.0;
  double smoothing_factor = 0.2;
  double minimum_relative_change = 0.05;

  /** @throws std::invalid_argument if sampling, motion or smoothing settings are invalid. */
  void validate() const;
};

class PointFeatureCalibrator {
 public:
  struct Position {
    double x;
    double y;
  };
  using ReadFeature = std::function<float(std::size_t)>;

  /** @brief Start with empty sample buffers and validate the calibration settings. */
  explicit PointFeatureCalibrator(const CalibrationConfig& config);
  /** @brief Reset calibration or rebase retained samples to the first cloud after a ROS clock rewind. */
  void onBackwardTimeJump(double next_stamp);
  /** @brief Sample a cloud during startup or after sufficient travel. Ignore stale timestamps. */
  void observe(double stamp, std::optional<Position> position, std::size_t points, const ReadFeature& read);
  /** @return Updated threshold, zero for an invalid estimate, or no value when unchanged. */
  std::optional<float> poll();
  /** @return Last accepted normalization divisor, or no value before calibration succeeds. */
  std::optional<float> threshold() const { return threshold_; }

 private:
  struct Batch {
    double distance;
    std::vector<float> values;
  };

  /** @return Whether the vehicle has traveled far enough to sample another cloud. */
  bool advance(double stamp, std::optional<Position> position);
  /** @brief Maintain a bounded reservoir until the startup interval elapses. */
  void collectStartup(double stamp, const std::vector<float>& values);
  /** @brief Evict expired samples and schedule a percentile estimate when due. */
  void collectMotion(std::vector<float> values);
  /** @brief Compute the percentile asynchronously from a snapshot of the startup or motion samples. */
  void estimate(std::vector<float> samples, bool motion);

  CalibrationConfig config_;
  std::optional<double> last_stamp_;
  std::optional<Position> anchor_;
  double distance_ = 0;
  double sampled_at_ = 0;
  double updated_at_ = 0;
  double phase_ = 0;
  std::deque<Batch> window_;

  std::optional<double> started_;
  bool startup_done_ = false;
  std::vector<float> startup_;
  std::size_t seen_ = 0;
  std::mt19937 random_{42};

  std::future<float> pending_;
  bool pending_motion_ = false;
  bool motion_calibrated_ = false;
  std::optional<float> threshold_;
};

}  // namespace point_cloud_object_detection
