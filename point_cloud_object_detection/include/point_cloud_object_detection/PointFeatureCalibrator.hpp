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

  void validate() const;
};

class PointFeatureCalibrator {
 public:
  struct Position {
    double x;
    double y;
  };
  using ReadFeature = std::function<float(std::size_t)>;

  explicit PointFeatureCalibrator(const CalibrationConfig& config);
  void onBackwardTimeJump(double next_stamp);
  void observe(double stamp, std::optional<Position> position, std::size_t points, const ReadFeature& read);
  // A zero result signals an unusable estimate. No result means no change.
  std::optional<float> poll();
  std::optional<float> threshold() const { return threshold_; }

 private:
  struct Batch {
    double distance;
    std::vector<float> values;
  };

  bool advance(double stamp, std::optional<Position> position);
  void collectStartup(double stamp, const std::vector<float>& values);
  void collectMotion(std::vector<float> values);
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
