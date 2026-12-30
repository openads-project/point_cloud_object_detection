// Copyright Institute for Automotive Engineering (ika), RWTH Aachen University
// SPDX-License-Identifier: Apache-2.0

#include "point_cloud_object_detection/PointFeatureCalibrator.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace point_cloud_object_detection {
namespace {
constexpr std::size_t kStartupCapacity = 100000;

float percentile(std::vector<float> samples, double percent) {
  const double index = (percent / 100.0) * static_cast<double>(samples.size() - 1);
  const auto lower = static_cast<std::size_t>(index);
  auto it = samples.begin() + static_cast<std::ptrdiff_t>(lower);
  std::nth_element(samples.begin(), it, samples.end());
  const double fraction = index - static_cast<double>(lower);
  if (fraction == 0) return *it;
  const double upper = *std::min_element(it + 1, samples.end());
  return static_cast<float>(*it + fraction * (upper - *it));
}
}  // namespace

void CalibrationConfig::validate() const {
  const auto positive = [](double value) { return std::isfinite(value) && value > 0; };
  if (!positive(percentile) || percentile > 100 || !positive(startup_duration_sec) || samples_per_cloud <= 0 ||
      samples_per_cloud > 100000 || minimum_samples <= 0 || minimum_samples > static_cast<int64_t>(kStartupCapacity)) {
    throw std::invalid_argument("Invalid calibration percentile, startup duration or sample count");
  }
  if (!positive(sample_distance_m) || !positive(window_distance_m) || !positive(update_distance_m) ||
      !positive(smoothing_factor) || smoothing_factor > 1 || !std::isfinite(minimum_relative_change) ||
      minimum_relative_change < 0 || reference_frame.empty() || vehicle_frame.empty() || reference_frame == vehicle_frame) {
    throw std::invalid_argument("Invalid calibration distances, smoothing, relative change or TF frames");
  }
  const double batches = std::ceil(window_distance_m / sample_distance_m);
  const double capacity = batches * static_cast<double>(samples_per_cloud);
  if (continuous && (capacity < static_cast<double>(minimum_samples) || capacity > 10000000)) {
    throw std::invalid_argument("Calibration window must accommodate minimum_samples and at most 10000000 samples");
  }
}

PointFeatureCalibrator::PointFeatureCalibrator(const CalibrationConfig& config) : config_(config) { config_.validate(); }

bool PointFeatureCalibrator::advance(double stamp, std::optional<Position> position) {
  if (!position || !std::isfinite(position->x) || !std::isfinite(position->y)) {
    anchor_.reset();
    return false;
  }
  if (anchor_) {
    const double step = std::hypot(position->x - anchor_->x, position->y - anchor_->y);
    // Keep the anchor through small jitter so slow travel still accumulates.
    constexpr double kDeadband = 0.2;
    if (step < kDeadband) return false;
    const double dt = stamp - *last_stamp_;
    if (dt <= 2.0 && step <= 100.0 * dt + kDeadband) distance_ += step;
  }
  anchor_ = position;
  return distance_ - sampled_at_ >= config_.sample_distance_m;
}

void PointFeatureCalibrator::onBackwardTimeJump() {
  const auto previous = last_stamp_ ? last_stamp_ : pre_rewind_stamp_;
  if (config_.reset_on_time_jump) {
    *this = PointFeatureCalibrator(config_);
  }
  pre_rewind_stamp_ = previous;
  last_stamp_.reset();
  anchor_.reset();
}

void PointFeatureCalibrator::observe(
    double stamp, double ros_now, std::optional<Position> position, std::size_t points, const ReadFeature& read) {
  if (!std::isfinite(stamp) || points == 0 || (last_stamp_ && stamp <= *last_stamp_)) return;
  if (pre_rewind_stamp_) {
    // A previous-loop cloud can arrive after /clock rewinds, even after the first new cloud.
    // Allow a small lead for independently delivered clock and sensor messages.
    constexpr double kClockToleranceSec = 0.1;
    if (stamp > ros_now + kClockToleranceSec) return;
    if (!last_stamp_ && started_) *started_ = stamp - (*pre_rewind_stamp_ - *started_);
    if (ros_now >= *pre_rewind_stamp_) pre_rewind_stamp_.reset();
  }
  const bool moving_sample = config_.continuous && advance(stamp, position);
  last_stamp_ = stamp;
  if (threshold_ && !moving_sample) return;

  // Rotate within each stratum to avoid sampling the same beams on organized scans.
  const auto count = std::min(points, static_cast<std::size_t>(config_.samples_per_cloud));
  const double stride = static_cast<double>(points) / static_cast<double>(count);
  phase_ = std::fmod(phase_ + 0.6180339887498949, 1.0);
  std::vector<float> values;
  values.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    const auto index = static_cast<std::size_t>((static_cast<double>(i) + phase_) * stride);
    const float value = read(std::min(index, points - 1));
    if (std::isfinite(value)) values.push_back(value);
  }
  if (!threshold_ && !pending_.valid()) collectStartup(stamp, values);
  if (moving_sample) collectMotion(std::move(values));
}

void PointFeatureCalibrator::collectStartup(double stamp, const std::vector<float>& values) {
  if (!started_ && values.empty()) return;
  if (!started_) started_ = stamp;
  // A reservoir gives the whole startup interval equal coverage.
  for (float value : values) {
    ++seen_;
    if (startup_.size() < kStartupCapacity) {
      startup_.push_back(value);
    } else {
      const auto slot = std::uniform_int_distribution<std::size_t>(0, seen_ - 1)(random_);
      if (slot < startup_.size()) startup_[slot] = value;
    }
  }
  if (stamp - *started_ >= config_.startup_duration_sec && startup_.size() >= static_cast<std::size_t>(config_.minimum_samples)) {
    started_.reset();
    seen_ = 0;
    estimate(std::move(startup_), false);
  }
}

void PointFeatureCalibrator::collectMotion(std::vector<float> values) {
  sampled_at_ = distance_;
  window_.push_back({distance_, std::move(values)});
  while (distance_ - window_.front().distance >= config_.window_distance_m) window_.pop_front();
  if (pending_.valid() || distance_ - updated_at_ < config_.update_distance_m) return;
  std::size_t count = 0;
  for (const auto& batch : window_) count += batch.values.size();
  if (count < static_cast<std::size_t>(config_.minimum_samples)) return;

  std::vector<float> samples;
  samples.reserve(count);
  for (const auto& batch : window_) samples.insert(samples.end(), batch.values.begin(), batch.values.end());
  updated_at_ = distance_;
  estimate(std::move(samples), true);
}

void PointFeatureCalibrator::estimate(std::vector<float> samples, bool motion) {
  pending_motion_ = motion;
  pending_ = std::async(std::launch::async, [values = std::move(samples), percent = config_.percentile]() mutable {
    return percentile(std::move(values), percent);
  });
}

std::optional<float> PointFeatureCalibrator::poll() {
  if (!pending_.valid() || pending_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return std::nullopt;
  float candidate = pending_.get();
  if (!std::isfinite(candidate) || candidate <= 0) return 0.0F;
  if (pending_motion_) {
    if (motion_calibrated_) {
      const double delta = static_cast<double>(candidate) - *threshold_;
      if (std::abs(delta) < config_.minimum_relative_change * *threshold_) return std::nullopt;
      candidate = static_cast<float>(*threshold_ + config_.smoothing_factor * delta);
    }
    motion_calibrated_ = true;
    started_.reset();
    std::vector<float>().swap(startup_);
  }
  threshold_ = candidate;
  return threshold_;
}
}  // namespace point_cloud_object_detection
