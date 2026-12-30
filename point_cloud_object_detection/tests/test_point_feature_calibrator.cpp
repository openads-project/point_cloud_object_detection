// Copyright Institute for Automotive Engineering (ika), RWTH Aachen University
// SPDX-License-Identifier: Apache-2.0

#include "point_cloud_object_detection/PointFeatureCalibrator.hpp"

#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <thread>

namespace {
using point_cloud_object_detection::CalibrationConfig;
using point_cloud_object_detection::PointFeatureCalibrator;
using Position = PointFeatureCalibrator::Position;

void expect(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

float result(PointFeatureCalibrator& calibrator) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (std::chrono::steady_clock::now() < deadline) {
    if (const auto value = calibrator.poll()) return *value;
    std::this_thread::yield();
  }
  throw std::runtime_error("Missing calibration result");
}

void testStartup() {
  CalibrationConfig config;
  config.minimum_samples = 4;
  config.startup_duration_sec = 2;
  config.percentile = 75;
  PointFeatureCalibrator cal(config);
  const std::vector<float> values{
      10, 20, 30, 40, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()};
  const auto read = [&values](std::size_t i) { return values.at(i); };
  cal.observe(0, 0, std::nullopt, 0, read);
  cal.observe(10, 10, std::nullopt, values.size(), read);
  for (double stamp : {10.0, 9.0}) {
    cal.observe(stamp, stamp, std::nullopt, 1, [](std::size_t) -> float { throw std::runtime_error("Sampled stale cloud"); });
  }
  cal.observe(12, 12, std::nullopt, 1, [](std::size_t) { return std::numeric_limits<float>::quiet_NaN(); });
  expect(result(cal) == 32.5F, "Interpolated percentile without TF");
  cal.observe(1, 1, std::nullopt, 1, [](std::size_t) -> float { throw std::runtime_error("Resampled stale cloud"); });
  expect(cal.threshold() == 32.5F, "Preserve threshold on out-of-order cloud");
}

void testStartupRecovery() {
  CalibrationConfig config;
  config.continuous = false;
  config.minimum_samples = 4;
  config.startup_duration_sec = 2;
  PointFeatureCalibrator cal(config);
  const auto cloud = [&](double stamp, std::size_t count, float value) {
    cal.observe(stamp, stamp, std::nullopt, count, [value](std::size_t) { return value; });
  };
  cloud(1, 1, 40);
  cloud(3, 1, 40);
  expect(!cal.poll() && !cal.threshold(), "Keep sampling after a sparse startup interval");
  cloud(4, 2, 40);
  expect(result(cal) == 40, "Use retained samples once the minimum is reached");

  cal.onBackwardTimeJump();
  cloud(1, 2, 0);
  cloud(3, 2, 0);
  expect(result(cal) == 0 && !cal.threshold(), "Zero percentile must retain fallback");
  cloud(4, 2, 80);
  cloud(6, 2, 80);
  expect(result(cal) == 80, "Retry after an invalid startup estimate");
}

void testDelayedCloudAfterRewind() {
  for (bool reset : {true, false}) {
    CalibrationConfig config;
    config.reset_on_time_jump = reset;
    config.continuous = false;
    config.minimum_samples = 2;
    config.startup_duration_sec = 2;
    config.percentile = 100;
    PointFeatureCalibrator cal(config);
    const auto cloud = [&](double stamp, double now, float value) {
      cal.observe(stamp, now, std::nullopt, 1, [value](std::size_t) { return value; });
    };
    cloud(9, 9, 40);
    cloud(10, 10, 40);
    cal.onBackwardTimeJump();
    cloud(10.1, 0, 200);
    cloud(0, 0, 20);
    cloud(10.2, 0.1, 200);
    cloud(1, 1, 20);
    if (reset) cloud(2, 2, 20);
    expect(result(cal) == (reset ? 20.0F : 40.0F), "Ignore delayed clouds and rebase on the first new cloud");
  }
}

void testStartupOnly() {
  CalibrationConfig config;
  config.continuous = false;
  config.minimum_samples = 2;
  config.startup_duration_sec = 1;
  PointFeatureCalibrator cal(config);
  cal.observe(10, 10, Position{0, 0}, 1, [](std::size_t) { return 200.0F; });
  cal.onBackwardTimeJump();
  cal.observe(1, 1, Position{0, 0}, 1, [](std::size_t) { return 10.0F; });
  cal.observe(2, 2, Position{50, 0}, 1, [](std::size_t) { return 10.0F; });
  expect(result(cal) == 10, "Rewind must discard partial startup samples");
  cal.observe(3, 3, Position{100, 0}, 1, [](std::size_t) -> float { throw std::runtime_error("Continuous sampling disabled"); });
}

void testDriving() {
  PointFeatureCalibrator cal(CalibrationConfig{});
  std::size_t reads = 0;
  const auto cloud = [&](double stamp, std::optional<Position> position, float value) {
    cal.observe(stamp, stamp, position, 100000, [&](std::size_t i) {
      expect(i < 100000, "Sample outside cloud");
      ++reads;
      return value;
    });
  };
  for (int i = 0; i <= 60; ++i) cloud(i * 0.5, Position{0, 0}, 10);
  expect(reads == 61 * 2048 && result(cal) == 10, "Stationary startup reservoir");
  reads = 0;
  cloud(31, Position{0.1, 0}, 500);
  cloud(32, Position{1000, 0}, 500);
  cloud(33, std::nullopt, 500);
  cloud(34, Position{0, 0}, 500);
  expect(reads == 0, "Jitter, jumps and missing TF must not count as travel");
  for (int i = 1; i <= 10; ++i) cloud(34 + i, Position{3.0 * i, 4.0 * i}, 100);
  expect(reads == 10 * 2048 && result(cal) == 100, "First 50 m replaces garage estimate");
  for (int i = 11; i <= 20; ++i) cloud(34 + i, Position{3.0 * i, 4.0 * i}, 200);
  expect(result(cal) == 120, "Subsequent estimates are smoothed");
  for (int i = 55; i < 80; ++i) cloud(i, Position{60, 80}, 500);
  expect(reads == 20 * 2048, "Stops do not replace moving samples");
}

void testMinimumRelativeChange() {
  CalibrationConfig config;
  config.minimum_samples = 1;
  config.samples_per_cloud = 1;
  config.window_distance_m = 5;
  config.update_distance_m = 5;
  config.smoothing_factor = 1;
  config.minimum_relative_change = 0.05;
  PointFeatureCalibrator cal(config);
  const auto cloud = [&](int i, float value) {
    cal.observe(i, i, Position{i * 5.0, 0}, 1, [value](std::size_t) { return value; });
  };
  cloud(0, 100);
  cloud(1, 100);
  expect(result(cal) == 100, "First motion estimate");
  cloud(2, 104);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  for (int i = 3; std::chrono::steady_clock::now() < deadline; ++i) {
    if (const auto value = cal.poll()) {
      expect(*value == 105, "Suppress changes below 5% and accept exactly 5%");
      return;
    }
    cloud(i, 105);
    std::this_thread::yield();
  }
  throw std::runtime_error("Missing estimate at minimum relative change");
}

void testWindow() {
  CalibrationConfig config;
  config.minimum_samples = 2;
  config.samples_per_cloud = 1;
  config.window_distance_m = 10;
  config.update_distance_m = 10;
  config.smoothing_factor = 1;
  config.percentile = 100;
  PointFeatureCalibrator cal(config);
  const auto cloud = [&](int i, float value) {
    cal.observe(i, i, Position{i * 5.0, 0}, 1, [value](std::size_t) { return value; });
  };
  cloud(0, 500);
  cloud(1, 100);
  cloud(2, 20);
  expect(result(cal) == 100, "Moving calibration can finish before startup");
  cloud(3, 10);
  cloud(4, 10);
  expect(result(cal) == 10, "Expired samples removed by distance");
  cloud(5, 400);
  cloud(6, 400);
  cal.onBackwardTimeJump();
  expect(!cal.poll() && !cal.threshold(), "Discard pending estimate and threshold on clock rewind");
  cloud(0, 10);
  cloud(1, 15);
  cloud(2, 20);
  expect(result(cal) == 20, "Restart calibration after clock rewind");
}

void testRetainAcrossLoops() {
  CalibrationConfig config;
  config.reset_on_time_jump = false;
  config.minimum_samples = 4;
  config.startup_duration_sec = 2;
  config.percentile = 100;
  PointFeatureCalibrator cal(config);
  const auto cloud = [&](double stamp, double x, float value) {
    cal.observe(stamp, stamp, Position{x, 0}, 1, [value](std::size_t) { return value; });
  };
  cloud(10, 0, 50);
  cloud(11, 5, 10);
  cal.onBackwardTimeJump();
  cloud(0, 0, 10);
  cloud(1, 5, 10);
  expect(result(cal) == 50, "Preserve startup samples and elapsed time across loops");
  cal.onBackwardTimeJump();
  expect(cal.threshold() == 50, "Keep calibrated threshold across loops");
  cloud(0, 100, 500);
  cloud(1, 105, 30);
  cloud(2, 140, 30);
  expect(result(cal) == 30, "Keep moving window without counting the jump as travel");
}

void testValidation() {
  CalibrationConfig config;
  for (double value : {0.0, 101.0, std::numeric_limits<double>::quiet_NaN()}) {
    config.percentile = value;
    try {
      config.validate();
    } catch (const std::invalid_argument&) {
      continue;
    }
    throw std::runtime_error("Accepted invalid percentile");
  }
}
}  // namespace

/** @brief Exercise startup and motion calibration, clock rewinds and parameter validation. */
int main() {
  testStartup();
  testStartupRecovery();
  testDelayedCloudAfterRewind();
  testStartupOnly();
  testDriving();
  testMinimumRelativeChange();
  testWindow();
  testRetainAcrossLoops();
  testValidation();
}
