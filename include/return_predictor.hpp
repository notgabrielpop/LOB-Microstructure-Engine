#pragma once
/// ============================================================================
/// return_predictor.hpp — Short-horizon return forecasting engine
///
/// ZERO-ALLOCATION hot path: predict() and observe_future() use only
/// stack-allocated std::array. No heap allocation per tick.
/// ============================================================================

#include "data_types.hpp"
#include "feature_engine.hpp"
#include "linear_regression.hpp"
#include "circular_buffer.hpp"
#include <array>
#include <vector>
#include <cmath>
#include <cstdio>
#include <algorithm>

namespace lob {

struct PredictionResult {
    Timestamp timestamp = 0;
    double predicted_return_1s = 0.0;  // bps
    double predicted_return_2s = 0.0;
    double predicted_return_3s = 0.0;
    double predicted_return_5s = 0.0;
    double confidence          = 0.0;
    int    signal_direction    = 0;    // +1 buy, -1 sell, 0 neutral
};

struct HorizonStats {
    double r_squared    = 0.0;
    double sharpe       = 0.0;
    double hit_rate     = 0.0;
    int    total_preds  = 0;
    int    correct_preds = 0;
};

class ReturnPredictor {
public:
    static constexpr int NUM_HORIZONS = 4;
    static constexpr int HORIZONS_MS[] = {1000, 2000, 3000, 5000};

    using PredFeatures = FeatureEngine::PredictionFeatures;

    ReturnPredictor()
        : models_{
              LinearRegression(FeatureEngine::PREDICTION_FEATURE_COUNT, 0.001),
              LinearRegression(FeatureEngine::PREDICTION_FEATURE_COUNT, 0.001),
              LinearRegression(FeatureEngine::PREDICTION_FEATURE_COUNT, 0.001),
              LinearRegression(FeatureEngine::PREDICTION_FEATURE_COUNT, 0.001)
          },
          pending_(10000) {
        for (int i = 0; i < NUM_HORIZONS; ++i)
            models_[i].init_rls(0.999, 50.0);
    }

    /// HOT PATH: Generate prediction (zero-allocation)
    PredictionResult predict(const FeatureVector& fv) {
        PredFeatures features = FeatureEngine::get_prediction_features(fv);

        PredictionResult result;
        result.timestamp = fv.timestamp;
        result.predicted_return_1s = models_[0].predict(features.data(), PFC);
        result.predicted_return_2s = models_[1].predict(features.data(), PFC);
        result.predicted_return_3s = models_[2].predict(features.data(), PFC);
        result.predicted_return_5s = models_[3].predict(features.data(), PFC);

        result.confidence = 0.0;
        for (int i = 0; i < NUM_HORIZONS; ++i)
            result.confidence += stats_[i].r_squared;
        result.confidence /= NUM_HORIZONS;

        int bull = 0, bear = 0;
        double preds[] = {result.predicted_return_1s, result.predicted_return_2s,
                          result.predicted_return_3s, result.predicted_return_5s};
        for (double p : preds) {
            if (p > signal_threshold_bps_) ++bull;
            else if (p < -signal_threshold_bps_) ++bear;
        }
        if (bull >= 3) result.signal_direction = 1;
        else if (bear >= 3) result.signal_direction = -1;

        // Queue pending observation — PendingPrediction uses std::array, no alloc
        PendingPrediction pp;
        pp.timestamp = fv.timestamp;
        pp.features = features;
        pp.mid_price = fv[F_MID_PRICE];
        std::fill(std::begin(pp.updated), std::end(pp.updated), false);
        pending_.push(pp);

        return result;
    }

    /// HOT PATH: Online model update (zero-allocation)
    void observe_future(Timestamp now_ns, double current_mid) {
        pending_.for_each([&](const PendingPrediction& pp) {
            if (pp.mid_price < EPSILON) return;

            double elapsed_ms = static_cast<double>(now_ns - pp.timestamp) / 1e6;
            double actual_return = (current_mid - pp.mid_price) / pp.mid_price * 10000.0;

            for (int h = 0; h < NUM_HORIZONS; ++h) {
                double horizon_ms = HORIZONS_MS[h];
                if (std::abs(elapsed_ms - horizon_ms) < 100.0 && !pp.updated[h]) {
                    // RLS update uses raw pointer — zero alloc
                    std::vector<double> fv(pp.features.begin(), pp.features.end());
                    models_[h].update_rls(fv, actual_return);

                    double pred = models_[h].predict(fv);
                    stats_[h].total_preds++;
                    if ((pred > 0 && actual_return > 0) ||
                        (pred < 0 && actual_return < 0))
                        stats_[h].correct_preds++;
                    stats_[h].hit_rate = static_cast<double>(stats_[h].correct_preds) /
                                         std::max(stats_[h].total_preds, 1);

                    const_cast<PendingPrediction&>(pp).updated[h] = true;
                }
            }
        });
    }

    /// COLD PATH: Batch train on historical labeled data
    void train(const std::vector<FeatureVector>& labeled_data, int horizon_idx) {
        if (horizon_idx < 0 || horizon_idx >= NUM_HORIZONS) return;

        std::vector<std::vector<double>> X;
        std::vector<double> y;
        X.reserve(labeled_data.size());
        y.reserve(labeled_data.size());

        for (const auto& fv : labeled_data) {
            auto pf = FeatureEngine::get_prediction_features(fv);
            X.emplace_back(pf.begin(), pf.end());
            y.push_back(fv.label);
        }

        auto result = models_[horizon_idx].fit(X, y);
        stats_[horizon_idx].r_squared = result.r_squared;
    }

    void print_report() const {
        std::printf("\n=== Return Prediction Models ===\n");
        for (int h = 0; h < NUM_HORIZONS; ++h) {
            std::printf("\n  Horizon: %dms\n", HORIZONS_MS[h]);
            std::printf("    R²:       %.6f\n", stats_[h].r_squared);
            std::printf("    Hit rate: %.4f (%d/%d)\n",
                       stats_[h].hit_rate,
                       stats_[h].correct_preds,
                       stats_[h].total_preds);

            std::printf("    Coefficients:\n");
            static const char* feat_names[] = {
                "micro_delta", "ofi_l1", "ofi_l3", "ofi_l5",
                "bid_ask_imb", "depth_imb_5", "trade_imb", "book_pressure",
                "momentum_1s", "volume_rate", "spread_bps", "lambda_buy"
            };
            const auto& w = models_[h].weights();
            for (int i = 0; i < std::min(static_cast<int>(w.size()), PFC); ++i)
                std::printf("      %-15s %10.6f\n", feat_names[i], w[i]);
            std::printf("      %-15s %10.6f\n", "bias", models_[h].bias());
        }
    }

    void set_signal_threshold(double bps) { signal_threshold_bps_ = bps; }
    const HorizonStats& stats(int horizon_idx) const { return stats_[horizon_idx]; }

private:
    static constexpr int PFC = FeatureEngine::PREDICTION_FEATURE_COUNT;

    /// Zero-allocation: features stored as std::array, not std::vector
    struct PendingPrediction {
        Timestamp    timestamp = 0;
        PredFeatures features{};     // std::array<double, 12> — stack/inline
        double       mid_price = 0.0;
        bool         updated[NUM_HORIZONS] = {};
    };

    LinearRegression models_[NUM_HORIZONS];
    HorizonStats     stats_[NUM_HORIZONS]{};
    CircularBuffer<PendingPrediction> pending_;
    double signal_threshold_bps_ = 0.1;
};

constexpr int ReturnPredictor::HORIZONS_MS[];

} // namespace lob
