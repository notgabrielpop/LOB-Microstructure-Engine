#pragma once
/// ============================================================================
/// queue_depletion.hpp — Queue depletion probability model
///
/// ZERO-ALLOCATION hot path: all predict/update use std::array<double,12>
/// on the stack. No heap touches during live trading.
/// ============================================================================

#include "data_types.hpp"
#include "logistic_regression.hpp"
#include <array>
#include <vector>
#include <cmath>

namespace lob {

constexpr int QD_NUM_FEATURES = 12;

enum QDFeature : int {
    QD_LOG_QUEUE_SIZE     = 0,
    QD_TRADE_ARRIVAL_RATE = 1,
    QD_CANCEL_RATE        = 2,
    QD_QUEUE_IMBALANCE    = 3,
    QD_DEPTH_IMBALANCE    = 4,
    QD_OFI                = 5,
    QD_SPREAD             = 6,
    QD_TRADE_IMBALANCE    = 7,
    QD_MICRO_DELTA        = 8,
    QD_MOMENTUM           = 9,
    QD_VOLUME_RATE        = 10,
    QD_ORDER_COUNT        = 11,
};

using QDFeatureArray = std::array<double, QD_NUM_FEATURES>;

struct QueueDepletionInput {
    double queue_size         = 0.0;
    double trade_arrival_rate = 0.0;
    double cancel_rate        = 0.0;
    double queue_imbalance    = 0.0;
    double depth_imbalance    = 0.0;
    double ofi                = 0.0;
    double spread_ticks       = 0.0;
    double trade_imbalance    = 0.0;
    double micro_delta        = 0.0;
    double momentum           = 0.0;
    double volume_rate        = 0.0;
    int    order_count        = 0;

    /// Zero-allocation: fills stack-allocated array
    void fill_features(QDFeatureArray& out) const {
        out[0]  = std::log(queue_size + 1.0);
        out[1]  = trade_arrival_rate;
        out[2]  = cancel_rate;
        out[3]  = queue_imbalance;
        out[4]  = depth_imbalance;
        out[5]  = ofi;
        out[6]  = spread_ticks;
        out[7]  = trade_imbalance;
        out[8]  = micro_delta;
        out[9]  = momentum;
        out[10] = volume_rate;
        out[11] = static_cast<double>(order_count);
    }
};

class QueueDepletionModel {
public:
    QueueDepletionModel()
        : bid_model_(QD_NUM_FEATURES, 0.01),
          ask_model_(QD_NUM_FEATURES, 0.01) {
        bid_model_.set_learning_rate(0.005);
        ask_model_.set_learning_rate(0.005);
    }

    /// HOT PATH: predict (zero-allocation)
    double predict_bid_depletion(const QueueDepletionInput& input) const {
        QDFeatureArray f;
        input.fill_features(f);
        return bid_model_.predict_proba(f.data(), QD_NUM_FEATURES);
    }

    double predict_ask_depletion(const QueueDepletionInput& input) const {
        QDFeatureArray f;
        input.fill_features(f);
        return ask_model_.predict_proba(f.data(), QD_NUM_FEATURES);
    }

    /// HOT PATH: online update (zero-allocation)
    void update_bid(const QueueDepletionInput& input, double label) {
        QDFeatureArray f;
        input.fill_features(f);
        bid_model_.update(f.data(), QD_NUM_FEATURES, label);
    }

    void update_ask(const QueueDepletionInput& input, double label) {
        QDFeatureArray f;
        input.fill_features(f);
        ask_model_.update(f.data(), QD_NUM_FEATURES, label);
    }

    /// COLD PATH: Batch training (allocations OK)
    struct TrainResult {
        LogisticRegression::TrainResult bid_result;
        LogisticRegression::TrainResult ask_result;
    };

    TrainResult fit(const std::vector<QueueDepletionInput>& bid_inputs,
                    const std::vector<double>& bid_labels,
                    const std::vector<QueueDepletionInput>& ask_inputs,
                    const std::vector<double>& ask_labels) {
        TrainResult result;
        auto bid_X = to_matrix(bid_inputs);
        auto ask_X = to_matrix(ask_inputs);
        result.bid_result = bid_model_.fit(bid_X, bid_labels);
        result.ask_result = ask_model_.fit(ask_X, ask_labels);
        return result;
    }

    /// COLD PATH: Evaluate
    LogisticRegression::Metrics evaluate_bid(
            const std::vector<QueueDepletionInput>& inputs,
            const std::vector<double>& labels) const {
        return bid_model_.evaluate(to_matrix(inputs), labels);
    }

    LogisticRegression::Metrics evaluate_ask(
            const std::vector<QueueDepletionInput>& inputs,
            const std::vector<double>& labels) const {
        return ask_model_.evaluate(to_matrix(inputs), labels);
    }

    void print_coefficients(const char* side, const LogisticRegression& model) const {
        static const char* names[] = {
            "log_queue_size", "trade_arrival", "cancel_rate", "queue_imb",
            "depth_imb", "ofi", "spread", "trade_imb",
            "micro_delta", "momentum", "volume_rate", "order_count"
        };

        std::printf("  %s model coefficients:\n", side);
        std::printf("    %-20s  %10s\n", "Feature", "Weight");
        std::printf("    %-20s  %10s\n", "-------", "------");
        for (int i = 0; i < QD_NUM_FEATURES; ++i)
            std::printf("    %-20s  %10.6f\n", names[i], model.weights()[i]);
        std::printf("    %-20s  %10.6f\n", "bias", model.bias());
    }

    void print_report() const {
        std::printf("\n=== Queue Depletion Model ===\n");
        print_coefficients("Bid", bid_model_);
        print_coefficients("Ask", ask_model_);
    }

    const LogisticRegression& bid_model() const { return bid_model_; }
    const LogisticRegression& ask_model() const { return ask_model_; }

private:
    LogisticRegression bid_model_;
    LogisticRegression ask_model_;

    /// COLD PATH helper: convert to matrix for batch training
    static std::vector<std::vector<double>> to_matrix(
            const std::vector<QueueDepletionInput>& inputs) {
        std::vector<std::vector<double>> X;
        X.reserve(inputs.size());
        QDFeatureArray f;
        for (const auto& inp : inputs) {
            inp.fill_features(f);
            X.emplace_back(f.begin(), f.end());
        }
        return X;
    }
};

} // namespace lob
