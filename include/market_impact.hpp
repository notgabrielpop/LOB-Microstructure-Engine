#pragma once
/// ============================================================================
/// market_impact.hpp — Market impact estimation model
///
/// Models the expected price impact of executing Q contracts.
///
/// Three impact components:
///   1. Instantaneous impact: immediate price move from sweeping the book
///   2. Temporary impact: transient impact that decays over seconds
///   3. Permanent impact: information content of the trade
///
/// The standard model (Almgren-Chriss framework):
///   ΔP = σ * η * sign(Q) * |Q/V|^δ
/// where:
///   σ = volatility, η = impact coefficient
///   Q = order size, V = average daily volume
///   δ ≈ 0.5 (square-root law, empirically observed across all markets)
///
/// We also model the probability that a given order size exceeds a
/// threshold impact level, using logistic regression.
/// ============================================================================

#include "data_types.hpp"
#include "logistic_regression.hpp"
#include <array>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdio>

namespace lob {

struct MarketImpactEstimate {
    double instantaneous_impact = 0.0;  // immediate mid-price move
    double temporary_impact     = 0.0;  // transient component
    double permanent_impact     = 0.0;  // permanent information impact
    double total_impact         = 0.0;  // sum of all components
    double impact_cost_bps      = 0.0;  // total impact in basis points
    double prob_exceeds_tick    = 0.0;  // P(impact > 1 tick)
};

class MarketImpactModel {
public:
    MarketImpactModel()
        : impact_threshold_model_(MI_NUM_FEATURES, 0.01) {
        impact_threshold_model_.set_learning_rate(0.005);
    }

    /// Estimate impact from order book state and order parameters
    MarketImpactEstimate estimate(
            double order_size,           // contracts to execute
            double mid_price,            // current mid price
            double spread,               // current spread
            double volatility,           // realized vol (e.g., 1-second)
            double avg_volume,           // average volume per second
            double book_depth,           // total depth on entry side
            double imbalance,            // book imbalance (-1 to 1)
            bool   is_buy) const {
        MarketImpactEstimate result;

        if (mid_price < EPSILON || avg_volume < EPSILON) return result;

        double q_normalized = order_size / avg_volume;

        // 1. Instantaneous impact: half-spread + sweep cost
        result.instantaneous_impact = spread * 0.5;
        if (order_size > 0 && book_depth > EPSILON) {
            // Additional sweep cost if order exceeds BBO
            double fill_ratio = std::min(order_size / book_depth, 1.0);
            result.instantaneous_impact += spread * fill_ratio * 0.5;
        }

        // 2. Temporary impact: square-root model
        // Calibrated coefficients (typical for ES futures)
        double eta = eta_;   // impact coefficient
        double delta = delta_; // exponent (≈0.5 = square root law)
        result.temporary_impact = volatility * eta * std::pow(q_normalized, delta);

        // 3. Permanent impact: Kyle's lambda * signed volume
        // Adjusted for book imbalance (impact is worse when trading
        // against the imbalance)
        double imb_adj = is_buy ? (1.0 - imbalance * 0.3) : (1.0 + imbalance * 0.3);
        result.permanent_impact = lambda_ * order_size * imb_adj * volatility;

        // Total
        result.total_impact = result.instantaneous_impact +
                              result.temporary_impact +
                              result.permanent_impact;
        result.impact_cost_bps = (result.total_impact / mid_price) * 10000.0;

        // Probability of exceeding one tick of impact (zero-allocation)
        MIFeatureArray features;
        fill_features(features, order_size, mid_price, spread,
                      volatility, avg_volume, book_depth, imbalance);
        result.prob_exceeds_tick = impact_threshold_model_.predict_proba(
            features.data(), MI_NUM_FEATURES);

        return result;
    }

    /// Train the threshold model on historical execution data
    void train_threshold_model(
            const std::vector<std::vector<double>>& features,
            const std::vector<double>& labels) {  // 1 if impact > 1 tick
        impact_threshold_model_.fit(features, labels);
    }

    /// HOT PATH: Online update (zero-allocation)
    void update_threshold(double order_size, double mid_price, double spread,
                          double volatility, double avg_volume, double book_depth,
                          double imbalance, double actual_exceeded) {
        MIFeatureArray features;
        fill_features(features, order_size, mid_price, spread,
                      volatility, avg_volume, book_depth, imbalance);
        impact_threshold_model_.update(features.data(), MI_NUM_FEATURES, actual_exceeded);
    }

    /// Calibrate impact model parameters from execution data
    struct CalibrationResult {
        double eta    = 0.0;
        double delta  = 0.0;
        double lambda = 0.0;
        double r_squared = 0.0;
    };

    CalibrationResult calibrate(
            const std::vector<double>& order_sizes,
            const std::vector<double>& volatilities,
            const std::vector<double>& volumes,
            const std::vector<double>& observed_impacts) {
        // Log-linear regression: log(impact/σ) = log(η) + δ * log(Q/V)
        int N = static_cast<int>(order_sizes.size());
        if (N < 10) return {eta_, delta_, lambda_, 0.0};

        double sum_x = 0, sum_y = 0, sum_xx = 0, sum_xy = 0;
        int valid = 0;

        for (int i = 0; i < N; ++i) {
            if (volatilities[i] < EPSILON || volumes[i] < EPSILON ||
                observed_impacts[i] < EPSILON)
                continue;

            double x = std::log(order_sizes[i] / volumes[i]);
            double y = std::log(observed_impacts[i] / volatilities[i]);

            sum_x  += x;
            sum_y  += y;
            sum_xx += x * x;
            sum_xy += x * y;
            ++valid;
        }

        if (valid < 5) return {eta_, delta_, lambda_, 0.0};

        double n = static_cast<double>(valid);
        double denom = n * sum_xx - sum_x * sum_x;
        if (std::abs(denom) < EPSILON) return {eta_, delta_, lambda_, 0.0};

        CalibrationResult result;
        result.delta  = (n * sum_xy - sum_x * sum_y) / denom;
        double log_eta = (sum_y - result.delta * sum_x) / n;
        result.eta    = std::exp(log_eta);
        result.lambda = lambda_; // keep current lambda

        // R² computation
        double y_mean = sum_y / n;
        double ss_tot = 0, ss_res = 0;
        for (int i = 0; i < N; ++i) {
            if (volatilities[i] < EPSILON || volumes[i] < EPSILON ||
                observed_impacts[i] < EPSILON)
                continue;
            double x = std::log(order_sizes[i] / volumes[i]);
            double y = std::log(observed_impacts[i] / volatilities[i]);
            double y_pred = log_eta + result.delta * x;
            ss_res += (y - y_pred) * (y - y_pred);
            ss_tot += (y - y_mean) * (y - y_mean);
        }
        result.r_squared = ss_tot > EPSILON ? 1.0 - ss_res / ss_tot : 0.0;

        // Apply calibration
        eta_    = result.eta;
        delta_  = result.delta;

        return result;
    }

    void set_params(double eta, double delta, double lambda) {
        eta_ = eta;
        delta_ = delta;
        lambda_ = lambda;
    }

    void print_report() const {
        std::printf("\n=== Market Impact Model ===\n");
        std::printf("  η (impact coeff):  %.6f\n", eta_);
        std::printf("  δ (exponent):      %.4f  (0.5 = square root law)\n", delta_);
        std::printf("  λ (Kyle's lambda): %.8f\n", lambda_);
    }

private:
    // Square-root model parameters
    double eta_    = 0.1;     // impact coefficient
    double delta_  = 0.5;     // exponent (square-root law)
    double lambda_ = 0.0001;  // Kyle's lambda (permanent impact)

    // Logistic model for P(impact > threshold)
    static constexpr int MI_NUM_FEATURES = 7;
    LogisticRegression impact_threshold_model_;

    using MIFeatureArray = std::array<double, MI_NUM_FEATURES>;

    /// Zero-allocation: fill stack array
    static void fill_features(MIFeatureArray& out,
            double order_size, double mid_price, double spread,
            double volatility, double avg_volume, double book_depth,
            double imbalance) {
        out[0] = std::log(order_size + 1.0);
        out[1] = spread / mid_price * 10000.0;
        out[2] = volatility;
        out[3] = order_size / std::max(avg_volume, 1.0);
        out[4] = order_size / std::max(book_depth, 1.0);
        out[5] = imbalance;
        out[6] = std::log(avg_volume + 1.0);
    }
};

} // namespace lob
