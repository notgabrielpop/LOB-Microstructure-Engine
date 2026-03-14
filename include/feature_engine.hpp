#pragma once
/// ============================================================================
/// feature_engine.hpp — Unified feature extraction pipeline
///
/// Pulls together all microstructure signals into a single feature vector
/// suitable for ML model consumption. This is the central nervous system
/// of the research platform.
///
/// Design: stateless extraction from current state objects (OrderBook,
/// TradeTracker, OFI, MicroPrice). The engine itself holds no state —
/// it just transforms raw market data into normalized features.
/// ============================================================================

#include "data_types.hpp"
#include "order_book.hpp"
#include "ofi.hpp"
#include "micro_price.hpp"
#include "trade_tracker.hpp"
#include "circular_buffer.hpp"
#include <array>
#include <cmath>

namespace lob {

class FeatureEngine {
public:
    explicit FeatureEngine(size_t history_depth = 100000)
        : feature_history_(history_depth) {}

    /// Extract full feature vector from current market state
    FeatureVector extract(const OrderBook& book,
                          const OrderFlowImbalance& ofi,
                          const TradeTracker& trades,
                          Timestamp now_ns) {
        FeatureVector fv;
        fv.timestamp = now_ns;

        const auto& snap = book.current();
        auto mp = MicroPriceCalculator::compute(snap);

        // ── Price features ──────────────────────────────────────────────
        fv[F_MID_PRICE]         = snap.mid_price();
        fv[F_SPREAD]            = snap.spread();
        fv[F_SPREAD_BPS]        = snap.spread_bps();
        fv[F_MICRO_PRICE]       = mp.micro_price_l1;
        fv[F_MICRO_PRICE_DELTA] = mp.micro_delta;

        // ── OFI features ────────────────────────────────────────────────
        // Use the most recent OFI computation
        if (ofi.history().size() > 0) {
            const auto& latest_ofi = ofi.history().back();
            fv[F_OFI_L1]  = latest_ofi.ofi_l1;
            fv[F_OFI_L3]  = latest_ofi.ofi_l3;
            fv[F_OFI_L5]  = latest_ofi.ofi_l5;
            fv[F_OFI_L10] = latest_ofi.ofi_l10;
        }

        // ── Book imbalance features ─────────────────────────────────────
        fv[F_BID_ASK_IMBALANCE]  = book.depth_imbalance(1);
        fv[F_DEPTH_IMBALANCE_3]  = book.depth_imbalance(3);
        fv[F_DEPTH_IMBALANCE_5]  = book.depth_imbalance(5);
        fv[F_DEPTH_IMBALANCE_10] = book.depth_imbalance(10);

        // ── Trade flow features ─────────────────────────────────────────
        int64_t window_1s = seconds_to_ts(1.0);
        int64_t window_5s = seconds_to_ts(5.0);

        auto trade_stats_1s = trades.compute_stats(now_ns, window_1s);
        auto trade_stats_5s = trades.compute_stats(now_ns, window_5s);

        fv[F_TRADE_IMBALANCE]    = trade_stats_1s.trade_imbalance;
        fv[F_TRADE_ARRIVAL_RATE] = trade_stats_1s.arrival_rate;
        fv[F_VOLUME_RATE]        = trade_stats_1s.volume_rate;
        fv[F_LAMBDA_BUY]         = trade_stats_5s.lambda_buy;

        // ── Queue features ──────────────────────────────────────────────
        fv[F_BID_QUEUE_SIZE] = snap.best_bid_sz();
        fv[F_ASK_QUEUE_SIZE] = snap.best_ask_sz();

        // ── VWAP spread features (cost to sweep N lots) ─────────────────
        fv[F_VWAP_SPREAD_5]  = snap.vwap_ask(5.0)  - snap.vwap_bid(5.0);
        fv[F_VWAP_SPREAD_10] = snap.vwap_ask(10.0) - snap.vwap_bid(10.0);
        fv[F_VWAP_SPREAD_25] = snap.vwap_ask(25.0) - snap.vwap_bid(25.0);

        // ── Book pressure ───────────────────────────────────────────────
        fv[F_BOOK_PRESSURE] = book.book_pressure(0.5);

        // ── Momentum features ───────────────────────────────────────────
        compute_momentum(book, now_ns, fv);

        // ── Realized volatility ─────────────────────────────────────────
        compute_realized_vol(book, now_ns, fv);

        feature_history_.push(fv);
        return fv;
    }

    /// Label a feature vector with the future return (for supervised learning)
    /// Call this once the future timestamp is reached
    static void label_return(FeatureVector& fv, double future_mid, int horizon_ms) {
        double current_mid = fv[F_MID_PRICE];
        if (current_mid > EPSILON) {
            fv.label = (future_mid - current_mid) / current_mid * 10000.0; // bps
        }
    }

    const CircularBuffer<FeatureVector>& history() const { return feature_history_; }

    static constexpr int PREDICTION_FEATURE_COUNT = 12;

    /// Zero-allocation: fills pre-sized array with prediction features
    using PredictionFeatures = std::array<double, PREDICTION_FEATURE_COUNT>;

    static PredictionFeatures get_prediction_features(const FeatureVector& fv) {
        return {{
            fv[F_MICRO_PRICE_DELTA],
            fv[F_OFI_L1],
            fv[F_OFI_L3],
            fv[F_OFI_L5],
            fv[F_BID_ASK_IMBALANCE],
            fv[F_DEPTH_IMBALANCE_5],
            fv[F_TRADE_IMBALANCE],
            fv[F_BOOK_PRESSURE],
            fv[F_PRICE_MOMENTUM_1S],
            fv[F_VOLUME_RATE],
            fv[F_SPREAD_BPS],
            fv[F_LAMBDA_BUY]
        }};
    }

private:
    CircularBuffer<FeatureVector> feature_history_;

    void compute_momentum(const OrderBook& book, Timestamp now_ns,
                          FeatureVector& fv) {
        const auto& hist = book.history();
        double current_mid = book.mid_price();
        if (current_mid < EPSILON) return;

        // 1-second momentum
        int64_t ts_1s = now_ns - seconds_to_ts(1.0);
        find_historical_mid(hist, ts_1s, current_mid, fv[F_PRICE_MOMENTUM_1S]);

        // 5-second momentum
        int64_t ts_5s = now_ns - seconds_to_ts(5.0);
        find_historical_mid(hist, ts_5s, current_mid, fv[F_PRICE_MOMENTUM_5S]);
    }

    void compute_realized_vol(const OrderBook& book, Timestamp now_ns,
                              FeatureVector& fv) {
        const auto& hist = book.history();
        if (hist.size() < 10) return;

        // Compute realized vol from mid-price returns over recent history
        double sum_sq_1s = 0.0, sum_sq_5s = 0.0;
        int count_1s = 0, count_5s = 0;

        int64_t cutoff_1s = now_ns - seconds_to_ts(1.0);
        int64_t cutoff_5s = now_ns - seconds_to_ts(5.0);

        for (size_t i = 0; i + 1 < hist.size(); ++i) {
            const auto& curr = hist.back(i);
            const auto& prev = hist.back(i + 1);

            double mid_curr = curr.mid_price();
            double mid_prev = prev.mid_price();
            if (mid_prev < EPSILON || mid_curr < EPSILON) continue;

            double ret = (mid_curr - mid_prev) / mid_prev;
            double ret_sq = ret * ret;

            if (curr.timestamp >= cutoff_1s) {
                sum_sq_1s += ret_sq;
                ++count_1s;
            }
            if (curr.timestamp >= cutoff_5s) {
                sum_sq_5s += ret_sq;
                ++count_5s;
            } else {
                break;
            }
        }

        fv[F_REALIZED_VOL_1S] = count_1s > 0 ? std::sqrt(sum_sq_1s / count_1s) : 0.0;
        fv[F_REALIZED_VOL_5S] = count_5s > 0 ? std::sqrt(sum_sq_5s / count_5s) : 0.0;
    }

    static void find_historical_mid(const CircularBuffer<OrderBookSnapshot>& hist,
                                     int64_t target_ts, double current_mid,
                                     double& momentum) {
        // Find closest snapshot to target timestamp
        for (size_t i = 0; i < hist.size(); ++i) {
            const auto& snap = hist.back(i);
            if (snap.timestamp <= target_ts) {
                double old_mid = snap.mid_price();
                if (old_mid > EPSILON) {
                    momentum = (current_mid - old_mid) / old_mid * 10000.0; // bps
                }
                return;
            }
        }
    }
};

} // namespace lob
