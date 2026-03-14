#pragma once
/// ============================================================================
/// trade_tracker.hpp — Trade flow analytics (Time & Sales)
///
/// Tracks signed trade flow, arrival rates, and volume profiles.
/// Essential for computing trade imbalance features and calibrating
/// Poisson arrival rate parameters for queue models.
/// ============================================================================

#include "data_types.hpp"
#include "circular_buffer.hpp"
#include <cmath>

namespace lob {

struct TradeFlowStats {
    double net_volume        = 0.0;  // buy_vol - sell_vol
    double total_volume      = 0.0;
    double buy_volume        = 0.0;
    double sell_volume       = 0.0;
    int    trade_count       = 0;
    int    buy_count         = 0;
    int    sell_count        = 0;
    double vwap              = 0.0;
    double trade_imbalance   = 0.0;  // net_vol / total_vol
    double arrival_rate      = 0.0;  // trades per second
    double volume_rate       = 0.0;  // contracts per second
    double lambda_buy        = 0.0;  // Poisson arrival rate (buys/sec)
    double lambda_sell       = 0.0;  // Poisson arrival rate (sells/sec)
};

class TradeTracker {
public:
    explicit TradeTracker(size_t history_depth = 100000)
        : history_(history_depth) {}

    void on_trade(const Trade& trade) {
        history_.push(trade);
    }

    /// Compute trade flow statistics over a time window
    TradeFlowStats compute_stats(int64_t now_ns, int64_t window_ns) const {
        TradeFlowStats stats;
        double price_x_qty = 0.0;

        history_.for_each_in_window(now_ns, window_ns, [&](const Trade& t) {
            double signed_qty = t.quantity;
            if (t.side == AggressorSide::SELL) signed_qty = -signed_qty;

            stats.total_volume += t.quantity;
            stats.trade_count++;
            price_x_qty += t.price * t.quantity;

            if (t.side == AggressorSide::BUY) {
                stats.buy_volume += t.quantity;
                stats.buy_count++;
            } else if (t.side == AggressorSide::SELL) {
                stats.sell_volume += t.quantity;
                stats.sell_count++;
            } else {
                // Unknown side: split evenly
                stats.buy_volume  += t.quantity * 0.5;
                stats.sell_volume += t.quantity * 0.5;
            }
        });

        stats.net_volume = stats.buy_volume - stats.sell_volume;

        if (stats.total_volume > EPSILON) {
            stats.vwap = price_x_qty / stats.total_volume;
            stats.trade_imbalance = stats.net_volume / stats.total_volume;
        }

        double window_sec = static_cast<double>(window_ns) / NANOSEC_PER_SEC;
        if (window_sec > EPSILON) {
            stats.arrival_rate = stats.trade_count / window_sec;
            stats.volume_rate  = stats.total_volume / window_sec;
            stats.lambda_buy   = stats.buy_count / window_sec;
            stats.lambda_sell  = stats.sell_count / window_sec;
        }

        return stats;
    }

    const CircularBuffer<Trade>& history() const { return history_; }

private:
    CircularBuffer<Trade> history_;
};

} // namespace lob
