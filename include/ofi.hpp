#pragma once
/// ============================================================================
/// ofi.hpp — Order Flow Imbalance (Cont, Kukanov, Stoikov 2014)
///
/// The key insight from our work at RenTech: OFI is the single most predictive
/// feature for short-horizon returns in equity index futures. The multi-level
/// extension (aggregating across L1–L10) provides even stronger signal.
///
/// OFI captures the *net* change in displayed liquidity across bid and ask,
/// distinguishing between price moves and quantity changes. This matters
/// because a 100-lot bid increase at the same price is fundamentally different
/// from 100 lots appearing at a new, higher price.
///
/// Mathematical formulation:
///   e_bid(t) = 1{P_bid(t) >= P_bid(t-1)} * Q_bid(t) - 1{P_bid(t) <= P_bid(t-1)} * Q_bid(t-1)
///   e_ask(t) = 1{P_ask(t) <= P_ask(t-1)} * Q_ask(t) - 1{P_ask(t) >= P_ask(t-1)} * Q_ask(t-1)
///   OFI(t)   = e_bid(t) - e_ask(t)
/// ============================================================================

#include "data_types.hpp"
#include "circular_buffer.hpp"
#include <cmath>
#include <array>

namespace lob {

struct OFIResult {
    Timestamp timestamp = 0;
    double ofi_l1   = 0.0;   // single level (best bid/ask)
    double ofi_l3   = 0.0;   // aggregated levels 1–3
    double ofi_l5   = 0.0;   // aggregated levels 1–5
    double ofi_l10  = 0.0;   // aggregated levels 1–10

    // Per-level breakdown for research
    std::array<double, MAX_DEPTH> ofi_per_level{};
};

class OrderFlowImbalance {
public:
    explicit OrderFlowImbalance(size_t history_depth = 50000)
        : history_(history_depth) {}

    /// Compute OFI from two consecutive snapshots
    OFIResult compute(const OrderBookSnapshot& prev,
                      const OrderBookSnapshot& curr) {
        OFIResult result;
        result.timestamp = curr.timestamp;

        int depth = std::min({prev.bid_depth, curr.bid_depth,
                              prev.ask_depth, curr.ask_depth, MAX_DEPTH});

        for (int i = 0; i < depth; ++i) {
            double e_bid = compute_side_delta(
                prev.bids[i].price, prev.bids[i].quantity,
                curr.bids[i].price, curr.bids[i].quantity,
                true  // is_bid
            );

            double e_ask = compute_side_delta(
                prev.asks[i].price, prev.asks[i].quantity,
                curr.asks[i].price, curr.asks[i].quantity,
                false // is_ask
            );

            result.ofi_per_level[i] = e_bid - e_ask;
        }

        // Aggregate across levels
        result.ofi_l1  = result.ofi_per_level[0];
        result.ofi_l3  = aggregate(result.ofi_per_level, std::min(depth, 3));
        result.ofi_l5  = aggregate(result.ofi_per_level, std::min(depth, 5));
        result.ofi_l10 = aggregate(result.ofi_per_level, std::min(depth, 10));

        history_.push(result);
        return result;
    }

    /// Cumulative OFI over a rolling time window
    double cumulative_ofi(int64_t now_ns, int64_t window_ns, int level_agg = 1) const {
        double cum = 0.0;
        history_.for_each_in_window(now_ns, window_ns, [&](const OFIResult& r) {
            switch (level_agg) {
                case 1:  cum += r.ofi_l1;  break;
                case 3:  cum += r.ofi_l3;  break;
                case 5:  cum += r.ofi_l5;  break;
                case 10: cum += r.ofi_l10; break;
                default: cum += r.ofi_l1;  break;
            }
        });
        return cum;
    }

    const CircularBuffer<OFIResult>& history() const { return history_; }

private:
    CircularBuffer<OFIResult> history_;

    /// Core CKS OFI computation for one side of the book at one level
    static double compute_side_delta(double prev_price, double prev_qty,
                                     double curr_price, double curr_qty,
                                     bool is_bid) {
        double e = 0.0;

        if (is_bid) {
            // Bid side: price increase = bullish, price decrease = bearish
            if (curr_price > prev_price + EPSILON) {
                // New higher bid: all current quantity is "new"
                e = curr_qty;
            } else if (curr_price < prev_price - EPSILON) {
                // Bid dropped: all previous quantity "removed"
                e = -prev_qty;
            } else {
                // Same price: net change in displayed quantity
                e = curr_qty - prev_qty;
            }
        } else {
            // Ask side: price decrease = bullish (for OFI sign convention)
            // We negate ask-side so OFI = e_bid - e_ask is consistent
            if (curr_price < prev_price - EPSILON) {
                // Ask dropped (aggressive seller or new lower ask)
                e = curr_qty;
            } else if (curr_price > prev_price + EPSILON) {
                // Ask increased: previous liquidity removed
                e = -prev_qty;
            } else {
                // Same price: net change
                e = curr_qty - prev_qty;
            }
        }

        return e;
    }

    static double aggregate(const std::array<double, MAX_DEPTH>& arr, int n) {
        double s = 0.0;
        for (int i = 0; i < n; ++i) s += arr[i];
        return s;
    }
};

} // namespace lob
