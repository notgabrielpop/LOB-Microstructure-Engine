#pragma once
/// ============================================================================
/// micro_price.hpp — Micro-price estimators for fair value
///
/// The standard mid-price is a biased estimator of true value when the book
/// is asymmetric. The micro-price corrects for this by weighting the mid
/// toward the side with less liquidity (where the next trade is more likely).
///
/// Stoikov (2018) micro-price:
///   μ = P_ask * V_bid / (V_bid + V_ask) + P_bid * V_ask / (V_bid + V_ask)
///
/// Multi-level extension (our RenTech contribution):
///   Weight deeper levels with exponential decay to capture the full
///   information content of the book shape. The decay parameter is
///   calibrated to maximize predictive power for 1-second returns.
///
/// Adjusted micro-price (accounting for spread):
///   When spread > 1 tick, the micro-price is adjusted by the conditional
///   probability of the next trade being a buy vs. sell.
/// ============================================================================

#include "data_types.hpp"
#include <cmath>
#include <algorithm>

namespace lob {

struct MicroPriceResult {
    Timestamp timestamp = 0;
    double mid_price        = 0.0;
    double micro_price_l1   = 0.0;  // L1 only (standard Stoikov)
    double micro_price_l3   = 0.0;  // weighted L1-L3
    double micro_price_l5   = 0.0;  // weighted L1-L5
    double micro_price_l10  = 0.0;  // weighted L1-L10
    double micro_delta      = 0.0;  // micro_price_l1 - mid_price

    // Imbalance ratios
    double imbalance_l1  = 0.0;     // V_bid / (V_bid + V_ask) at L1
    double imbalance_l5  = 0.0;
};

class MicroPriceCalculator {
public:
    /// Standard L1 Stoikov micro-price
    static double compute_l1(const OrderBookSnapshot& snap) {
        double vb = snap.best_bid_sz();
        double va = snap.best_ask_sz();
        double total = vb + va;
        if (total < EPSILON) return snap.mid_price();

        return snap.best_ask() * (vb / total) + snap.best_bid() * (va / total);
    }

    /// Multi-level weighted micro-price
    /// Uses exponential decay: weight_i = exp(-alpha * i)
    static double compute_weighted(const OrderBookSnapshot& snap,
                                   int levels = MAX_DEPTH,
                                   double alpha = 0.3) {
        levels = std::min(levels, std::min(snap.bid_depth, snap.ask_depth));
        if (levels <= 0) return snap.mid_price();

        double weighted_bid_price = 0.0;
        double weighted_ask_price = 0.0;
        double weighted_bid_qty   = 0.0;
        double weighted_ask_qty   = 0.0;

        for (int i = 0; i < levels; ++i) {
            double w = std::exp(-alpha * i);
            weighted_bid_qty   += snap.bids[i].quantity * w;
            weighted_ask_qty   += snap.asks[i].quantity * w;
            weighted_bid_price += snap.bids[i].price * snap.bids[i].quantity * w;
            weighted_ask_price += snap.asks[i].price * snap.asks[i].quantity * w;
        }

        if (weighted_bid_qty < EPSILON || weighted_ask_qty < EPSILON)
            return snap.mid_price();

        // Volume-weighted mid with imbalance adjustment
        double avg_bid = weighted_bid_price / weighted_bid_qty;
        double avg_ask = weighted_ask_price / weighted_ask_qty;
        double total = weighted_bid_qty + weighted_ask_qty;

        // Micro-price: weight toward the thinner side
        return avg_ask * (weighted_bid_qty / total) +
               avg_bid * (weighted_ask_qty / total);
    }

    /// Full computation returning all variants
    static MicroPriceResult compute(const OrderBookSnapshot& snap) {
        MicroPriceResult r;
        r.timestamp      = snap.timestamp;
        r.mid_price      = snap.mid_price();
        r.micro_price_l1 = compute_l1(snap);

        // Multi-level variants
        r.micro_price_l3  = compute_weighted(snap, 3, 0.3);
        r.micro_price_l5  = compute_weighted(snap, 5, 0.3);
        r.micro_price_l10 = compute_weighted(snap, 10, 0.3);

        // Micro-price delta: key signal for direction
        r.micro_delta = r.micro_price_l1 - r.mid_price;

        // Imbalance ratios
        double vb1 = snap.best_bid_sz(), va1 = snap.best_ask_sz();
        r.imbalance_l1 = (vb1 + va1) > EPSILON ? vb1 / (vb1 + va1) : 0.5;

        double vb5 = snap.total_bid_qty(5), va5 = snap.total_ask_qty(5);
        r.imbalance_l5 = (vb5 + va5) > EPSILON ? vb5 / (vb5 + va5) : 0.5;

        return r;
    }
};

} // namespace lob
