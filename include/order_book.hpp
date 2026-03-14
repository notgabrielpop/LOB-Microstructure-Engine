#pragma once
/// ============================================================================
/// order_book.hpp — Level-based order book with incremental updates
///
/// Maintains a clean L1–L10 snapshot and applies deltas.
/// Tracks previous state for OFI delta computation.
/// ============================================================================

#include "data_types.hpp"
#include "circular_buffer.hpp"
#include <algorithm>
#include <cstring>

namespace lob {

class OrderBook {
public:
    explicit OrderBook(size_t history_depth = 10000)
        : history_(history_depth) {}

    // ── Full snapshot update ────────────────────────────────────────────
    void on_snapshot(const OrderBookSnapshot& snap) {
        prev_ = current_;
        current_ = snap;
        has_prev_ = true;
        history_.push(current_);
    }

    // ── Incremental delta update ────────────────────────────────────────
    void on_delta(const OrderBookDelta& delta) {
        prev_ = current_;
        has_prev_ = true;

        current_.timestamp = delta.timestamp;
        current_.sequence  = delta.sequence;

        auto& levels = (delta.side == BookSide::BID) ? current_.bids : current_.asks;
        int&  depth  = (delta.side == BookSide::BID) ? current_.bid_depth : current_.ask_depth;

        switch (delta.action) {
        case UpdateAction::NEW:
        case UpdateAction::CHANGE:
            if (delta.level < MAX_DEPTH) {
                levels[delta.level].price    = delta.price;
                levels[delta.level].quantity = delta.quantity;
                depth = std::max(depth, delta.level + 1);
            }
            break;
        case UpdateAction::DELETE:
            if (delta.level < MAX_DEPTH) {
                // Shift levels up
                for (int i = delta.level; i < MAX_DEPTH - 1; ++i)
                    levels[i] = levels[i + 1];
                levels[MAX_DEPTH - 1] = PriceLevel{};
                if (depth > 0) --depth;
            }
            break;
        }

        history_.push(current_);
    }

    // ── Accessors ───────────────────────────────────────────────────────
    const OrderBookSnapshot& current()  const { return current_; }
    const OrderBookSnapshot& previous() const { return prev_; }
    bool  has_previous()                const { return has_prev_; }

    const CircularBuffer<OrderBookSnapshot>& history() const { return history_; }

    double mid_price()  const { return current_.mid_price(); }
    double spread()     const { return current_.spread(); }
    double best_bid()   const { return current_.best_bid(); }
    double best_ask()   const { return current_.best_ask(); }

    /// Compute book imbalance at level `n`:  (Σ Qbid - Σ Qask) / (Σ Qbid + Σ Qask)
    double depth_imbalance(int levels = 1) const {
        double qb = current_.total_bid_qty(levels);
        double qa = current_.total_ask_qty(levels);
        double total = qb + qa;
        return total > EPSILON ? (qb - qa) / total : 0.0;
    }

    /// Weighted book pressure: Σ Qi * exp(-α * i) for each side
    /// α controls decay rate — higher α means more weight on inside levels
    double book_pressure(double alpha = 0.5) const {
        double bid_press = 0.0, ask_press = 0.0;
        for (int i = 0; i < current_.bid_depth; ++i)
            bid_press += current_.bids[i].quantity * std::exp(-alpha * i);
        for (int i = 0; i < current_.ask_depth; ++i)
            ask_press += current_.asks[i].quantity * std::exp(-alpha * i);
        double total = bid_press + ask_press;
        return total > EPSILON ? (bid_press - ask_press) / total : 0.0;
    }

private:
    OrderBookSnapshot current_{};
    OrderBookSnapshot prev_{};
    bool              has_prev_ = false;
    CircularBuffer<OrderBookSnapshot> history_;
};

} // namespace lob
