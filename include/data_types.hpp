#pragma once
/// ============================================================================
/// data_types.hpp — Core data structures for limit order book research
///
/// Design philosophy: cache-line aligned, zero-copy where possible,
/// SOA layout for vectorized feature computation.
/// ============================================================================

#include <array>
#include <cstdint>
#include <cmath>
#include <string>
#include <ostream>

namespace lob {

// ── Compile-time constants ──────────────────────────────────────────────────
constexpr int    MAX_DEPTH       = 10;      // L1–L10
constexpr double TICK_SIZE       = 0.25;    // ES futures tick
constexpr double EPSILON         = 1e-12;
constexpr int    NANOSEC_PER_SEC = 1'000'000'000;

// ── Timestamp: nanosecond precision (exchange time) ─────────────────────────
using Timestamp = int64_t;   // nanos since epoch

inline double ts_to_seconds(Timestamp t) {
    return static_cast<double>(t) / NANOSEC_PER_SEC;
}

inline Timestamp seconds_to_ts(double s) {
    return static_cast<Timestamp>(s * NANOSEC_PER_SEC);
}

// ── Price Level ─────────────────────────────────────────────────────────────
struct alignas(16) PriceLevel {
    double price    = 0.0;
    double quantity  = 0.0;   // total displayed size
    int32_t  order_count = 0; // number of resting orders (if available)
    int32_t  _pad        = 0;

    bool empty() const { return quantity < EPSILON; }

    bool operator==(const PriceLevel& o) const {
        return std::abs(price - o.price) < EPSILON &&
               std::abs(quantity - o.quantity) < EPSILON;
    }
    bool operator!=(const PriceLevel& o) const { return !(*this == o); }
};

static_assert(sizeof(PriceLevel) == 32, "PriceLevel must be 32 bytes");

// ── Order Book Snapshot (L1–L10) ────────────────────────────────────────────
struct OrderBookSnapshot {
    Timestamp timestamp = 0;
    uint64_t  sequence  = 0;   // exchange sequence number

    std::array<PriceLevel, MAX_DEPTH> bids{};  // bids[0] = best bid
    std::array<PriceLevel, MAX_DEPTH> asks{};  // asks[0] = best ask
    int bid_depth = 0;
    int ask_depth = 0;

    // ── Derived accessors ───────────────────────────────────────────────
    double best_bid()   const { return bid_depth > 0 ? bids[0].price    : 0.0; }
    double best_ask()   const { return ask_depth > 0 ? asks[0].price    : 0.0; }
    double best_bid_sz() const { return bid_depth > 0 ? bids[0].quantity : 0.0; }
    double best_ask_sz() const { return ask_depth > 0 ? asks[0].quantity : 0.0; }

    double mid_price() const {
        if (bid_depth > 0 && ask_depth > 0)
            return (bids[0].price + asks[0].price) * 0.5;
        return 0.0;
    }

    double spread() const {
        if (bid_depth > 0 && ask_depth > 0)
            return asks[0].price - bids[0].price;
        return 0.0;
    }

    double spread_bps() const {
        double mid = mid_price();
        return mid > EPSILON ? (spread() / mid) * 10000.0 : 0.0;
    }

    /// Total visible liquidity on one side up to `levels` deep
    double total_bid_qty(int levels = MAX_DEPTH) const {
        double s = 0.0;
        for (int i = 0; i < std::min(levels, bid_depth); ++i)
            s += bids[i].quantity;
        return s;
    }

    double total_ask_qty(int levels = MAX_DEPTH) const {
        double s = 0.0;
        for (int i = 0; i < std::min(levels, ask_depth); ++i)
            s += asks[i].quantity;
        return s;
    }

    /// Volume-weighted average price to sweep `qty` contracts
    double vwap_bid(double qty) const {
        double remaining = qty, cost = 0.0;
        for (int i = 0; i < bid_depth && remaining > EPSILON; ++i) {
            double fill = std::min(remaining, bids[i].quantity);
            cost += fill * bids[i].price;
            remaining -= fill;
        }
        return (qty - remaining) > EPSILON ? cost / (qty - remaining) : 0.0;
    }

    double vwap_ask(double qty) const {
        double remaining = qty, cost = 0.0;
        for (int i = 0; i < ask_depth && remaining > EPSILON; ++i) {
            double fill = std::min(remaining, asks[i].quantity);
            cost += fill * asks[i].price;
            remaining -= fill;
        }
        return (qty - remaining) > EPSILON ? cost / (qty - remaining) : 0.0;
    }
};

// ── Trade (Time & Sales) ────────────────────────────────────────────────────
enum class AggressorSide : uint8_t {
    BUY  = 0,   // buyer lifted the ask
    SELL = 1,   // seller hit the bid
    UNKNOWN = 2
};

struct Trade {
    Timestamp      timestamp = 0;
    uint64_t       sequence  = 0;
    double         price     = 0.0;
    double         quantity  = 0.0;
    AggressorSide  side      = AggressorSide::UNKNOWN;
};

// ── Order Book Delta (incremental update) ───────────────────────────────────
enum class UpdateAction : uint8_t {
    NEW    = 0,
    CHANGE = 1,
    DELETE = 2
};

enum class BookSide : uint8_t {
    BID = 0,
    ASK = 1
};

struct OrderBookDelta {
    Timestamp    timestamp = 0;
    uint64_t     sequence  = 0;
    UpdateAction action    = UpdateAction::CHANGE;
    BookSide     side      = BookSide::BID;
    int          level     = 0;   // 0-indexed depth level
    double       price     = 0.0;
    double       quantity  = 0.0;
};

// ── Feature Vector (fixed-size for ML pipeline) ─────────────────────────────
constexpr int NUM_FEATURES = 32;

struct FeatureVector {
    Timestamp timestamp = 0;
    std::array<double, NUM_FEATURES> values{};
    double    label     = 0.0;   // future return for supervised learning

    double& operator[](int i)       { return values[i]; }
    double  operator[](int i) const { return values[i]; }
};

// ── Feature indices (compile-time enum for readability) ─────────────────────
enum Feature : int {
    F_MID_PRICE          = 0,
    F_SPREAD             = 1,
    F_SPREAD_BPS         = 2,
    F_MICRO_PRICE        = 3,
    F_MICRO_PRICE_DELTA  = 4,   // micro_price - mid_price
    F_OFI_L1             = 5,   // order flow imbalance level 1
    F_OFI_L3             = 6,   // aggregated L1–L3
    F_OFI_L5             = 7,   // aggregated L1–L5
    F_OFI_L10            = 8,   // aggregated L1–L10
    F_BID_ASK_IMBALANCE  = 9,   // (Qb - Qa) / (Qb + Qa) at L1
    F_DEPTH_IMBALANCE_3  = 10,  // across 3 levels
    F_DEPTH_IMBALANCE_5  = 11,  // across 5 levels
    F_DEPTH_IMBALANCE_10 = 12,  // across 10 levels
    F_TRADE_IMBALANCE    = 13,  // net signed volume over window
    F_TRADE_ARRIVAL_RATE = 14,  // trades per second
    F_VOLUME_RATE        = 15,  // contracts per second
    F_BID_QUEUE_SIZE     = 16,
    F_ASK_QUEUE_SIZE     = 17,
    F_VWAP_SPREAD_5      = 18,  // vwap(5 lots) ask - bid
    F_VWAP_SPREAD_10     = 19,
    F_VWAP_SPREAD_25     = 20,
    F_BOOK_PRESSURE      = 21,  // weighted bid/ask imbalance
    F_CANCEL_RATE_BID    = 22,
    F_CANCEL_RATE_ASK    = 23,
    F_PRICE_MOMENTUM_1S  = 24,  // mid price return over 1s
    F_PRICE_MOMENTUM_5S  = 25,  // mid price return over 5s
    F_REALIZED_VOL_1S    = 26,
    F_REALIZED_VOL_5S    = 27,
    F_QUEUE_DEPLETION_BID = 28,
    F_QUEUE_DEPLETION_ASK = 29,
    F_MARKET_IMPACT_EST   = 30,
    F_LAMBDA_BUY          = 31, // Poisson arrival rate estimate
};

inline const char* feature_name(int idx) {
    static const char* names[NUM_FEATURES] = {
        "mid_price", "spread", "spread_bps", "micro_price", "micro_price_delta",
        "ofi_l1", "ofi_l3", "ofi_l5", "ofi_l10",
        "bid_ask_imb", "depth_imb_3", "depth_imb_5", "depth_imb_10",
        "trade_imb", "trade_arr_rate", "volume_rate",
        "bid_queue", "ask_queue",
        "vwap_spread_5", "vwap_spread_10", "vwap_spread_25",
        "book_pressure", "cancel_rate_bid", "cancel_rate_ask",
        "momentum_1s", "momentum_5s", "rvol_1s", "rvol_5s",
        "queue_depl_bid", "queue_depl_ask", "mkt_impact", "lambda_buy"
    };
    return (idx >= 0 && idx < NUM_FEATURES) ? names[idx] : "unknown";
}

} // namespace lob
