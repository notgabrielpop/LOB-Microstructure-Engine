/// ============================================================================
/// main.cpp — Order Book Microstructure Research System
///
/// End-to-end demonstration:
///   1. Generates realistic synthetic L1–L10 order book data (ES futures)
///   2. Computes OFI, micro-price, and 32-dimensional feature vectors
///   3. Trains return predictors for 1–5 second horizons
///   4. Trains queue depletion logistic regression model
///   5. Calibrates market impact model
///   6. Prints comprehensive research report
///
/// In production, replace the synthetic data generator with a real feed
/// handler (CME MDP 3.0, ITCH, etc.)
/// ============================================================================

#include "data_types.hpp"
#include "order_book.hpp"
#include "ofi.hpp"
#include "micro_price.hpp"
#include "trade_tracker.hpp"
#include "feature_engine.hpp"
#include "return_predictor.hpp"
#include "queue_depletion.hpp"
#include "market_impact.hpp"
#include "logistic_regression.hpp"
#include "linear_regression.hpp"
#include "circular_buffer.hpp"

#include <random>
#include <cstdio>
#include <cmath>
#include <chrono>
#include <vector>
#include <algorithm>

using namespace lob;

// ── RNG helpers ─────────────────────────────────────────────────────────
static std::mt19937 g_rng(54321);
static std::normal_distribution<double> g_normal(0.0, 1.0);
static std::uniform_real_distribution<double> g_uniform(0.0, 1.0);

// ═══════════════════════════════════════════════════════════════════════════
// Synthetic Market Data Generator
// ═══════════════════════════════════════════════════════════════════════════
class SyntheticMarketGenerator {
public:
    SyntheticMarketGenerator(double initial_mid = 5000.0,
                             double tick_size = 0.25,
                             uint32_t seed = 42)
        : mid_(initial_mid), tick_(tick_size), rng_(seed),
          normal_(0.0, 1.0), uniform_(0.0, 1.0), poisson_trade_(5.0),
          poisson_cancel_(3.0) {}

    /// Generate a full L1–L10 snapshot
    OrderBookSnapshot generate_snapshot(Timestamp ts) {
        OrderBookSnapshot snap;
        snap.timestamp = ts;
        snap.sequence  = seq_++;

        // Evolve mid-price: mean-reverting random walk
        double innovation = normal_(rng_) * volatility_;
        double reversion  = -mean_rev_speed_ * (mid_ - fair_value_);
        mid_ += innovation + reversion;

        // Ensure mid is on tick grid
        mid_ = std::round(mid_ / tick_) * tick_;

        double half_spread = tick_ * (1.0 + uniform_(rng_) * 0.5);
        double best_bid = mid_ - half_spread;
        double best_ask = mid_ + half_spread;

        snap.bid_depth = MAX_DEPTH;
        snap.ask_depth = MAX_DEPTH;

        for (int i = 0; i < MAX_DEPTH; ++i) {
            // Bid side: deeper levels have more liquidity (realistic)
            double bid_base_qty = base_qty_ * (1.0 + i * 0.3);
            double bid_noise = bid_base_qty * 0.4 * normal_(rng_);
            snap.bids[i].price    = best_bid - i * tick_;
            snap.bids[i].quantity = std::max(1.0, bid_base_qty + bid_noise);
            snap.bids[i].order_count = static_cast<int>(snap.bids[i].quantity / 3.0) + 1;

            // Ask side
            double ask_base_qty = base_qty_ * (1.0 + i * 0.3);
            double ask_noise = ask_base_qty * 0.4 * normal_(rng_);
            snap.asks[i].price    = best_ask + i * tick_;
            snap.asks[i].quantity = std::max(1.0, ask_base_qty + ask_noise);
            snap.asks[i].order_count = static_cast<int>(snap.asks[i].quantity / 3.0) + 1;
        }

        // Introduce asymmetry (creates directional signal)
        if (uniform_(rng_) > 0.5) {
            // Bullish microstructure: more bids than asks
            double imb = 1.0 + 0.5 * uniform_(rng_);
            for (int i = 0; i < 3; ++i)
                snap.bids[i].quantity *= imb;
            directional_bias_ = 0.02;
        } else {
            // Bearish
            double imb = 1.0 + 0.5 * uniform_(rng_);
            for (int i = 0; i < 3; ++i)
                snap.asks[i].quantity *= imb;
            directional_bias_ = -0.02;
        }

        // Apply directional bias to future mid (for label generation)
        fair_value_ = mid_ + directional_bias_;

        return snap;
    }

    /// Generate trades between snapshots
    std::vector<Trade> generate_trades(Timestamp start, Timestamp end,
                                       const OrderBookSnapshot& snap) {
        std::vector<Trade> trades;
        int n_trades = poisson_trade_(rng_);

        for (int i = 0; i < n_trades; ++i) {
            Trade t;
            t.timestamp = start + (end - start) * i / std::max(n_trades, 1);
            t.sequence  = seq_++;

            // Determine side based on bias + randomness
            double p_buy = 0.5 + directional_bias_ * 5.0;
            t.side = uniform_(rng_) < p_buy ? AggressorSide::BUY : AggressorSide::SELL;

            if (t.side == AggressorSide::BUY) {
                t.price = snap.best_ask();
                t.quantity = std::max(1.0, std::round(base_qty_ * 0.3 *
                             (1.0 + uniform_(rng_))));
            } else {
                t.price = snap.best_bid();
                t.quantity = std::max(1.0, std::round(base_qty_ * 0.3 *
                             (1.0 + uniform_(rng_))));
            }

            trades.push_back(t);
        }
        return trades;
    }

    /// Check if the best bid queue was depleted (for label generation)
    bool check_queue_depletion(const OrderBookSnapshot& prev,
                                const OrderBookSnapshot& curr,
                                BookSide side) {
        if (side == BookSide::BID) {
            return curr.best_bid() < prev.best_bid() - EPSILON;
        } else {
            return curr.best_ask() > prev.best_ask() + EPSILON;
        }
    }

    double current_mid() const { return mid_; }

    void set_volatility(double vol) { volatility_ = vol; }
    void set_base_quantity(double qty) { base_qty_ = qty; }

private:
    double   mid_;
    double   tick_;
    double   fair_value_ = 5000.0;
    double   volatility_ = 0.10;      // per-update volatility
    double   mean_rev_speed_ = 0.01;
    double   base_qty_ = 50.0;
    double   directional_bias_ = 0.0;
    uint64_t seq_ = 0;

    std::mt19937 rng_;
    std::normal_distribution<double>  normal_;
    std::uniform_real_distribution<double> uniform_;
    std::poisson_distribution<int>    poisson_trade_;
    std::poisson_distribution<int>    poisson_cancel_;
};

// ═══════════════════════════════════════════════════════════════════════════
// Research Simulation
// ═══════════════════════════════════════════════════════════════════════════

void print_separator(const char* title) {
    std::printf("\n");
    for (int i = 0; i < 72; ++i) std::printf("=");
    std::printf("\n  %s\n", title);
    for (int i = 0; i < 72; ++i) std::printf("=");
    std::printf("\n");
}

void print_snapshot(const OrderBookSnapshot& snap) {
    std::printf("\n  Timestamp: %lld ns  |  Seq: %llu\n",
               static_cast<long long>(snap.timestamp),
               static_cast<unsigned long long>(snap.sequence));
    std::printf("  Mid: %.2f  |  Spread: %.2f (%.1f bps)\n",
               snap.mid_price(), snap.spread(), snap.spread_bps());

    std::printf("\n  %-6s  %10s  %10s  ||  %-6s  %10s  %10s\n",
               "Level", "Bid Px", "Bid Qty", "Level", "Ask Px", "Ask Qty");
    std::printf("  %-6s  %10s  %10s  ||  %-6s  %10s  %10s\n",
               "-----", "------", "-------", "-----", "------", "-------");

    int depth = std::min(snap.bid_depth, snap.ask_depth);
    for (int i = 0; i < std::min(depth, 10); ++i) {
        std::printf("  L%-5d  %10.2f  %10.1f  ||  L%-5d  %10.2f  %10.1f\n",
                   i + 1, snap.bids[i].price, snap.bids[i].quantity,
                   i + 1, snap.asks[i].price, snap.asks[i].quantity);
    }
}

void print_ofi(const OFIResult& ofi) {
    std::printf("\n  OFI:  L1=%.2f  L3=%.2f  L5=%.2f  L10=%.2f\n",
               ofi.ofi_l1, ofi.ofi_l3, ofi.ofi_l5, ofi.ofi_l10);
    std::printf("  Per-level: ");
    for (int i = 0; i < 5; ++i) std::printf("[L%d: %.1f] ", i + 1, ofi.ofi_per_level[i]);
    std::printf("\n");
}

void print_micro_price(const MicroPriceResult& mp) {
    std::printf("\n  Micro-Price Analysis:\n");
    std::printf("    Mid:          %.4f\n", mp.mid_price);
    std::printf("    Micro (L1):   %.4f  (delta: %+.4f)\n",
               mp.micro_price_l1, mp.micro_delta);
    std::printf("    Micro (L5):   %.4f\n", mp.micro_price_l5);
    std::printf("    Micro (L10):  %.4f\n", mp.micro_price_l10);
    std::printf("    Imbalance L1: %.4f  L5: %.4f\n",
               mp.imbalance_l1, mp.imbalance_l5);
}

void print_features(const FeatureVector& fv) {
    std::printf("\n  Feature Vector (%d features):\n", NUM_FEATURES);
    for (int i = 0; i < NUM_FEATURES; ++i) {
        if (std::abs(fv[i]) > EPSILON) {
            std::printf("    [%2d] %-20s = %12.6f\n", i, feature_name(i), fv[i]);
        }
    }
}

int main() {
    auto wall_start = std::chrono::high_resolution_clock::now();

    print_separator("ORDER BOOK MICROSTRUCTURE RESEARCH SYSTEM");
    std::printf("  Initializing synthetic ES futures market...\n");

    // ── Configuration ───────────────────────────────────────────────────
    constexpr int    NUM_UPDATES      = 50000;
    constexpr int    WARMUP_UPDATES   = 1000;
    constexpr int    UPDATE_INTERVAL_NS = 100'000'000; // 100ms between snapshots
    constexpr double INITIAL_MID      = 5000.0;

    // ── Initialize components ───────────────────────────────────────────
    SyntheticMarketGenerator generator(INITIAL_MID, TICK_SIZE, 12345);
    generator.set_volatility(0.08);
    generator.set_base_quantity(50.0);

    OrderBook          book(NUM_UPDATES);
    OrderFlowImbalance ofi_calc(NUM_UPDATES);
    TradeTracker       trade_tracker(NUM_UPDATES * 5);
    FeatureEngine      feature_engine(NUM_UPDATES);
    ReturnPredictor    return_predictor;
    QueueDepletionModel queue_model;
    MarketImpactModel  impact_model;

    // Data collection for batch training
    std::vector<FeatureVector> all_features;
    all_features.reserve(NUM_UPDATES);

    // Queue depletion training data
    std::vector<QueueDepletionInput> qd_bid_inputs, qd_ask_inputs;
    std::vector<double> qd_bid_labels, qd_ask_labels;

    // Market impact training data
    std::vector<std::vector<double>> mi_features;
    std::vector<double> mi_labels;

    print_separator("PHASE 1: DATA GENERATION & FEATURE EXTRACTION");
    std::printf("  Generating %d market updates (%.1f seconds of market data)...\n",
               NUM_UPDATES,
               static_cast<double>(NUM_UPDATES) * UPDATE_INTERVAL_NS / 1e9);

    Timestamp ts = 1'000'000'000'000LL; // start at 1000 seconds

    for (int i = 0; i < NUM_UPDATES; ++i) {
        ts += UPDATE_INTERVAL_NS;

        // Generate and process snapshot
        auto snap = generator.generate_snapshot(ts);
        book.on_snapshot(snap);

        // Generate and process trades
        auto trades = generator.generate_trades(
            ts - UPDATE_INTERVAL_NS, ts, snap);
        for (const auto& t : trades) {
            trade_tracker.on_trade(t);
        }

        // Compute OFI (requires previous snapshot)
        OFIResult ofi_result;
        if (book.has_previous()) {
            ofi_result = ofi_calc.compute(book.previous(), book.current());
        }

        // Extract features
        auto fv = feature_engine.extract(book, ofi_calc, trade_tracker, ts);

        // Label with future return (using next snapshot's mid as proxy)
        // In production, you'd look ahead by the actual horizon
        if (i >= 10) {
            // Look back and label the feature vector from 10 updates ago
            // (10 * 100ms = 1 second horizon)
            auto& past_fv = all_features[all_features.size() >= 10 ?
                            all_features.size() - 10 : 0];
            FeatureEngine::label_return(past_fv, snap.mid_price(), 1000);
        }

        all_features.push_back(fv);

        // ── Collect queue depletion labels ───────────────────────────────
        if (book.has_previous() && i > WARMUP_UPDATES) {
            auto trade_stats = trade_tracker.compute_stats(ts, seconds_to_ts(1.0));

            QueueDepletionInput qd_input;
            qd_input.queue_size         = snap.best_bid_sz();
            qd_input.trade_arrival_rate = trade_stats.lambda_sell;
            qd_input.cancel_rate        = 2.0 + std::abs(g_normal(g_rng));
            qd_input.queue_imbalance    = book.depth_imbalance(1);
            qd_input.depth_imbalance    = book.depth_imbalance(5);
            qd_input.ofi                = ofi_result.ofi_l1;
            qd_input.spread_ticks       = snap.spread() / TICK_SIZE;
            qd_input.trade_imbalance    = trade_stats.trade_imbalance;
            qd_input.micro_delta        = fv[F_MICRO_PRICE_DELTA];
            qd_input.momentum           = fv[F_PRICE_MOMENTUM_1S];
            qd_input.volume_rate        = trade_stats.volume_rate;
            qd_input.order_count        = snap.bids[0].order_count;

            bool bid_depleted = generator.check_queue_depletion(
                book.previous(), book.current(), BookSide::BID);

            qd_bid_inputs.push_back(qd_input);
            qd_bid_labels.push_back(bid_depleted ? 1.0 : 0.0);

            // Ask side
            QueueDepletionInput qd_ask = qd_input;
            qd_ask.queue_size = snap.best_ask_sz();
            qd_ask.trade_arrival_rate = trade_stats.lambda_buy;
            qd_ask.queue_imbalance = -qd_input.queue_imbalance;
            qd_ask.ofi = -ofi_result.ofi_l1;

            bool ask_depleted = generator.check_queue_depletion(
                book.previous(), book.current(), BookSide::ASK);

            qd_ask_inputs.push_back(qd_ask);
            qd_ask_labels.push_back(ask_depleted ? 1.0 : 0.0);

            // Market impact training data (simulated executions)
            if (i % 50 == 0) {
                double order_sz = 5.0 + g_uniform(g_rng) * 20.0;
                double vol = fv[F_REALIZED_VOL_1S] > 0 ? fv[F_REALIZED_VOL_1S] : 0.001;
                double avg_vol = trade_stats.volume_rate > 0 ? trade_stats.volume_rate : 10.0;
                double depth = snap.total_bid_qty(5);

                auto mi_feat = std::vector<double>{
                    std::log(order_sz + 1.0),
                    snap.spread_bps(),
                    vol,
                    order_sz / std::max(avg_vol, 1.0),
                    order_sz / std::max(depth, 1.0),
                    book.depth_imbalance(5),
                    std::log(avg_vol + 1.0)
                };
                // Simulated impact: roughly proportional to order_sz / depth
                double simulated_impact = snap.spread() * 0.5 *
                    (1.0 + order_sz / std::max(depth, 1.0));
                bool exceeds_tick = simulated_impact > TICK_SIZE;

                mi_features.push_back(mi_feat);
                mi_labels.push_back(exceeds_tick ? 1.0 : 0.0);
            }
        }

        // Print progress
        if (i == 0 || i == 4 || (i + 1) % 10000 == 0 || i == NUM_UPDATES - 1) {
            std::printf("  [%5d/%d] mid=%.2f spread=%.2f ofi_l1=%+.1f micro_delta=%+.4f\n",
                       i + 1, NUM_UPDATES,
                       snap.mid_price(), snap.spread(),
                       ofi_result.ofi_l1, fv[F_MICRO_PRICE_DELTA]);
        }
    }

    // ── Show detailed output for last snapshot ──────────────────────────
    print_separator("PHASE 2: DETAILED SNAPSHOT ANALYSIS");

    std::printf("\n  Latest Order Book State:\n");
    print_snapshot(book.current());

    if (ofi_calc.history().size() > 0) {
        print_ofi(ofi_calc.history().back());
    }

    auto mp = MicroPriceCalculator::compute(book.current());
    print_micro_price(mp);

    if (!all_features.empty()) {
        std::printf("\n  Latest Feature Vector:");
        print_features(all_features.back());
    }

    // ═════════════════════════════════════════════════════════════════════
    // PHASE 3: Model Training
    // ═════════════════════════════════════════════════════════════════════
    print_separator("PHASE 3: MODEL TRAINING");

    // ── 3a. Return Prediction Models ────────────────────────────────────
    std::printf("\n  Training return prediction models...\n");

    // Create labeled datasets for each horizon
    // Horizon index: 0=1s (10 updates), 1=2s (20), 2=3s (30), 3=5s (50)
    int horizon_lookbacks[] = {10, 20, 30, 50};

    for (int h = 0; h < ReturnPredictor::NUM_HORIZONS; ++h) {
        int lookback = horizon_lookbacks[h];
        std::vector<FeatureVector> labeled;

        for (int i = WARMUP_UPDATES; i + lookback < static_cast<int>(all_features.size()); ++i) {
            FeatureVector fv = all_features[i];
            double future_mid = all_features[i + lookback][F_MID_PRICE];
            double current_mid = fv[F_MID_PRICE];
            if (current_mid > EPSILON) {
                fv.label = (future_mid - current_mid) / current_mid * 10000.0;
                labeled.push_back(fv);
            }
        }

        std::printf("    Horizon %dms: %zu labeled samples\n",
                   ReturnPredictor::HORIZONS_MS[h],
                   labeled.size());

        return_predictor.train(labeled, h);
    }

    return_predictor.print_report();

    // ── 3b. Queue Depletion Model ───────────────────────────────────────
    std::printf("\n  Training queue depletion models...\n");
    std::printf("    Bid samples: %zu (depletion rate: %.1f%%)\n",
               qd_bid_labels.size(),
               100.0 * std::count(qd_bid_labels.begin(), qd_bid_labels.end(), 1.0) /
               std::max(qd_bid_labels.size(), size_t(1)));
    std::printf("    Ask samples: %zu (depletion rate: %.1f%%)\n",
               qd_ask_labels.size(),
               100.0 * std::count(qd_ask_labels.begin(), qd_ask_labels.end(), 1.0) /
               std::max(qd_ask_labels.size(), size_t(1)));

    auto qd_result = queue_model.fit(qd_bid_inputs, qd_bid_labels,
                                     qd_ask_inputs, qd_ask_labels);

    std::printf("    Bid model: %d iters, loss=%.6f, converged=%s\n",
               qd_result.bid_result.iterations,
               qd_result.bid_result.final_loss,
               qd_result.bid_result.converged ? "yes" : "no");
    std::printf("    Ask model: %d iters, loss=%.6f, converged=%s\n",
               qd_result.ask_result.iterations,
               qd_result.ask_result.final_loss,
               qd_result.ask_result.converged ? "yes" : "no");

    // Evaluate
    auto bid_metrics = queue_model.evaluate_bid(qd_bid_inputs, qd_bid_labels);
    auto ask_metrics = queue_model.evaluate_ask(qd_ask_inputs, qd_ask_labels);

    std::printf("\n  Queue Depletion Model Evaluation:\n");
    std::printf("    Bid - Acc: %.4f  Prec: %.4f  Rec: %.4f  F1: %.4f  AUC: %.4f\n",
               bid_metrics.accuracy, bid_metrics.precision,
               bid_metrics.recall, bid_metrics.f1, bid_metrics.auc_approx);
    std::printf("    Ask - Acc: %.4f  Prec: %.4f  Rec: %.4f  F1: %.4f  AUC: %.4f\n",
               ask_metrics.accuracy, ask_metrics.precision,
               ask_metrics.recall, ask_metrics.f1, ask_metrics.auc_approx);

    queue_model.print_report();

    // ── 3c. Market Impact Model ─────────────────────────────────────────
    std::printf("\n  Training market impact threshold model...\n");
    std::printf("    Execution samples: %zu\n", mi_features.size());

    if (!mi_features.empty()) {
        impact_model.train_threshold_model(mi_features, mi_labels);

        // Set reasonable default params for ES
        impact_model.set_params(0.1, 0.5, 0.0001);
    }

    impact_model.print_report();

    // ═════════════════════════════════════════════════════════════════════
    // PHASE 4: Live Prediction Demo
    // ═════════════════════════════════════════════════════════════════════
    print_separator("PHASE 4: LIVE PREDICTION DEMONSTRATION");

    // Generate a few more snapshots and show predictions
    std::printf("\n  Generating 10 live predictions...\n\n");

    for (int i = 0; i < 10; ++i) {
        ts += UPDATE_INTERVAL_NS;
        auto snap = generator.generate_snapshot(ts);
        book.on_snapshot(snap);

        if (book.has_previous()) {
            ofi_calc.compute(book.previous(), book.current());
        }

        auto trades = generator.generate_trades(
            ts - UPDATE_INTERVAL_NS, ts, snap);
        for (const auto& t : trades)
            trade_tracker.on_trade(t);

        auto fv = feature_engine.extract(book, ofi_calc, trade_tracker, ts);
        auto pred = return_predictor.predict(fv);

        // Queue depletion prediction
        auto trade_stats = trade_tracker.compute_stats(ts, seconds_to_ts(1.0));
        QueueDepletionInput qd_in;
        qd_in.queue_size = snap.best_bid_sz();
        qd_in.trade_arrival_rate = trade_stats.lambda_sell;
        qd_in.cancel_rate = 2.5;
        qd_in.queue_imbalance = book.depth_imbalance(1);
        qd_in.depth_imbalance = book.depth_imbalance(5);
        qd_in.ofi = fv[F_OFI_L1];
        qd_in.spread_ticks = snap.spread() / TICK_SIZE;
        qd_in.trade_imbalance = trade_stats.trade_imbalance;
        qd_in.micro_delta = fv[F_MICRO_PRICE_DELTA];
        qd_in.momentum = fv[F_PRICE_MOMENTUM_1S];
        qd_in.volume_rate = trade_stats.volume_rate;
        qd_in.order_count = snap.bids[0].order_count;

        double p_bid_depl = queue_model.predict_bid_depletion(qd_in);
        double p_ask_depl = queue_model.predict_ask_depletion(qd_in);

        // Market impact estimate
        auto mi = impact_model.estimate(
            10.0, snap.mid_price(), snap.spread(),
            fv[F_REALIZED_VOL_1S] > 0 ? fv[F_REALIZED_VOL_1S] : 0.001,
            trade_stats.volume_rate > 0 ? trade_stats.volume_rate : 10.0,
            snap.total_bid_qty(5),
            book.depth_imbalance(5),
            true);

        std::printf("  [%d] Mid=%.2f | Pred: 1s=%+.2f 2s=%+.2f 5s=%+.2f bps | "
                   "Dir=%s | QDepl(b/a)=%.1f%%/%.1f%% | MI=%.3f bps\n",
                   i + 1, snap.mid_price(),
                   pred.predicted_return_1s,
                   pred.predicted_return_2s,
                   pred.predicted_return_5s,
                   pred.signal_direction > 0 ? "BUY " :
                   pred.signal_direction < 0 ? "SELL" : "FLAT",
                   p_bid_depl * 100.0, p_ask_depl * 100.0,
                   mi.impact_cost_bps);
    }

    // ═════════════════════════════════════════════════════════════════════
    // PHASE 5: Research Summary
    // ═════════════════════════════════════════════════════════════════════
    print_separator("RESEARCH SUMMARY");

    auto wall_end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(wall_end - wall_start).count();

    std::printf("\n  Simulation Statistics:\n");
    std::printf("    Total updates processed: %d\n", NUM_UPDATES + 10);
    std::printf("    Feature vectors generated: %zu\n", all_features.size() + 10);
    std::printf("    Book snapshots in history: %zu\n", book.history().size());
    std::printf("    OFI computations: %zu\n", ofi_calc.history().size());
    std::printf("    Total wall time: %.3f seconds\n", elapsed);
    std::printf("    Throughput: %.0f updates/sec\n",
               (NUM_UPDATES + 10) / elapsed);

    std::printf("\n  Key Findings:\n");
    for (int h = 0; h < ReturnPredictor::NUM_HORIZONS; ++h) {
        const auto& s = return_predictor.stats(h);
        std::printf("    %dms horizon: R²=%.6f\n",
                   ReturnPredictor::HORIZONS_MS[h], s.r_squared);
    }

    std::printf("    Queue depletion bid AUC: %.4f\n", bid_metrics.auc_approx);
    std::printf("    Queue depletion ask AUC: %.4f\n", ask_metrics.auc_approx);

    std::printf("\n  System ready for production feed integration.\n");
    std::printf("  Replace SyntheticMarketGenerator with CME MDP 3.0 / ITCH handler.\n\n");

    return 0;
}

