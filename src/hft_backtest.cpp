/// ============================================================================
/// hft_backtest.cpp — CLI-driven HFT backtest engine for hyperparameter search
///
/// Accepts command-line parameters for grid search optimization.
/// Outputs machine-scrapable "Final PnL:" and "Sharpe:" lines.
/// 100% zero-allocation hot path.
///
/// Usage:
///   ./hft_backtest --data <csv> --gamma <double> --k <double> --alpha_weight <double>
///
/// Example:
///   ./hft_backtest --data data/BTCUSDT-bookDepth-2024-03-01.csv \
///                  --gamma 0.05 --k 1.5 --alpha_weight 1.5
/// ============================================================================

#include "data_types.hpp"
#include "binance_parser.hpp"
#include "order_book.hpp"
#include "ofi.hpp"
#include "micro_price.hpp"
#include "trade_tracker.hpp"
#include "feature_engine.hpp"
#include "return_predictor.hpp"
#include "queue_depletion.hpp"
#include "market_impact.hpp"
#include "execution_engine.hpp"
#include "circular_buffer.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>

using namespace lob;

// ═════════════════════════════════════════════════════════════════════════════
// Lightweight CLI parser — zero dependencies, no getopt required
// ═════════════════════════════════════════════════════════════════════════════

struct BacktestConfig {
    const char* data_path       = "data/BTCUSDT-bookDepth-2024-03-01.csv";
    double      gamma           = 0.01;
    double      k               = 1.5;
    double      alpha_weight    = 1.0;
    double      toxic_threshold = 0.0;   // alpha circuit breaker (ticks), 0=disabled
    bool        verbose         = false;
};

static bool streq(const char* a, const char* b) {
    return std::strcmp(a, b) == 0;
}

static BacktestConfig parse_args(int argc, char* argv[]) {
    BacktestConfig cfg;

    for (int i = 1; i < argc; ++i) {
        if (streq(argv[i], "--data") && i + 1 < argc) {
            cfg.data_path = argv[++i];
        } else if (streq(argv[i], "--gamma") && i + 1 < argc) {
            cfg.gamma = std::atof(argv[++i]);
        } else if (streq(argv[i], "--k") && i + 1 < argc) {
            cfg.k = std::atof(argv[++i]);
        } else if (streq(argv[i], "--alpha_weight") && i + 1 < argc) {
            cfg.alpha_weight = std::atof(argv[++i]);
        } else if (streq(argv[i], "--toxic_threshold") && i + 1 < argc) {
            cfg.toxic_threshold = std::atof(argv[++i]);
        } else if (streq(argv[i], "--verbose") || streq(argv[i], "-v")) {
            cfg.verbose = true;
        } else if (streq(argv[i], "--help") || streq(argv[i], "-h")) {
            std::printf("Usage: %s [OPTIONS]\n\n", argv[0]);
            std::printf("Options:\n");
            std::printf("  --data <path>          CSV data file path\n");
            std::printf("  --gamma <double>       AS risk aversion (default: 0.01)\n");
            std::printf("  --k <double>           AS liquidity/arrival param (default: 1.5)\n");
            std::printf("  --alpha_weight <double> ML signal multiplier (default: 1.0)\n");
            std::printf("  --toxic_threshold <double> Alpha circuit breaker in ticks (default: 0=off)\n");
            std::printf("  --verbose, -v          Print detailed output\n");
            std::printf("  --help, -h             Show this help\n");
            std::exit(0);
        }
    }

    return cfg;
}

// ═════════════════════════════════════════════════════════════════════════════
// Per-tick P&L tracking for Sharpe computation (stack-allocated ring buffer)
// ═════════════════════════════════════════════════════════════════════════════

struct PnLTracker {
    static constexpr int MAX_TICKS = 100000;

    double pnl_series[MAX_TICKS];   // mark-to-market P&L at each tick
    double returns[MAX_TICKS];      // tick-to-tick P&L changes
    int    count          = 0;
    double prev_total_pnl = 0.0;

    void record(double total_pnl) {
        if (count < MAX_TICKS) {
            pnl_series[count] = total_pnl;
            double ret = total_pnl - prev_total_pnl;
            returns[count] = ret;
            prev_total_pnl = total_pnl;
            ++count;
        }
    }

    /// Compute annualised Sharpe ratio
    /// Assumes each tick is ~30 seconds (Binance depth snapshot interval)
    double sharpe(double tick_interval_sec = 30.0) const {
        if (count < 2) return 0.0;

        // Mean return per tick
        double sum = 0.0;
        for (int i = 1; i < count; ++i) sum += returns[i];
        double mean = sum / (count - 1);

        // Variance
        double var = 0.0;
        for (int i = 1; i < count; ++i) {
            double d = returns[i] - mean;
            var += d * d;
        }
        var /= (count - 2);  // Bessel's correction

        double std_dev = std::sqrt(var);
        if (std_dev < 1e-15) return mean > 0 ? 999.0 : (mean < 0 ? -999.0 : 0.0);

        // Sharpe per tick, annualised
        double ticks_per_year = (365.25 * 24 * 3600) / tick_interval_sec;
        double sharpe_per_tick = mean / std_dev;
        return sharpe_per_tick * std::sqrt(ticks_per_year);
    }

    double final_pnl() const {
        return count > 0 ? pnl_series[count - 1] : 0.0;
    }

    double max_drawdown() const {
        double peak = 0.0, max_dd = 0.0;
        for (int i = 0; i < count; ++i) {
            if (pnl_series[i] > peak) peak = pnl_series[i];
            double dd = peak - pnl_series[i];
            if (dd > max_dd) max_dd = dd;
        }
        return max_dd;
    }
};

// ═════════════════════════════════════════════════════════════════════════════
// Main backtest
// ═════════════════════════════════════════════════════════════════════════════

int main(int argc, char* argv[]) {
    BacktestConfig cfg = parse_args(argc, argv);

    if (cfg.verbose) {
        std::printf("Config: data=%s gamma=%.6f k=%.4f alpha_weight=%.4f toxic=%.2f\n",
                   cfg.data_path, cfg.gamma, cfg.k, cfg.alpha_weight, cfg.toxic_threshold);
    }

    // ── Open data file ──────────────────────────────────────────────────
    BinanceMmapParser parser;
    if (!parser.open(cfg.data_path)) {
        std::fprintf(stderr, "ERROR: Cannot open %s\n", cfg.data_path);
        std::printf("Final PnL: 0.00\n");
        std::printf("Sharpe: 0.00\n");
        return 1;
    }

    // ── Cold-path initialization ────────────────────────────────────────
    OrderBook           book(5000);
    OrderFlowImbalance  ofi_calc(5000);
    TradeTracker        trade_tracker(10000);
    FeatureEngine       feature_engine(5000);
    ReturnPredictor     return_predictor;
    QueueDepletionModel queue_model;
    MarketImpactModel   impact_model;
    impact_model.set_params(0.1, 0.5, 0.0001);

    // Configure execution engine with CLI parameters
    ExecutionEngine exec_engine;
    {
        ASParams as;
        as.gamma         = cfg.gamma;
        as.k             = cfg.k;
        as.T             = 300.0;         // 5-minute effective horizon (recalibrate)
        as.max_inventory = 10;
        as.tick_size     = 0.10;
        exec_engine.set_as_params(as);

        // Alpha weights: base weights scaled by the alpha_weight multiplier
        AlphaParams ap;
        ap.ofi_weight      = 0.01  * cfg.alpha_weight;
        ap.micro_weight    = 0.30  * cfg.alpha_weight;
        ap.pred_weight     = 0.20  * cfg.alpha_weight;
        ap.momentum_weight = 0.02  * cfg.alpha_weight;
        ap.max_alpha_ticks = 3.0;     // clamp alpha to 3 ticks max
        exec_engine.set_alpha_params(ap);

        ExecutionParams ep;
        ep.queue_depl_threshold  = 0.85;
        ep.alpha_take_threshold  = 2.0;  // need 2 ticks alpha to trigger take
        ep.min_spread_ticks      = 1.0;
        ep.max_spread_ticks      = 50.0; // let AS formula determine spread
        ep.lot_size              = 0.01;
        ep.toxic_threshold       = cfg.toxic_threshold;
        exec_engine.set_exec_params(ep);

        // Binance VIP/MM fee tier
        FeeParams fp;
        fp.maker_rebate_bps = -0.2;   // earn 0.2 bps on maker fills
        fp.taker_fee_bps    =  1.5;   // pay 1.5 bps on taker fills
        exec_engine.set_fee_params(fp);
    }

    // P&L tracker (stack-allocated)
    static PnLTracker pnl_tracker;  // static to keep off the small stack

    // ── Hot-path backtest loop ──────────────────────────────────────────
    OrderBookSnapshot snap;
    uint64_t tick_count = 0;

    while (parser.next_snapshot(snap)) {
        book.on_snapshot(snap);

        OFIResult ofi_result{};
        if (book.has_previous())
            ofi_result = ofi_calc.compute(book.previous(), book.current());

        auto fv = feature_engine.extract(book, ofi_calc, trade_tracker,
                                         snap.timestamp);

        auto pred = return_predictor.predict(fv);

        QueueDepletionInput qd_in;
        qd_in.queue_size         = snap.best_bid_sz();
        qd_in.trade_arrival_rate = 5.0;
        qd_in.cancel_rate        = 2.0;
        qd_in.queue_imbalance    = book.depth_imbalance(1);
        qd_in.depth_imbalance    = book.depth_imbalance(5);
        qd_in.ofi                = ofi_result.ofi_l1;
        qd_in.spread_ticks       = snap.spread() / 0.10;
        qd_in.trade_imbalance    = fv[F_TRADE_IMBALANCE];
        qd_in.micro_delta        = fv[F_MICRO_PRICE_DELTA];
        qd_in.momentum           = fv[F_PRICE_MOMENTUM_1S];
        qd_in.volume_rate        = fv[F_VOLUME_RATE];
        qd_in.order_count        = snap.bids[0].order_count;

        double p_bid_depl = queue_model.predict_bid_depletion(qd_in);
        double p_ask_depl = queue_model.predict_ask_depletion(qd_in);

        if (tick_count == 0) exec_engine.start_session(snap.timestamp, 86400.0);

        auto decision = exec_engine.on_tick(
            snap, fv, ofi_result, pred,
            p_bid_depl, p_ask_depl, snap.timestamp);

        exec_engine.simulate_fills(decision, snap, snap.timestamp);

        // Track P&L: realized + unrealized (mark inventory to mid)
        double unrealized = exec_engine.inventory() *
                            (snap.mid_price() - decision.reservation_price +
                             decision.inventory_skew);
        double total_pnl = exec_engine.stats().realized_pnl + decision.inventory_pnl;

        pnl_tracker.record(total_pnl);
        ++tick_count;
    }

    // ── Post-backtest: compute and output results ───────────────────────
    double final_pnl = pnl_tracker.final_pnl();
    double sharpe    = pnl_tracker.sharpe(30.0);  // 30-second tick interval
    double max_dd    = pnl_tracker.max_drawdown();

    const auto& st = exec_engine.stats();

    if (cfg.verbose) {
        std::printf("\n── Backtest Complete ──\n");
        std::printf("  Ticks:            %llu\n", static_cast<unsigned long long>(tick_count));
        std::printf("  Total fills:      %d (maker: %d, taker: %d)\n",
                   st.total_fills, st.maker_fills, st.taker_fills);
        std::printf("  Realized P&L:     $%.2f (incl. fees)\n", st.realized_pnl);
        std::printf("  Net fees:         $%.2f (rebates: $%.2f, fees: $%.2f)\n",
                   st.total_fees, st.maker_rebates, st.taker_fees);
        std::printf("  Max Drawdown:     $%.2f\n", max_dd);
        std::printf("  Avg |Inventory|:  %.2f\n", st.avg_abs_inventory);
        std::printf("  Inv Breaches:     %d\n", st.inventory_breaches);
        std::printf("  Toxic cancels:    %d\n", st.toxic_cancels);
        std::printf("  Queue cancels:    %d\n", st.queue_cancels);
        std::printf("  Maker %%:          %.1f%%\n",
                   st.total_fills > 0
                       ? 100.0 * st.maker_fills / st.total_fills : 0.0);
    }

    // ── Machine-scrapable output (CRITICAL: exact format for optimizer) ─
    std::printf("Final PnL: %.6f\n", final_pnl);
    std::printf("Sharpe: %.6f\n", sharpe);

    return 0;
}
