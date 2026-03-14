/// ============================================================================
/// binance_benchmark.cpp — Zero-allocation throughput test on real Binance data
///
/// Proves the mmap parser + full feature extraction pipeline runs with
/// ZERO heap allocations on the hot path. Processes real BTCUSDT L5 depth
/// snapshots through the entire microstructure research system.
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

#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdlib>

using namespace lob;

/// Custom allocator hook to detect heap allocations during hot path
static bool g_track_allocs   = false;
static int  g_alloc_count    = 0;
static int  g_dealloc_count  = 0;

// Override global new/delete to track allocations
void* operator new(std::size_t size) {
    if (g_track_allocs) ++g_alloc_count;
    void* p = std::malloc(size);
    if (!p) throw std::bad_alloc();
    return p;
}

void operator delete(void* p) noexcept {
    if (g_track_allocs) ++g_dealloc_count;
    std::free(p);
}

void operator delete(void* p, std::size_t) noexcept {
    if (g_track_allocs) ++g_dealloc_count;
    std::free(p);
}

void* operator new[](std::size_t size) {
    if (g_track_allocs) ++g_alloc_count;
    void* p = std::malloc(size);
    if (!p) throw std::bad_alloc();
    return p;
}

void operator delete[](void* p) noexcept {
    if (g_track_allocs) ++g_dealloc_count;
    std::free(p);
}

void operator delete[](void* p, std::size_t) noexcept {
    if (g_track_allocs) ++g_dealloc_count;
    std::free(p);
}

int main(int argc, char* argv[]) {
    const char* csv_path = "data/BTCUSDT-bookDepth-2024-03-01.csv";
    if (argc > 1) csv_path = argv[1];

    std::printf("\n");
    for (int i = 0; i < 72; ++i) std::printf("=");
    std::printf("\n  BINANCE DEPTH DATA — ZERO-ALLOCATION THROUGHPUT TEST\n");
    for (int i = 0; i < 72; ++i) std::printf("=");
    std::printf("\n");

    // ── Phase 1: Memory-map the file ────────────────────────────────────
    std::printf("\n  [1] Opening: %s\n", csv_path);

    BinanceMmapParser parser;
    if (!parser.open(csv_path)) {
        std::fprintf(stderr, "  ERROR: Failed to open %s\n", csv_path);
        return 1;
    }

    std::printf("      File size:   %.2f MB\n", parser.file_size() / 1e6);
    std::printf("      Total lines: %zu (expect ~%zu snapshots)\n",
               parser.total_lines(),
               parser.total_lines() / BINANCE_ROWS_PER_SNAP);

    // ── Phase 2: Cold-path initialization (allocations OK here) ─────────
    std::printf("\n  [2] Initializing pipeline (cold path, allocations OK)...\n");

    OrderBook          book(5000);
    OrderFlowImbalance ofi_calc(5000);
    TradeTracker       trade_tracker(10000);
    FeatureEngine      feature_engine(5000);
    ReturnPredictor    return_predictor;
    QueueDepletionModel queue_model;
    MarketImpactModel  impact_model;
    impact_model.set_params(0.1, 0.5, 0.0001);

    ExecutionEngine    exec_engine;
    {
        // Calibrate AS for BTC: σ is in return-space (~0.0001 per tick),
        // so σ_price = σ * mid ≈ 6. γ must be tiny to keep inventory
        // skew in the range of a few ticks, not thousands of dollars.
        ASParams as;
        as.gamma = 0.001;        // very low risk aversion for crypto MM
        as.k = 1.5;
        as.T = 86400.0;          // full trading day
        as.max_inventory = 10;
        as.tick_size = 0.10;     // BTC tick ~$0.10
        exec_engine.set_as_params(as);

        AlphaParams ap;
        ap.ofi_weight      = 0.01;
        ap.micro_weight    = 0.30;
        ap.pred_weight     = 0.20;
        ap.momentum_weight = 0.02;
        ap.max_alpha_ticks = 5.0;
        exec_engine.set_alpha_params(ap);

        ExecutionParams ep;
        ep.queue_depl_threshold  = 0.85;
        ep.alpha_take_threshold  = 3.0;
        ep.min_spread_ticks      = 1.0;
        ep.max_spread_ticks      = 20.0;
        ep.lot_size              = 0.01;  // 0.01 BTC per quote
        exec_engine.set_exec_params(ep);
    }

    // ── Phase 3: Parse all snapshots (measure throughput) ───────────────
    std::printf("\n  [3] Parsing all snapshots (measuring raw parse throughput)...\n");

    OrderBookSnapshot snap;
    uint64_t parse_count = 0;

    auto t_parse_start = std::chrono::high_resolution_clock::now();

    while (parser.next_snapshot(snap)) {
        ++parse_count;
    }

    auto t_parse_end = std::chrono::high_resolution_clock::now();
    double parse_sec = std::chrono::duration<double>(t_parse_end - t_parse_start).count();

    std::printf("      Parsed %llu snapshots in %.4f sec\n",
               static_cast<unsigned long long>(parse_count), parse_sec);
    std::printf("      Raw parse throughput: %.0f snapshots/sec\n",
               parse_count / parse_sec);
    std::printf("      Bytes/sec:            %.2f MB/s\n",
               parser.file_size() / parse_sec / 1e6);

    // ── Phase 4: Full pipeline throughput with allocation tracking ──────
    std::printf("\n  [4] Re-parsing with FULL PIPELINE + allocation tracking...\n");

    parser.close();
    parser.open(csv_path);

    uint64_t pipeline_count = 0;
    int first_few_printed = 0;

    // Reset allocation counters and enable tracking
    g_alloc_count   = 0;
    g_dealloc_count = 0;

    auto t_pipe_start = std::chrono::high_resolution_clock::now();

    // ──── HOT PATH BEGINS ────────────────────────────────────────────
    g_track_allocs = true;

    while (parser.next_snapshot(snap)) {
        // Feed snapshot to order book
        book.on_snapshot(snap);

        // Compute OFI
        OFIResult ofi_result{};
        if (book.has_previous()) {
            ofi_result = ofi_calc.compute(book.previous(), book.current());
        }

        // Extract full feature vector (32 features)
        auto fv = feature_engine.extract(book, ofi_calc, trade_tracker,
                                         snap.timestamp);

        // Return prediction (zero-allocation)
        auto pred = return_predictor.predict(fv);

        // Queue depletion prediction (zero-allocation)
        QueueDepletionInput qd_in;
        qd_in.queue_size         = snap.best_bid_sz();
        qd_in.trade_arrival_rate = 5.0;  // placeholder (no trade data in depth file)
        qd_in.cancel_rate        = 2.0;
        qd_in.queue_imbalance    = book.depth_imbalance(1);
        qd_in.depth_imbalance    = book.depth_imbalance(5);
        qd_in.ofi                = ofi_result.ofi_l1;
        qd_in.spread_ticks       = snap.spread() / 0.10;  // BTC tick ≈ $0.10
        qd_in.trade_imbalance    = fv[F_TRADE_IMBALANCE];
        qd_in.micro_delta        = fv[F_MICRO_PRICE_DELTA];
        qd_in.momentum           = fv[F_PRICE_MOMENTUM_1S];
        qd_in.volume_rate        = fv[F_VOLUME_RATE];
        qd_in.order_count        = snap.bids[0].order_count;

        double p_bid_depl = queue_model.predict_bid_depletion(qd_in);
        double p_ask_depl = queue_model.predict_ask_depletion(qd_in);

        // Market impact estimate (zero-allocation)
        auto mi = impact_model.estimate(
            1.0, snap.mid_price(), snap.spread(),
            fv[F_REALIZED_VOL_1S] > 0 ? fv[F_REALIZED_VOL_1S] : 0.001,
            10.0, snap.total_bid_qty(5),
            book.depth_imbalance(5), true);

        // Execution engine: AS + alpha overlay + routing (zero-allocation)
        if (pipeline_count == 0) exec_engine.start_session(snap.timestamp, 86400.0);
        auto decision = exec_engine.on_tick(
            snap, fv, ofi_result, pred,
            p_bid_depl, p_ask_depl, snap.timestamp);

        // Simulate fills from book movement
        exec_engine.simulate_fills(decision, snap, snap.timestamp);

        ++pipeline_count;

        // Print first few for verification
        if (first_few_printed < 5) {
            std::printf("    [%llu] mid=$%.2f  AS: bid=$%.2f ask=$%.2f  "
                       "α=%+.2f  inv=%d  %s\n",
                       static_cast<unsigned long long>(pipeline_count),
                       snap.mid_price(),
                       decision.bid_price, decision.ask_price,
                       decision.alpha_adjustment,
                       decision.inventory,
                       decision.should_trade
                           ? (decision.use_taker ? "→TAKE" : "→MAKE")
                           : "");
            ++first_few_printed;
        }
    }

    g_track_allocs = false;
    // ──── HOT PATH ENDS ──────────────────────────────────────────────

    auto t_pipe_end = std::chrono::high_resolution_clock::now();
    double pipe_sec = std::chrono::duration<double>(t_pipe_end - t_pipe_start).count();

    // ── Phase 5: Results ────────────────────────────────────────────────
    std::printf("\n");
    for (int i = 0; i < 72; ++i) std::printf("=");
    std::printf("\n  RESULTS\n");
    for (int i = 0; i < 72; ++i) std::printf("=");
    std::printf("\n");

    std::printf("\n  Snapshots processed:     %llu\n",
               static_cast<unsigned long long>(pipeline_count));
    std::printf("  Full pipeline time:      %.4f sec\n", pipe_sec);
    std::printf("  Pipeline throughput:     %.0f snapshots/sec\n",
               pipeline_count / pipe_sec);

    std::printf("\n  ── ALLOCATION AUDIT ──\n");
    std::printf("  Heap allocations during hot path:   %d\n", g_alloc_count);
    std::printf("  Heap deallocations during hot path: %d\n", g_dealloc_count);

    if (g_alloc_count == 0) {
        std::printf("  *** ZERO-ALLOCATION VERIFIED: hot path is allocation-free ***\n");
    } else {
        std::printf("  WARNING: %d allocations detected on hot path!\n", g_alloc_count);
        std::printf("  Per-snapshot alloc rate: %.2f allocs/snapshot\n",
                   static_cast<double>(g_alloc_count) / pipeline_count);
    }

    // Print last snapshot for sanity check
    std::printf("\n  ── Last Snapshot ──\n");
    std::printf("  Mid:    $%.2f\n", book.mid_price());
    std::printf("  Spread: $%.2f\n", book.spread());
    std::printf("  Best Bid: $%.2f x %.1f\n",
               book.current().best_bid(), book.current().best_bid_sz());
    std::printf("  Best Ask: $%.2f x %.1f\n",
               book.current().best_ask(), book.current().best_ask_sz());

    // Execution engine report
    exec_engine.print_report();

    return g_alloc_count > 0 ? 1 : 0;
}
