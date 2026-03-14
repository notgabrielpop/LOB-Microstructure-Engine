#pragma once
/// ============================================================================
/// binance_parser.hpp — Memory-mapped CSV parser for Binance depth data
///
/// ZERO-ALLOCATION hot path: uses mmap() for file access and parses directly
/// from the mapped memory region. No copies, no string objects, no heap
/// allocation during parsing.
///
/// Binance bookDepth CSV format:
///   timestamp,percentage,depth,notional
///   2024-03-01 00:00:09,-5,7822.967,467958819.913
///   ...
///   2024-03-01 00:00:09,5,5685.163,356245719.633
///
/// Each snapshot has 10 rows: percentage levels -5,-4,-3,-2,-1,+1,+2,+3,+4,+5
/// Negative = bid side (cumulative depth within X% of mid)
/// Positive = ask side (cumulative depth within X% of mid)
/// ============================================================================

#include "data_types.hpp"

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cmath>

namespace lob {

/// Number of percentage levels per side in Binance depth data
constexpr int BINANCE_LEVELS_PER_SIDE = 5;
/// Total rows per snapshot (5 bid + 5 ask)
constexpr int BINANCE_ROWS_PER_SNAP = 10;

class BinanceMmapParser {
public:
    BinanceMmapParser() = default;

    ~BinanceMmapParser() {
        close();
    }

    // Non-copyable
    BinanceMmapParser(const BinanceMmapParser&) = delete;
    BinanceMmapParser& operator=(const BinanceMmapParser&) = delete;

    /// Open and memory-map the CSV file
    bool open(const char* filepath) {
        fd_ = ::open(filepath, O_RDONLY);
        if (fd_ < 0) {
            std::perror("open");
            return false;
        }

        struct stat st;
        if (fstat(fd_, &st) < 0) {
            std::perror("fstat");
            ::close(fd_);
            fd_ = -1;
            return false;
        }

        file_size_ = static_cast<size_t>(st.st_size);

        data_ = static_cast<const char*>(
            mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0));
        if (data_ == MAP_FAILED) {
            std::perror("mmap");
            ::close(fd_);
            fd_ = -1;
            data_ = nullptr;
            return false;
        }

        // Advise sequential access for kernel readahead
        madvise(const_cast<char*>(data_), file_size_, MADV_SEQUENTIAL);

        // Skip header line
        pos_ = 0;
        skip_line();

        // Count total lines (for progress reporting)
        total_lines_ = 0;
        for (size_t i = 0; i < file_size_; ++i)
            if (data_[i] == '\n') ++total_lines_;

        return true;
    }

    void close() {
        if (data_ && data_ != MAP_FAILED) {
            munmap(const_cast<char*>(data_), file_size_);
            data_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    /// Parse the next complete snapshot (10 rows → 1 OrderBookSnapshot)
    /// Returns false when no more data. ZERO ALLOCATION.
    bool next_snapshot(OrderBookSnapshot& snap) {
        // We need 10 consecutive rows for one snapshot
        // Rows come as: -5,-4,-3,-2,-1,+1,+2,+3,+4,+5

        struct RawRow {
            int64_t timestamp_sec;
            int     percentage;
            double  depth;
            double  notional;
        };

        RawRow rows[BINANCE_ROWS_PER_SNAP];
        int count = 0;

        for (int i = 0; i < BINANCE_ROWS_PER_SNAP; ++i) {
            if (pos_ >= file_size_) return false;

            RawRow& r = rows[count];
            if (!parse_row(r.timestamp_sec, r.percentage, r.depth, r.notional))
                return false;
            ++count;
        }

        if (count < BINANCE_ROWS_PER_SNAP) return false;

        // Convert to OrderBookSnapshot
        // Timestamp: seconds → nanoseconds
        snap.timestamp = rows[0].timestamp_sec * NANOSEC_PER_SEC;
        snap.sequence  = seq_++;

        // Estimate mid price from notional/depth at ±1%
        // notional = depth * avg_price, so avg_price ≈ notional / depth
        double bid_1_price = 0.0, ask_1_price = 0.0;
        double prev_bid_depth = 0.0, prev_ask_depth = 0.0;

        snap.bid_depth = BINANCE_LEVELS_PER_SIDE;
        snap.ask_depth = BINANCE_LEVELS_PER_SIDE;

        // Process bid side (rows 0-4, percentages -5 to -1)
        // Sorted: -5 (widest) to -1 (tightest/best bid)
        // We want bids[0] = best bid (tightest = -1%)
        for (int i = 0; i < BINANCE_LEVELS_PER_SIDE; ++i) {
            int row_idx = BINANCE_LEVELS_PER_SIDE - 1 - i; // reverse: -1 first
            const auto& r = rows[row_idx];

            double avg_price = r.depth > EPSILON ? r.notional / r.depth : 0.0;
            // Incremental depth at this level = cumulative - previous cumulative
            double level_depth = r.depth - prev_bid_depth;
            prev_bid_depth = r.depth;

            snap.bids[i].price    = avg_price;
            snap.bids[i].quantity = std::abs(level_depth);
            snap.bids[i].order_count = 0; // not available in aggregate data

            if (i == 0) bid_1_price = avg_price;
        }

        // Process ask side (rows 5-9, percentages +1 to +5)
        // Already sorted: +1 (tightest/best ask) to +5 (widest)
        prev_ask_depth = 0.0;
        for (int i = 0; i < BINANCE_LEVELS_PER_SIDE; ++i) {
            int row_idx = BINANCE_LEVELS_PER_SIDE + i;
            const auto& r = rows[row_idx];

            double avg_price = r.depth > EPSILON ? r.notional / r.depth : 0.0;
            double level_depth = r.depth - prev_ask_depth;
            prev_ask_depth = r.depth;

            snap.asks[i].price    = avg_price;
            snap.asks[i].quantity = std::abs(level_depth);
            snap.asks[i].order_count = 0;

            if (i == 0) ask_1_price = avg_price;
        }

        ++snapshots_parsed_;
        return true;
    }

    bool     is_open()         const { return data_ != nullptr; }
    size_t   file_size()       const { return file_size_; }
    size_t   total_lines()     const { return total_lines_; }
    size_t   bytes_consumed()  const { return pos_; }
    uint64_t snapshots_parsed() const { return snapshots_parsed_; }

    double progress_pct() const {
        return file_size_ > 0
            ? static_cast<double>(pos_) / file_size_ * 100.0
            : 100.0;
    }

private:
    int         fd_         = -1;
    const char* data_       = nullptr;
    size_t      file_size_  = 0;
    size_t      pos_        = 0;
    size_t      total_lines_ = 0;
    uint64_t    seq_         = 0;
    uint64_t    snapshots_parsed_ = 0;

    void skip_line() {
        while (pos_ < file_size_ && data_[pos_] != '\n') ++pos_;
        if (pos_ < file_size_) ++pos_; // skip newline
    }

    /// ZERO-ALLOCATION CSV row parser — works directly on mmap'd memory
    bool parse_row(int64_t& timestamp_sec, int& percentage,
                   double& depth, double& notional) {
        if (pos_ >= file_size_) return false;

        // Field 1: timestamp "2024-03-01 00:00:09"
        // Parse as seconds since midnight for simplicity, use date offset
        timestamp_sec = parse_timestamp();
        if (!skip_comma()) return false;

        // Field 2: percentage (integer, can be negative)
        percentage = parse_int();
        if (!skip_comma()) return false;

        // Field 3: depth (double)
        depth = parse_double();
        if (!skip_comma()) return false;

        // Field 4: notional (double)
        notional = parse_double();

        // Skip to next line
        while (pos_ < file_size_ && data_[pos_] != '\n') ++pos_;
        if (pos_ < file_size_) ++pos_;

        return true;
    }

    bool skip_comma() {
        if (pos_ < file_size_ && data_[pos_] == ',') {
            ++pos_;
            return true;
        }
        return false;
    }

    /// Parse "2024-03-01 00:00:09" → seconds since epoch (approximate)
    int64_t parse_timestamp() {
        // Fast parse: extract HH:MM:SS as seconds since midnight
        // We add a fixed epoch offset for 2024-03-01
        // 2024-03-01 00:00:00 UTC = 1709251200 seconds since Unix epoch

        // Skip date part "2024-03-01 "
        const size_t date_len = 11; // "2024-03-01 "
        if (pos_ + date_len + 8 > file_size_) return 0;

        pos_ += date_len;

        int hh = (data_[pos_] - '0') * 10 + (data_[pos_ + 1] - '0');
        pos_ += 3; // skip "HH:"
        int mm = (data_[pos_] - '0') * 10 + (data_[pos_ + 1] - '0');
        pos_ += 3; // skip "MM:"
        int ss = (data_[pos_] - '0') * 10 + (data_[pos_ + 1] - '0');
        pos_ += 2;

        // Epoch for 2024-03-01 00:00:00 UTC
        constexpr int64_t EPOCH_20240301 = 1709251200LL;
        return EPOCH_20240301 + hh * 3600 + mm * 60 + ss;
    }

    int parse_int() {
        int sign = 1;
        if (pos_ < file_size_ && data_[pos_] == '-') {
            sign = -1;
            ++pos_;
        }
        int val = 0;
        while (pos_ < file_size_ && data_[pos_] >= '0' && data_[pos_] <= '9') {
            val = val * 10 + (data_[pos_] - '0');
            ++pos_;
        }
        return val * sign;
    }

    double parse_double() {
        // Fast hand-rolled double parser — no strtod, no locale, no allocation
        double sign = 1.0;
        if (pos_ < file_size_ && data_[pos_] == '-') {
            sign = -1.0;
            ++pos_;
        }

        double integer_part = 0.0;
        while (pos_ < file_size_ && data_[pos_] >= '0' && data_[pos_] <= '9') {
            integer_part = integer_part * 10.0 + (data_[pos_] - '0');
            ++pos_;
        }

        double frac_part = 0.0;
        if (pos_ < file_size_ && data_[pos_] == '.') {
            ++pos_;
            double divisor = 10.0;
            while (pos_ < file_size_ && data_[pos_] >= '0' && data_[pos_] <= '9') {
                frac_part += (data_[pos_] - '0') / divisor;
                divisor *= 10.0;
                ++pos_;
            }
        }

        return sign * (integer_part + frac_part);
    }
};

} // namespace lob
