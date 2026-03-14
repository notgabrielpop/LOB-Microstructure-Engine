#pragma once
/// ============================================================================
/// circular_buffer.hpp — Lock-free circular buffer for time-series storage
///
/// Used to hold rolling windows of snapshots, trades, and feature vectors.
/// Fixed capacity, O(1) push/access, cache-friendly iteration.
/// ============================================================================

#include <vector>
#include <cassert>
#include <cstddef>
#include <algorithm>
#include <functional>

namespace lob {

template <typename T>
class CircularBuffer {
public:
    explicit CircularBuffer(size_t capacity)
        : buf_(capacity), cap_(capacity), head_(0), size_(0) {
        assert(capacity > 0);
    }

    void push(const T& item) {
        buf_[head_] = item;
        head_ = (head_ + 1) % cap_;
        if (size_ < cap_) ++size_;
    }

    void push(T&& item) {
        buf_[head_] = std::move(item);
        head_ = (head_ + 1) % cap_;
        if (size_ < cap_) ++size_;
    }

    /// Access relative to newest: back(0) = most recent, back(1) = second most recent
    const T& back(size_t offset = 0) const {
        assert(offset < size_);
        size_t idx = (head_ + cap_ - 1 - offset) % cap_;
        return buf_[idx];
    }

    T& back(size_t offset = 0) {
        assert(offset < size_);
        size_t idx = (head_ + cap_ - 1 - offset) % cap_;
        return buf_[idx];
    }

    /// Access relative to oldest: front(0) = oldest
    const T& front(size_t offset = 0) const {
        assert(offset < size_);
        size_t start = (head_ + cap_ - size_) % cap_;
        size_t idx = (start + offset) % cap_;
        return buf_[idx];
    }

    size_t size() const { return size_; }
    size_t capacity() const { return cap_; }
    bool   empty() const { return size_ == 0; }
    bool   full() const { return size_ == cap_; }

    void clear() { head_ = 0; size_ = 0; }

    /// Iterate from oldest to newest
    template <typename Func>
    void for_each(Func&& fn) const {
        if (size_ == 0) return;
        size_t start = (head_ + cap_ - size_) % cap_;
        for (size_t i = 0; i < size_; ++i) {
            fn(buf_[(start + i) % cap_]);
        }
    }

    /// Iterate from newest to oldest
    template <typename Func>
    void for_each_reverse(Func&& fn) const {
        for (size_t i = 0; i < size_; ++i) {
            fn(back(i));
        }
    }

    /// Collect items within a time window [now - window_ns, now]
    /// Requires T to have a .timestamp member
    template <typename Func>
    void for_each_in_window(int64_t now_ns, int64_t window_ns, Func&& fn) const {
        int64_t cutoff = now_ns - window_ns;
        for (size_t i = 0; i < size_; ++i) {
            const T& item = back(i);
            if (item.timestamp < cutoff) break;
            fn(item);
        }
    }

private:
    std::vector<T> buf_;
    size_t         cap_;
    size_t         head_;
    size_t         size_;
};

} // namespace lob
