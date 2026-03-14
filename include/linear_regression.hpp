#pragma once
/// ============================================================================
/// linear_regression.hpp — OLS linear regression for return prediction
///
/// Simple but effective: for 1–5 second return forecasting, a well-specified
/// linear model with good features beats complex nonlinear models in
/// out-of-sample Sharpe ratio.
///
/// Features: recursive OLS, Ridge (L2), exponentially weighted updates.
/// ============================================================================

#include <vector>
#include <cmath>
#include <algorithm>
#include <cassert>
#include <numeric>
#include <cstdio>

namespace lob {

class LinearRegression {
public:
    explicit LinearRegression(int num_features, double l2_lambda = 0.001)
        : n_(num_features),
          lambda_(l2_lambda),
          weights_(num_features, 0.0),
          bias_(0.0) {}

    // ── Prediction ──────────────────────────────────────────────────────
    double predict(const std::vector<double>& x) const {
        return predict(x.data(), static_cast<int>(x.size()));
    }

    double predict(const double* x, int n) const {
        double y = bias_;
        int m = std::min(n, n_);
        for (int i = 0; i < m; ++i)
            y += weights_[i] * x[i];
        return y;
    }

    // ── Batch OLS Fit (Normal Equations with Ridge) ─────────────────────
    /// Solves: w = (X'X + λI)^{-1} X'y  via Cholesky-like iteration
    struct FitResult {
        double r_squared = 0.0;
        double rmse      = 0.0;
        double mae       = 0.0;
        int    n_samples = 0;
    };

    FitResult fit(const std::vector<std::vector<double>>& X,
                  const std::vector<double>& y) {
        int N = static_cast<int>(X.size());
        assert(N == static_cast<int>(y.size()));
        if (N == 0) return {};

        int p = n_;

        // Compute means for centering
        std::vector<double> x_mean(p, 0.0);
        double y_mean = 0.0;
        for (int i = 0; i < N; ++i) {
            int m = std::min(static_cast<int>(X[i].size()), p);
            for (int j = 0; j < m; ++j)
                x_mean[j] += X[i][j];
            y_mean += y[i];
        }
        for (int j = 0; j < p; ++j) x_mean[j] /= N;
        y_mean /= N;

        // X'X + λI (upper triangle, column-major for cache friendliness)
        std::vector<double> XtX(p * p, 0.0);
        std::vector<double> Xty(p, 0.0);

        for (int i = 0; i < N; ++i) {
            int m = std::min(static_cast<int>(X[i].size()), p);
            for (int j = 0; j < m; ++j) {
                double xj = X[i][j] - x_mean[j];
                Xty[j] += xj * (y[i] - y_mean);
                for (int k = j; k < m; ++k) {
                    double xk = X[i][k] - x_mean[k];
                    XtX[j * p + k] += xj * xk;
                }
            }
        }

        // Add regularization + symmetrize
        for (int j = 0; j < p; ++j) {
            XtX[j * p + j] += lambda_ * N;
            for (int k = j + 1; k < p; ++k)
                XtX[k * p + j] = XtX[j * p + k];
        }

        // Solve via Cholesky decomposition
        weights_ = cholesky_solve(XtX, Xty, p);

        // Compute bias: y_mean - Σ w_j * x_mean_j
        bias_ = y_mean;
        for (int j = 0; j < p; ++j)
            bias_ -= weights_[j] * x_mean[j];

        // Compute fit statistics
        return compute_stats(X, y);
    }

    // ── Online recursive update (RLS) ───────────────────────────────────
    /// Recursive Least Squares with forgetting factor
    void init_rls(double forgetting = 0.999, double P0 = 100.0) {
        ff_ = forgetting;
        P_.assign(n_ * n_, 0.0);
        for (int i = 0; i < n_; ++i)
            P_[i * n_ + i] = P0;
        rls_init_ = true;
    }

    void update_rls(const std::vector<double>& x, double y) {
        if (!rls_init_) init_rls();

        int m = std::min(static_cast<int>(x.size()), n_);
        double y_pred = predict(x);
        double error = y - y_pred;

        // K = P*x / (λ + x'*P*x)
        std::vector<double> Px(n_, 0.0);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j)
                Px[i] += P_[i * n_ + j] * x[j];

        double xPx = 0.0;
        for (int i = 0; i < m; ++i)
            xPx += x[i] * Px[i];

        double denom = ff_ + xPx;
        if (std::abs(denom) < 1e-15) return;

        // Update weights
        for (int i = 0; i < m; ++i)
            weights_[i] += (Px[i] / denom) * error;
        bias_ += error * 0.001;  // small bias update

        // Update P = (P - K*x'*P) / λ
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j)
                P_[i * n_ + j] = (P_[i * n_ + j] - Px[i] * Px[j] / denom) / ff_;
    }

    // ── Accessors ───────────────────────────────────────────────────────
    const std::vector<double>& weights() const { return weights_; }
    double bias() const { return bias_; }

private:
    int n_;
    double lambda_;
    std::vector<double> weights_;
    double bias_;

    // RLS state
    double ff_ = 0.999;
    std::vector<double> P_;
    bool rls_init_ = false;

    FitResult compute_stats(const std::vector<std::vector<double>>& X,
                            const std::vector<double>& y) const {
        int N = static_cast<int>(X.size());
        double ss_res = 0.0, ss_tot = 0.0, mae = 0.0;
        double y_mean = 0.0;
        for (double yi : y) y_mean += yi;
        y_mean /= N;

        for (int i = 0; i < N; ++i) {
            double pred = predict(X[i]);
            double err = y[i] - pred;
            ss_res += err * err;
            ss_tot += (y[i] - y_mean) * (y[i] - y_mean);
            mae += std::abs(err);
        }

        FitResult r;
        r.n_samples = N;
        r.r_squared = ss_tot > 1e-15 ? 1.0 - ss_res / ss_tot : 0.0;
        r.rmse = std::sqrt(ss_res / N);
        r.mae = mae / N;
        return r;
    }

    /// Simple Cholesky solve for Ax = b
    static std::vector<double> cholesky_solve(const std::vector<double>& A,
                                               const std::vector<double>& b,
                                               int n) {
        // Cholesky factorization: A = L * L'
        std::vector<double> L(n * n, 0.0);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= i; ++j) {
                double sum = 0.0;
                for (int k = 0; k < j; ++k)
                    sum += L[i * n + k] * L[j * n + k];

                if (i == j) {
                    double val = A[i * n + i] - sum;
                    L[i * n + j] = val > 0 ? std::sqrt(val) : 1e-8;
                } else {
                    L[i * n + j] = (A[i * n + j] - sum) / L[j * n + j];
                }
            }
        }

        // Forward solve: L * z = b
        std::vector<double> z(n, 0.0);
        for (int i = 0; i < n; ++i) {
            double sum = 0.0;
            for (int j = 0; j < i; ++j)
                sum += L[i * n + j] * z[j];
            z[i] = (b[i] - sum) / L[i * n + i];
        }

        // Backward solve: L' * x = z
        std::vector<double> x(n, 0.0);
        for (int i = n - 1; i >= 0; --i) {
            double sum = 0.0;
            for (int j = i + 1; j < n; ++j)
                sum += L[j * n + i] * x[j];
            x[i] = (z[i] - sum) / L[i * n + i];
        }

        return x;
    }
};

} // namespace lob
