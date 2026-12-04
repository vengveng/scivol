#pragma once

#include <algorithm>
#include <cstddef>

#include <scivolapi/model.hpp>

#include "../detail/numeric.hpp"

// The conditional mean. Every supported mean is one ARMAX equation over the
// scored rows s = 0, 1, ...:
//
//   e_s = y_s - r_s' b - sum_{j<=min(Q,s)} theta_j e_{s-j},
//
// where r_s is the regressor row the Model prepared once per sample (constant,
// AR lags, HAR averages, exogenous columns) and pre-sample residuals are zero.
// With mean entries [b | theta] and the extended row v_s = [r_s, e_{s-1}, ..., e_{s-Q}],
//
//   E_s = de_s = -v_s - sum_j theta_j E_{s-j},
//   F_s = d2e_s = -sum_j (theta_j F_{s-j} + [a = theta_j] E_{s-j}[b] + [b = theta_j] E_{s-j}[a]),
//
// so without MA terms E_s = -r_s and F_s = 0: the residual is linear in the mean.
namespace scivolapi::detail {

// Residuals are the data.
struct NoMean {
    static constexpr bool present = false;
};

struct MeanWork {
    double* e;           // residuals (scored rows)
    double* e2;          // squared residuals
    std::size_t slots;   // ring slots, row s in slot s % slots
    double* de;          // slots * width
    double* dde;         // slots * packed(width), used with MA terms only
};

template<std::size_t K = std::dynamic_extent, std::size_t Q = std::dynamic_extent>
class ArmaxMean {
public:
    static constexpr bool present = true;
    static constexpr bool feedback = false;

    explicit ArmaxMean(const MeanSpec& spec) noexcept : k_(spec.regressors()), q_(spec.ma) {}

    [[nodiscard]] std::size_t width() const noexcept { return regressors() + lags(); }
    [[nodiscard]] bool linear() const noexcept { return lags() == 0; }

    // Residual of scored row s, with E_s (order >= 1) and F_s (order >= 2) in the rings.
    void step(const double* theta, const Sample& sample, std::size_t s, int order, MeanWork& w) const noexcept
    {
        const double* r = sample.design.data() + s * regressors();
        const double* ma = theta + regressors();
        double e = sample.y[sample.first_scored + s];
        for (std::size_t k = 0; k < regressors(); ++k) e -= r[k] * theta[k];
        for (std::size_t j = 1, n = std::min(lags(), s); j <= n; ++j) e -= ma[j - 1] * w.e[s - j];
        w.e[s] = e;
        w.e2[s] = e * e;
        if (order < 1) return;

        const std::size_t m = width(), pm = packed_size(m);
        double* de = w.de + (s % w.slots) * m;
        for (std::size_t k = 0; k < regressors(); ++k) de[k] = -r[k];
        for (std::size_t j = 1; j <= lags(); ++j) de[regressors() + j - 1] = j <= s ? -w.e[s - j] : 0.0;
        for (std::size_t j = 1, n = std::min(lags(), s); j <= n; ++j) {
            const double* previous = w.de + ((s - j) % w.slots) * m;
            for (std::size_t a = 0; a < m; ++a) de[a] -= ma[j - 1] * previous[a];
        }
        if (order < 2 || linear()) return;

        double* dde = w.dde + (s % w.slots) * pm;
        std::fill_n(dde, pm, 0.0);
        for (std::size_t j = 1, n = std::min(lags(), s); j <= n; ++j) {
            const std::size_t slot = (s - j) % w.slots, t = regressors() + j - 1;
            const double* previous = w.dde + slot * pm;
            const double* first = w.de + slot * m;
            for (std::size_t k = 0; k < pm; ++k) dde[k] -= ma[j - 1] * previous[k];
            for (std::size_t a = 0; a < m; ++a) dde[a <= t ? packed(m, a, t) : packed(m, t, a)] -= first[a];
            dde[packed(m, t, t)] -= first[t];  // the diagonal receives both terms
        }
    }

private:
    [[nodiscard]] std::size_t regressors() const noexcept { return K == std::dynamic_extent ? k_ : K; }
    [[nodiscard]] std::size_t lags() const noexcept { return Q == std::dynamic_extent ? q_ : Q; }

    std::size_t k_, q_;
};

// Regression with ARMA errors (MeanSpec::arma_errors): with the regression
// R(x) = c + beta' x and the errors u_t = y_t - R(x_t),
//
//   e_s = u_t - sum_i phi_i u_{t-i} - sum_{j<=min(Q,s)} theta_j e_{s-j}   (t = first scored + s).
//
// Entries [c | phi | beta | theta] (the ARMAX layout); the design row holds
// [1, y_{t-1..t-p}, x_t] and x_{t-i} comes from earlier rows or the sample's
// pre-sample rows. Before the MA recursion (which adds the ARMAX terms),
//
//   E_s[c] = -(1 - sum_i phi_i),  E_s[beta] = -x_t + sum_i phi_i x_{t-i},  E_s[phi_i] = -u_{t-i},
//   F_s[phi_i, c] = 1,  F_s[phi_i, beta] = x_{t-i},
//
// the only curvature beyond the MA terms'.
class RegressionMean {
public:
    static constexpr bool present = true;
    static constexpr bool feedback = false;

    explicit RegressionMean(const MeanSpec& spec) noexcept
        : c_(spec.constant ? 1u : 0u), p_(spec.ar), k_(spec.exog.size()), q_(spec.ma), r_(c_ + p_ + k_)
    {
    }

    [[nodiscard]] std::size_t width() const noexcept { return r_ + q_; }
    [[nodiscard]] bool linear() const noexcept { return p_ == 0 && q_ == 0; }

    void step(const double* theta, const Sample& sample, std::size_t s, int order, MeanWork& w) const noexcept
    {
        const double* row = sample.design.data() + s * r_;
        const double* phi = theta + c_;
        const double* beta = theta + c_ + p_;
        const double* ma = theta + r_;
        const double* x = row + c_ + p_;
        auto lagged = [&](std::size_t i) {  // x_{t-i}
            return s >= i ? sample.design.data() + (s - i) * r_ + c_ + p_
                          : sample.presample_exog.data() + (p_ + s - i) * k_;
        };
        auto regression = [&](const double* z) {
            double v = c_ ? theta[0] : 0.0;
            for (std::size_t k = 0; k < k_; ++k) v += beta[k] * z[k];
            return v;
        };
        double e = sample.y[sample.first_scored + s] - regression(x);
        double u[8];  // the Model allows AR orders up to 8
        for (std::size_t i = 1; i <= p_; ++i) {
            u[i - 1] = row[c_ + i - 1] - regression(lagged(i));
            e -= phi[i - 1] * u[i - 1];
        }
        for (std::size_t j = 1, n = std::min(q_, s); j <= n; ++j) e -= ma[j - 1] * w.e[s - j];
        w.e[s] = e;
        w.e2[s] = e * e;
        if (order < 1) return;

        const std::size_t m = width(), pm = packed_size(m);
        double* de = w.de + (s % w.slots) * m;
        double persistence = 0.0;
        for (std::size_t i = 0; i < p_; ++i) persistence += phi[i];
        if (c_) de[0] = -(1.0 - persistence);
        for (std::size_t k = 0; k < k_; ++k) de[c_ + p_ + k] = -x[k];
        for (std::size_t i = 1; i <= p_; ++i) {
            de[c_ + i - 1] = -u[i - 1];
            const double* z = lagged(i);
            for (std::size_t k = 0; k < k_; ++k) de[c_ + p_ + k] += phi[i - 1] * z[k];
        }
        for (std::size_t j = 1; j <= q_; ++j) de[r_ + j - 1] = j <= s ? -w.e[s - j] : 0.0;
        for (std::size_t j = 1, n = std::min(q_, s); j <= n; ++j) {
            const double* previous = w.de + ((s - j) % w.slots) * m;
            for (std::size_t a = 0; a < m; ++a) de[a] -= ma[j - 1] * previous[a];
        }
        if (order < 2 || linear()) return;

        double* dde = w.dde + (s % w.slots) * pm;
        std::fill_n(dde, pm, 0.0);
        for (std::size_t i = 1; i <= p_; ++i) {
            const std::size_t a = c_ + i - 1;
            if (c_) dde[packed(m, 0, a)] += 1.0;
            const double* z = lagged(i);
            for (std::size_t k = 0; k < k_; ++k) dde[packed(m, a, c_ + p_ + k)] += z[k];
        }
        for (std::size_t j = 1, n = std::min(q_, s); j <= n; ++j) {
            const std::size_t slot = (s - j) % w.slots, t = r_ + j - 1;
            const double* previous = w.dde + slot * pm;
            const double* first = w.de + slot * m;
            for (std::size_t k = 0; k < pm; ++k) dde[k] -= ma[j - 1] * previous[k];
            for (std::size_t a = 0; a < m; ++a) dde[a <= t ? packed(m, a, t) : packed(m, t, a)] -= first[a];
            dde[packed(m, t, t)] -= first[t];  // the diagonal receives both terms
        }
    }

private:
    std::size_t c_, p_, k_, q_, r_;
};

// ARCH-in-mean: the ARMAX equation plus archm g(h_s), g(h) = sqrt(h) or h,
//
//   e_s = y_s - r_s' b - archm g(h_s) - sum_{j<=min(Q,s)} theta_j e_{s-j}.
//
// h_s depends on every earlier residual, so e_s depends on the whole local
// vector [volatility block | mean entries] (the recursion's local order, width
// w, mean entries from `own`): E_s and F_s run over all w coordinates. A row
// is formed in two steps: step() the part without h_s (the volatility step
// reads only earlier rows), then complete() once the recursion has h_s, its
// log derivatives L1 = dlog h and the curvature (L2, or d2h for a recursion
// linear in h). With G = g(h_s), G1 = c1 L1, G2 = c1 L2 + c2 L1 L1' (sigma:
// c1 = sigma/2, c2 = sigma/4; h: c1 = c2 = h, so G2 = d2h):
//
//   E_s = -v_s - archm G1 - [archm] G - sum_j (theta_j E_{s-j} + [theta_j] e_{s-j}),
//   F_s = -archm G2 - ([archm] G1' + G1 [archm]') - sum_j (theta_j F_{s-j} + MA cross terms).
class ArchmMean {
public:
    static constexpr bool present = true;
    static constexpr bool feedback = true;

    ArchmMean(const MeanSpec& spec, std::size_t own, std::size_t width) noexcept
        : k_(spec.regressors()), q_(spec.ma), own_(own), w_(width), sigma_(spec.in_mean == InMean::volatility)
    {
    }

    [[nodiscard]] std::size_t width() const noexcept { return k_ + 1 + q_; }
    [[nodiscard]] bool linear() const noexcept { return false; }
    // Residual sensitivities run over the whole local vector.
    [[nodiscard]] std::size_t coupling() const noexcept { return w_; }
    [[nodiscard]] std::size_t coupling_offset() const noexcept { return 0; }

    // The part of row s without h_s: e, and E, F over all w coordinates.
    void step(const double* theta, const Sample& sample, std::size_t s, int order, MeanWork& w) const noexcept
    {
        const double* r = sample.design.data() + s * k_;
        const double* ma = theta + k_ + 1;
        double e = sample.y[sample.first_scored + s];
        for (std::size_t k = 0; k < k_; ++k) e -= r[k] * theta[k];
        for (std::size_t j = 1, n = std::min(q_, s); j <= n; ++j) e -= ma[j - 1] * w.e[s - j];
        w.e[s] = e;
        if (order < 1) return;

        const std::size_t pw = packed_size(w_);
        double* de = w.de + (s % w.slots) * w_;
        std::fill_n(de, w_, 0.0);
        for (std::size_t k = 0; k < k_; ++k) de[own_ + k] = -r[k];
        for (std::size_t j = 1; j <= q_ && j <= s; ++j) de[own_ + k_ + j] = -w.e[s - j];
        for (std::size_t j = 1, n = std::min(q_, s); j <= n; ++j) {
            const double* previous = w.de + ((s - j) % w.slots) * w_;
            for (std::size_t a = 0; a < w_; ++a) de[a] -= ma[j - 1] * previous[a];
        }
        if (order < 2) return;

        double* dde = w.dde + (s % w.slots) * pw;
        std::fill_n(dde, pw, 0.0);
        for (std::size_t j = 1, n = std::min(q_, s); j <= n; ++j) {
            const std::size_t slot = (s - j) % w.slots, t = own_ + k_ + j;
            const double* previous = w.dde + slot * pw;
            const double* first = w.de + slot * w_;
            for (std::size_t k = 0; k < pw; ++k) dde[k] -= ma[j - 1] * previous[k];
            cross(dde, t, first, -1.0);
        }
    }

    // Adds -archm g(h_s) and its derivatives to row s. `curvature` is d2h
    // (VarianceCurvature, packed w) or L2 = d2log h, read at order 2.
    template<bool VarianceCurvature>
    void complete(const double* theta, std::size_t s, int order, double h, const double* l1,
                  const double* curvature, MeanWork& w) const noexcept
    {
        const double archm = theta[k_], g = sigma_ ? std::sqrt(h) : h;
        const double e = w.e[s] - archm * g;
        w.e[s] = e;
        w.e2[s] = e * e;
        if (order < 1) return;
        const double c1 = sigma_ ? 0.5 * g : h, c2 = sigma_ ? 0.25 * g : h;
        double* de = w.de + (s % w.slots) * w_;
        const std::size_t lambda = own_ + k_;
        for (std::size_t a = 0; a < w_; ++a) de[a] -= archm * c1 * l1[a];
        de[lambda] -= g;
        if (order < 2) return;

        double* dde = w.dde + (s % w.slots) * packed_size(w_);
        for (std::size_t a = 0, j = 0; a < w_; ++a)
            for (std::size_t b = a; b < w_; ++b, ++j) {
                // G2 = c1 L2 + c2 L1 L1'; with d2h given, L2 = d2h / h - L1 L1'.
                const double second = VarianceCurvature
                    ? c1 * (curvature[j] / h - l1[a] * l1[b]) + c2 * l1[a] * l1[b]
                    : c1 * curvature[j] + c2 * l1[a] * l1[b];
                dde[j] -= archm * second;
            }
        for (std::size_t a = 0; a < w_; ++a) {  // -[archm] G1' - G1 [archm]'
            const double v = c1 * l1[a];
            dde[a <= lambda ? packed(w_, a, lambda) : packed(w_, lambda, a)] -= a == lambda ? 2.0 * v : v;
        }
    }

private:
    // S[r, b] += f D[b] and S[b, r] += f D[b] for all b (the diagonal twice).
    void cross(double* s, std::size_t r, const double* d, double f) const noexcept
    {
        for (std::size_t b = 0; b < w_; ++b) s[r <= b ? packed(w_, r, b) : packed(w_, b, r)] += f * d[b];
        s[packed(w_, r, r)] += f * d[r];
    }

    std::size_t k_, q_, own_, w_;
    bool sigma_;
};

}  // namespace scivolapi::detail
