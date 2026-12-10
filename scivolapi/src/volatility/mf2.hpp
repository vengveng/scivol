#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>

#include <scivolapi/model.hpp>

#include "../density/moments.hpp"
#include "../detail/numeric.hpp"
#include "../math/dual2.hpp"
#include "volatility.hpp"

namespace scivolapi::detail {

// MF2-GARCH (Conrad and Engle 2025): the variance is the product of a
// short-term component g (GJR(1,1), unit mean) and a long-term component tau,
// theta = [alpha, gamma, beta, lambda0, lambda1, lambda2, delta_1..k, shapes]
// with k variance regressors z_t:
//
//   sigma2_t = g_t tau_t,
//   g_t   = 1 - phi + (alpha + gamma [e_{t-1} < 0]) e_{t-1}^2 / tau_{t-1} + beta g_{t-1},
//   tau_t = L_t + lambda1 V_{t-1} + lambda2 tau_{t-1},   L_t = lambda0 + delta' z_t,
//   V_{t-1} = (1/m) sum_{j=1..m} x_{t-j},                x_k = e_k^2 / g_k,
//
// phi = alpha + kappa gamma + beta with kappa = E[z^2 1(z < 0)] of the density
// (1/2 when it is symmetric, the paper's model), so E[g] = 1. With a block
// window tau changes only on rows t = m, 2m, ... (V the mean of x over the
// previous m rows) and stays constant in between.
//
// Conditioning: tau_0 = L_0 / (1 - lambda1 - lambda2), the long-term mean,
// g_0 = seed / tau_0 (so sigma2_0 = seed, as in every family) and pre-sample
// x_k = tau_0 (k < 0), the mean of x = tau z^2. At lambda1 = lambda2 = 0 tau
// is lambda0 on every row and the model is GJR-GARCH(1,1) with omega =
// lambda0 (1 - phi), path for path.
//
// Derivatives over the local coordinates [own | mean entries] (D = first,
// S = second): with u_k = e_k^2 / tau_k and E = de, F = d2e of a residual,
//   dx_k = (2 e E - x Dg) / g,  S_x = (2 (E E' + e F) - 2 e (E Dg' + Dg E') / g + 2 x Dg Dg' / g - x S_g) / g,
// and the same for u with tau in place of g;
//   D_tau,t = dL_t + lambda1 dV + V e_lambda1 + lambda2 D_tau + tau e_lambda2,
//   D_g,t   = dA + c du + u (e_alpha + [e < 0] e_gamma) + beta D_g + g e_beta,  A = 1 - phi,
// the second derivatives by differentiating once more (A carries the shapes
// through kappa). lambda = log g + log tau. The rolling window keeps dx and
// S_x of its m rows in a ring and their running sums, recomputed exactly
// every m rows; the block window accumulates them over the block.
//
// The variance path lives in work.components (g, tau per row) and the
// rolling window's running sum m V in work.state, so a path continues from any
// filtered row (the simulation's paths). The leverage indicator has a kink at
// e = 0: with a mean, the Hessian does not exist where a residual is exactly zero.
template<class Density, bool Coupled = false, std::size_t P = std::dynamic_extent,
         std::size_t Q = std::dynamic_extent, std::size_t M = std::dynamic_extent>
class Mf2Volatility {
public:
    static constexpr std::size_t shapes = Density::shapes;
    static constexpr std::size_t components = 2;  // g, tau

    explicit Mf2Volatility(const ModelSpec& spec, std::size_t mean = 0) noexcept
        : m_(Coupled ? mean : 0), k_(spec.variance_exog.size()), window_(std::max<std::size_t>(spec.window, 1)),
          block_(spec.window_kind == Window::block), feedback_(Coupled && spec.mean.in_mean != InMean::none)
    {
    }

    [[nodiscard]] std::size_t own() const noexcept { return shape_begin() + shapes; }
    [[nodiscard]] std::size_t width() const noexcept { return own() + mean(); }
    // Rolling: the window's m rows, then fixed slots; block: the fixed slots.
    [[nodiscard]] std::size_t ring_slots() const noexcept { return fixed() + fixed_slots; }

    [[nodiscard]] bool evaluable(const double* theta) const noexcept
    {
        for (std::size_t k = 0; k < shape_begin(); ++k)
            if (!std::isfinite(theta[k])) return false;
        for (std::size_t k : {alpha, beta, lambda0, lambda1, lambda2})
            if (!(theta[k] >= 0.0)) return false;
        for (std::size_t k = 0; k < k_; ++k)
            if (!(theta[exog_begin + k] >= 0.0)) return false;
        return theta[alpha] + theta[gamma] >= 0.0 && theta[lambda1] + theta[lambda2] < 1.0;
    }

    // kappa = E[z^2 1(z < 0)] and its shape derivatives.
    [[nodiscard]] bool prepare(const double* theta, int order) noexcept
    {
        return negative_second_moment<Density>(shapes ? theta + shape_begin() : nullptr, order, kappa_)
            && kappa_.v > 0.0 && kappa_.v < 1.0;
    }

    [[nodiscard]] bool step(const double* theta, const Sample& sample, std::size_t t, int order,
                            VolatilityWork& w, VolatilityStep& out) const noexcept
    {
        const std::size_t W = window_;
        double* path = w.components;  // g_t, tau_t
        const double* z = k_ ? sample.variance_design.data() + t * k_ : nullptr;
        double level = theta[lambda0];
        for (std::size_t k = 0; k < k_; ++k) level += theta[exog_begin + k] * z[k];

        if (t == 0) {
            const double tau = level / (1.0 - theta[lambda1] - theta[lambda2]), g = sample.variance_seed / tau;
            if (!(tau > 0.0) || !std::isfinite(tau) || !(g > 0.0) || !std::isfinite(g)) return false;
            path[0] = g;
            path[1] = tau;
            w.state[0] = static_cast<double>(W) * tau;
            return finish(w, t, sample.variance_seed, out) && (order < 1 || start(theta, sample, order, w));
        }

        // Row k = t - 1 feeds row t.
        const std::size_t k = t - 1;
        const double g0 = path[2 * k], tau0 = path[2 * k + 1], e2 = w.e2[k];
        const double x = e2 / g0, u = e2 / tau0;
        const double negative = w.e[k] < 0.0 ? 1.0 : 0.0;
        const double c = theta[alpha] + negative * theta[gamma];
        const double a = 1.0 - theta[alpha] - kappa_.v * theta[gamma] - theta[beta];
        const bool update = !block_ || t % W == 0;

        double sum = 0.0;  // m V_{t-1}, the window's sum
        if (block_) {
            if (update) sum = window_sum(w, t);
        } else {
            sum = t % W == 0 ? window_sum(w, t) : w.state[k] + x - presample(w, path, k);
        }
        w.state[t] = sum;
        const double V = sum / static_cast<double>(W);
        const double tau = update ? level + theta[lambda1] * V + theta[lambda2] * tau0 : tau0;
        const double g = a + c * u + theta[beta] * g0;
        if (!(g > 0.0) || !std::isfinite(g) || !(tau > 0.0) || !std::isfinite(tau)) return false;
        path[2 * t] = g;
        path[2 * t + 1] = tau;
        if (!finish(w, t, g * tau, out)) return false;
        if (order < 1) return true;

        const std::size_t width = this->width(), pw = packed_size(width);
        double* Dg = slot_first(w, dg_slot);
        double* Dtau = slot_first(w, dtau_slot);
        double* dx = slot_first(w, x_slot);
        double* du = slot_first(w, u_slot);
        double* dsum = slot_first(w, sum_slot);
        double* Sg = order >= 2 ? slot_second(w, dg_slot) : nullptr;
        double* Stau = order >= 2 ? slot_second(w, dtau_slot) : nullptr;
        double* Sx = order >= 2 ? slot_second(w, x_slot) : nullptr;
        double* Su = order >= 2 ? slot_second(w, u_slot) : nullptr;
        double* Ssum = order >= 2 ? slot_second(w, sum_slot) : nullptr;

        // The residual's sensitivities (coupled), and the shock ratios x and u.
        const double e = w.e[k];
        const double* E = nullptr;
        const double* F = nullptr;
        if constexpr (Coupled) {
            const std::size_t slot = k % w.mean_slots;
            E = w.de + slot * coupling();
            if (w.dde) F = w.dde + slot * packed_size(coupling());
            if (e == 0.0 && theta[gamma] != 0.0) out.defined = std::min(out.defined, 1);
        }
        ratio(e, E, F, x, g0, Dg, Sg, dx, Sx, order);
        ratio(e, E, F, u, tau0, Dtau, Stau, du, Su, order);

        // The window's sums of dx and S_x.
        if (block_) {
            add(dsum, dx, width, 1.0);
            if (order >= 2) add(Ssum, Sx, pw, 1.0);
        } else {
            const std::size_t r = k % W;  // the window's row holding x_{k-m}
            double* old = w.first_ring + r * width;
            for (std::size_t i = 0; i < width; ++i) {
                dsum[i] += dx[i] - old[i];
                old[i] = dx[i];
            }
            if (order >= 2) {
                double* olds = w.second_ring + r * pw;
                for (std::size_t i = 0; i < pw; ++i) {
                    Ssum[i] += Sx[i] - olds[i];
                    olds[i] = Sx[i];
                }
            }
            if (t % W == 0) refresh(w, order);
        }
        const double inverse_window = 1.0 / static_cast<double>(W);

        // Second order first: it reads the previous row's D_g and D_tau.
        if (order >= 2) {
            if (update) {
                for (std::size_t i = 0; i < pw; ++i)
                    Stau[i] = theta[lambda1] * inverse_window * Ssum[i] + theta[lambda2] * Stau[i];
                for (std::size_t b = 0; b < width; ++b) {
                    add_pair(Stau, width, lambda1, b, inverse_window * dsum[b]);
                    add_pair(Stau, width, lambda2, b, Dtau[b]);
                }
            }
            for (std::size_t i = 0; i < pw; ++i) Sg[i] = c * Su[i] + theta[beta] * Sg[i];
            for (std::size_t b = 0; b < width; ++b) {
                add_pair(Sg, width, alpha, b, du[b]);
                if (negative != 0.0) add_pair(Sg, width, gamma, b, du[b]);
                add_pair(Sg, width, beta, b, Dg[b]);
            }
            for (std::size_t s = 0; s < shapes; ++s) {  // d2A = -(e_gamma dkappa' + dkappa e_gamma') - gamma d2kappa
                const std::size_t sk = shape_begin() + s;
                add_pair(Sg, width, gamma, sk, -kappa_.g[s]);
                for (std::size_t l = s; l < shapes; ++l)
                    Sg[packed(width, sk, shape_begin() + l)] -= theta[gamma] * kappa_.h[packed(shapes, s, l)];
            }
        }
        if (update) {
            for (std::size_t i = 0; i < width; ++i) Dtau[i] = theta[lambda1] * inverse_window * dsum[i] + theta[lambda2] * Dtau[i];
            Dtau[lambda0] += 1.0;
            for (std::size_t j = 0; j < k_; ++j) Dtau[exog_begin + j] += z[j];
            Dtau[lambda1] += V;
            Dtau[lambda2] += tau0;
        }
        for (std::size_t i = 0; i < width; ++i) Dg[i] = c * du[i] + theta[beta] * Dg[i];
        Dg[alpha] += u - 1.0;
        Dg[gamma] += negative * u - kappa_.v;
        Dg[beta] += g0 - 1.0;
        for (std::size_t s = 0; s < shapes; ++s) Dg[shape_begin() + s] -= theta[gamma] * kappa_.g[s];
        if (block_ && update) {  // the next block's sums start empty
            std::fill_n(dsum, width, 0.0);
            if (order >= 2) std::fill_n(Ssum, pw, 0.0);
        }
        log_derivatives(g, tau, Dg, Dtau, Sg, Stau, order, w);
        return true;
    }

private:
    static constexpr std::size_t alpha = 0, gamma = 1, beta = 2, lambda0 = 3, lambda1 = 4, lambda2 = 5;
    static constexpr std::size_t exog_begin = 6;
    // Fixed ring slots after the rolling window's: D_g, D_tau, the window's
    // sums, and scratch for dx and du of the row feeding this one.
    static constexpr std::size_t dg_slot = 0, dtau_slot = 1, sum_slot = 2, x_slot = 3, u_slot = 4, fixed_slots = 5;

    [[nodiscard]] std::size_t fixed() const noexcept { return block_ ? 0 : window_; }
    // A fixed slot's first and second sensitivities (the window's rows come first).
    [[nodiscard]] double* slot_first(VolatilityWork& w, std::size_t s) const noexcept
    {
        return w.first_ring + (fixed() + s) * width();
    }
    [[nodiscard]] double* slot_second(VolatilityWork& w, std::size_t s) const noexcept
    {
        return w.second_ring + (fixed() + s) * packed_size(width());
    }

    // Row t's outputs: the variance and log variance.
    static bool finish(VolatilityWork& w, std::size_t t, double variance, VolatilityStep& out) noexcept
    {
        if (!(variance > 0.0) || !std::isfinite(variance)) return false;
        w.h[t] = variance;
        out.h = variance;
        out.lambda = std::log(variance);
        out.inv_sigma = 1.0 / std::sqrt(variance);
        return true;
    }

    // x of row k (pre-sample rows: tau_0) leaving the rolling window at row k + 1.
    double presample(const VolatilityWork& w, const double* path, std::size_t k) const noexcept
    {
        return k >= window_ ? w.e2[k - window_] / path[2 * (k - window_)] : path[1];
    }

    // sum_{j=1..m} x_{t-j}, directly (t >= m).
    double window_sum(const VolatilityWork& w, std::size_t t) const noexcept
    {
        double sum = 0.0;
        for (std::size_t j = 1; j <= window_; ++j) sum += w.e2[t - j] / w.components[2 * (t - j)];
        return sum;
    }

    // The rolling window's sums of dx and S_x recomputed from its ring.
    void refresh(VolatilityWork& w, int order) const noexcept
    {
        const std::size_t width = this->width(), pw = packed_size(width);
        double* dsum = slot_first(w, sum_slot);
        std::fill_n(dsum, width, 0.0);
        for (std::size_t r = 0; r < window_; ++r) add(dsum, w.first_ring + r * width, width, 1.0);
        if (order < 2) return;
        double* Ssum = slot_second(w, sum_slot);
        std::fill_n(Ssum, pw, 0.0);
        for (std::size_t r = 0; r < window_; ++r) add(Ssum, w.second_ring + r * pw, pw, 1.0);
    }

    static void add(double* to, const double* from, std::size_t n, double f) noexcept
    {
        for (std::size_t i = 0; i < n; ++i) to[i] += f * from[i];
    }

    // q = e^2 / s: its sensitivities dq and S_q from s's (Ds, Ss) and the
    // residual's (E, F over the coupling coordinates).
    void ratio(double e, const double* E, const double* F, double q, double s, const double* Ds, const double* Ss,
               double* dq, double* Sq, int order) const noexcept
    {
        const std::size_t width = this->width(), o = coupling_offset(), cw = coupling();
        const double inv = 1.0 / s;
        for (std::size_t a = 0; a < width; ++a) dq[a] = -q * Ds[a] * inv;
        if (E)
            for (std::size_t a = 0; a < cw; ++a) dq[o + a] += 2.0 * e * E[a] * inv;
        if (order < 2) return;
        const double f = 2.0 * q * inv * inv;
        for (std::size_t a = 0; a < width; ++a) {
            const double fa = f * Ds[a];
            double* row = Sq + packed(width, a, a);
            const double* srow = Ss + packed(width, a, a);
            for (std::size_t b = a; b < width; ++b) row[b - a] = fa * Ds[b] - q * inv * srow[b - a];
        }
        if (!E) return;
        const double ce = 2.0 * e * inv * inv;
        for (std::size_t a = 0; a < cw; ++a) {
            for (std::size_t b = a; b < cw; ++b)
                Sq[packed(width, o + a, o + b)] += 2.0 * inv * (E[a] * E[b] + (F ? e * F[packed(cw, a, b)] : 0.0));
            for (std::size_t b = 0; b < width; ++b) add_pair(Sq, width, o + a, b, -ce * E[a] * Ds[b]);
        }
    }

    // Row 0: tau_0 = L_0 / (1 - Lambda), g_0 = seed / tau_0, the pre-sample x = tau_0.
    bool start(const double* theta, const Sample& sample, int order, VolatilityWork& w) const noexcept
    {
        const std::size_t width = this->width(), pw = packed_size(width);
        const double tau = w.components[1], g = w.components[0], rest = 1.0 - theta[lambda1] - theta[lambda2];
        double* Dtau = slot_first(w, dtau_slot);
        double* Dg = slot_first(w, dg_slot);
        double* dsum = slot_first(w, sum_slot);
        std::fill_n(Dtau, width, 0.0);
        Dtau[lambda0] = 1.0 / rest;
        const double* z = k_ ? sample.variance_design.data() : nullptr;
        for (std::size_t j = 0; j < k_; ++j) Dtau[exog_begin + j] = z[j] / rest;
        Dtau[lambda1] = Dtau[lambda2] = tau / rest;
        for (std::size_t a = 0; a < width; ++a) Dg[a] = -g * Dtau[a] / tau;
        double* Stau = order >= 2 ? slot_second(w, dtau_slot) : nullptr;
        double* Sg = order >= 2 ? slot_second(w, dg_slot) : nullptr;
        if (order >= 2) {
            // S_tau = (D_tau eps' + eps D_tau') / (1 - Lambda), eps = e_lambda1 + e_lambda2;
            // S_g = -g S_tau / tau + 2 g D_tau D_tau' / tau^2.
            std::fill_n(Stau, pw, 0.0);
            for (std::size_t b = 0; b < width; ++b) {
                add_pair(Stau, width, lambda1, b, Dtau[b] / rest);
                add_pair(Stau, width, lambda2, b, Dtau[b] / rest);
            }
            for (std::size_t a = 0; a < width; ++a)
                for (std::size_t b = a; b < width; ++b) {
                    const std::size_t i = packed(width, a, b);
                    Sg[i] = -g * Stau[i] / tau + 2.0 * g * Dtau[a] * Dtau[b] / (tau * tau);
                }
        }
        // sigma2_0 = seed: lambda_0 is constant.
        std::fill_n(w.l1, width, 0.0);
        if (order >= 2) std::fill_n(w.l2, pw, 0.0);
        if (block_) {
            std::fill_n(dsum, width, 0.0);
            if (order >= 2) std::fill_n(slot_second(w, sum_slot), pw, 0.0);
            return true;
        }
        for (std::size_t r = 0; r < window_; ++r) {
            std::copy_n(Dtau, width, w.first_ring + r * width);
            if (order >= 2) std::copy_n(Stau, pw, w.second_ring + r * pw);
        }
        for (std::size_t a = 0; a < width; ++a) dsum[a] = static_cast<double>(window_) * Dtau[a];
        if (order >= 2) {
            double* Ssum = slot_second(w, sum_slot);
            for (std::size_t i = 0; i < pw; ++i) Ssum[i] = static_cast<double>(window_) * Stau[i];
        }
        return true;
    }

    // lambda = log g + log tau: l1 = Dg / g + Dtau / tau,
    // l2 = Sg / g - Dg Dg' / g^2 + Stau / tau - Dtau Dtau' / tau^2.
    void log_derivatives(double g, double tau, const double* Dg, const double* Dtau, const double* Sg,
                         const double* Stau, int order, VolatilityWork& w) const noexcept
    {
        const std::size_t width = this->width();
        const double ig = 1.0 / g, it = 1.0 / tau;
        for (std::size_t a = 0; a < width; ++a) w.l1[a] = Dg[a] * ig + Dtau[a] * it;
        if (order < 2) return;
        for (std::size_t a = 0; a < width; ++a) {
            const double ga = Dg[a] * ig, ta = Dtau[a] * it;
            const std::size_t row = packed(width, a, a);
            for (std::size_t b = a; b < width; ++b) {
                const std::size_t i = row + b - a;
                w.l2[i] = (Sg[i] - ga * Dg[b]) * ig + (Stau[i] - ta * Dtau[b]) * it;
            }
        }
    }

    [[nodiscard]] std::size_t mean() const noexcept { return Coupled ? m_ : 0u; }
    [[nodiscard]] std::size_t shape_begin() const noexcept { return exog_begin + k_; }
    [[nodiscard]] bool feedback() const noexcept { return feedback_; }
    [[nodiscard]] std::size_t coupling() const noexcept { return feedback() ? width() : mean(); }
    [[nodiscard]] std::size_t coupling_offset() const noexcept { return feedback() ? 0u : own(); }

    std::size_t m_, k_, window_;
    bool block_, feedback_;
    Dual2<shapes> kappa_{};
};

}  // namespace scivolapi::detail
