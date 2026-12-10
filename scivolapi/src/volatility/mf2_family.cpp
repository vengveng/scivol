// MF2-GARCH (Conrad and Engle 2025): block [alpha, gamma, beta, lambda0,
// lambda1, lambda2, delta_1..k], sigma2_t = g_t tau_t (see Mf2Volatility).
// The regressors add to the long-term intercept lambda0; the short-term
// component is dimensionless with E[g] = 1.
//
// Domain: alpha, beta, lambda1, lambda2, delta >= 0, alpha + gamma >= 0,
// lambda0 > 0, the short-term persistence phi = alpha + kappa gamma + beta < 1
// (kappa = E[z^2 1(z < 0)]) and lambda1 + lambda2 < 1, the conditions under
// which each component is defined (the paper's Assumptions 2 and 3, with
// closed positivity). Covariance stationarity of the returns adds Gamma < 1
// (Theorem 1), the persistence:
//   rolling  Gamma = lambda2 phi + lambda1 phi4 S / m,  S = sum_{j=1..m} phi^(j-1),
//   block    Gamma = phi^(m-1) (lambda2 phi + lambda1 phi4),
// phi4 = alpha E[z^4] + gamma E[z^4 1(z < 0)] + beta. Gamma bounds the
// recursion E[g_t tau_t] = c + ... whose coefficients sum to Gamma (rolling:
// an AR(m) with nonnegative coefficients; block: one step per block).
// The domain needs constraints the z charts do not represent, so the
// automatic path fits in theta.

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../density/moments.hpp"
#include "../model_layout.hpp"
#include "../restriction_builder.hpp"
#include "families.hpp"
#include "family_common.hpp"
#include "mf2.hpp"

namespace scivolapi::detail {
namespace {

constexpr std::size_t alpha = 0, gamma = 1, beta = 2, lambda0 = 3, lambda1 = 4, lambda2 = 5;
constexpr std::size_t max_window = 2520;
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double nan = std::numeric_limits<double>::quiet_NaN();

// The density moments Gamma uses, with shape gradients (order >= 1).
struct Moments {
    MomentResult kappa;          // E[z^2 1(z < 0)]
    MomentResult fourth;         // E[z^4]
    MomentResult negative_fourth;  // E[z^4 1(z < 0)]
    bool divergent = false;      // E[z^4] is infinite
};

// E[z^4 1(z < 0)] from E[(|z| - c z)^4] = (1 - c)^4 P + (1 + c)^4 N at c = 0
// and 1/2 (P + N = E z^4): N = (16 E[(|z| - z/2)^4] - E z^4) / 80.
bool moments(const Layout& l, const double* theta, int order, Moments& out)
{
    const double* shape = l.shape_count ? theta + l.shapes : nullptr;
    if (!negative_second_moment(l.density, shape, order, out.kappa)) return false;
    MomentResult half;
    if (power_moment(l.density, shape, 0.0, 4.0, order, out.fourth)
        && power_moment(l.density, shape, 0.5, 4.0, order, half) && std::isfinite(out.fourth.value)) {
        out.negative_fourth = half;
        out.negative_fourth.value = (16.0 * half.value - out.fourth.value) / 80.0;
        for (std::size_t a = 0; a < l.shape_count; ++a)
            out.negative_fourth.gradient[a] = (16.0 * half.gradient[a] - out.fourth.gradient[a]) / 80.0;
        return true;
    }
    double fourth = 0.0;
    out.divergent = standardized_moment(l.density, shape, 4, fourth) && fourth == inf;
    return false;
}

class Mf2 final : public VolatilityFamily {
public:
    using VolatilityFamily::persistence;
    const char* component() const noexcept override { return "MF2GARCH"; }

    void validate(const ModelSpec& spec) const override
    {
        if (spec.p != 1 || spec.q != 1)
            throw std::invalid_argument("MF2-GARCH has a GJR(1,1) short-term component: p = q = 1");
        if (spec.window < 1 || spec.window > max_window)
            throw std::invalid_argument("the MF2-GARCH window must be between 1 and 2520 rows");
    }
    bool takes_orders() const noexcept override { return false; }
    std::vector<std::string> component_names() const override { return {"short_term", "long_term"}; }
    std::size_t intercept(const Layout&) const noexcept override { return lambda0; }
    bool chart_covers_domain(const ModelSpec&) const noexcept override { return false; }

    std::size_t size(const ModelSpec& spec) const noexcept override { return 6 + spec.variance_exog.size(); }
    bool regressors_nonnegative() const noexcept override { return true; }

    void names(const ModelSpec&, std::string* names) const override
    {
        for (const char* name : {"alpha", "gamma", "beta", "lambda0", "lambda1", "lambda2"}) *names++ = name;
    }

    void chart(const ModelSpec&, Layout& l) const override
    {
        const std::size_t v = l.volatility;
        l.scalar_at(v + alpha, 0.0, inf, true);
        l.scalar_at(v + gamma, -inf, inf);
        l.scalar_at(v + beta, 0.0, inf, true);
        l.scalar_at(v + lambda0, 0.0, inf);
        l.scalar_at(v + lambda1, 0.0, inf, true);
        l.scalar_at(v + lambda2, 0.0, inf, true);
    }

    bool evaluable(const ModelSpec& spec, const double* block) const noexcept override
    {
        return Mf2Volatility<NormalDensity>(spec).evaluable(block);
    }

    bool persistence_condition(const ModelSpec& spec) const noexcept override
    {
        return spec.stationarity != Stationarity::none;
    }

    bool persistence(const Layout& l, const double* theta, int order, double& value,
                     double* gradient) const noexcept override
    {
        const double* b = theta + l.volatility;
        Moments m;
        const bool available = moments(l, theta, order, m);
        if (!available && !m.divergent) return false;
        const double kappa = m.kappa.value, phi = b[alpha] + kappa * b[gamma] + b[beta];
        const double W = static_cast<double>(window(l));
        // Gamma = lambda2 P(phi) + lambda1 phi4 Q(phi).
        double P = 0.0, dP = 0.0, Q = 0.0, dQ = 0.0;
        if (block(l)) {
            P = std::pow(phi, W);
            dP = W * std::pow(phi, W - 1.0);
            Q = std::pow(phi, W - 1.0);
            dQ = W > 1.0 ? (W - 1.0) * std::pow(phi, W - 2.0) : 0.0;
        } else {
            P = phi;
            dP = 1.0;
            double power = 1.0, previous = 0.0;  // S = sum_{j=1..m} phi^(j-1), S' = sum (j-1) phi^(j-2)
            for (std::size_t j = 1; j <= window(l); ++j) {
                Q += power;
                if (j >= 2) dQ += static_cast<double>(j - 1) * previous;
                previous = power;
                power *= phi;
            }
            Q /= W;
            dQ /= W;
        }
        const bool shocks = b[alpha] != 0.0 || b[gamma] != 0.0;
        if (!available && b[lambda1] != 0.0) {  // E[z^4] diverges: so does Gamma (or its alpha, gamma slope)
            if (shocks) value = inf;
            if (shocks || order >= 1) return false;
        }
        const double phi4 = available ? b[alpha] * m.fourth.value + b[gamma] * m.negative_fourth.value + b[beta]
                                      : b[beta];
        value = b[lambda2] * P + b[lambda1] * phi4 * Q;
        if (!std::isfinite(value)) return false;
        if (order < 1) return true;
        std::fill_n(gradient, l.dimension, 0.0);
        const double dphi = b[lambda2] * dP + b[lambda1] * phi4 * dQ, dphi4 = b[lambda1] * Q;
        double* g = gradient + l.volatility;
        g[alpha] = dphi + dphi4 * (available ? m.fourth.value : 0.0);
        g[gamma] = dphi * kappa + dphi4 * (available ? m.negative_fourth.value : 0.0);
        g[beta] = dphi + dphi4;
        g[lambda1] = phi4 * Q;
        g[lambda2] = P;
        for (std::size_t s = 0; s < l.shape_count; ++s) {
            double v = dphi * b[gamma] * m.kappa.gradient[s];
            if (available) v += dphi4 * (b[alpha] * m.fourth.gradient[s] + b[gamma] * m.negative_fourth.gradient[s]);
            gradient[l.shapes + s] = v;
        }
        return true;
    }

    void constraint_rows(const ModelSpec&, std::vector<ConstraintRow>& rows) const override
    {
        rows.push_back({"alpha + gamma >= 0", false});
        rows.push_back({"short-term persistence < 1", true});
        rows.push_back({"lambda1 + lambda2 < 1", true});
    }

    void constraints(const Layout& l, const double* theta, double* values, double* jacobian) const override
    {
        const std::size_t v = l.volatility, d = l.dimension;
        const double* b = theta + v;
        values[0] = b[alpha] + b[gamma];
        jacobian[v + alpha] = jacobian[v + gamma] = 1.0;
        MomentResult kappa;
        if (negative_second_moment(l.density, l.shape_count ? theta + l.shapes : nullptr, 1, kappa)) {
            values[1] = 1.0 - b[alpha] - kappa.value * b[gamma] - b[beta];
            double* row = jacobian + d;
            row[v + alpha] = row[v + beta] = -1.0;
            row[v + gamma] = -kappa.value;
            for (std::size_t s = 0; s < l.shape_count; ++s) row[l.shapes + s] = -b[gamma] * kappa.gradient[s];
        } else {
            values[1] = -1.0;  // the moment does not exist here: report violation
        }
        values[2] = 1.0 - b[lambda1] - b[lambda2];
        jacobian[2 * d + v + lambda1] = jacobian[2 * d + v + lambda2] = -1.0;
    }

    // Short-term persistence 0.9 (a leverage-heavy shock share, as daily
    // returns have), long-term lambda1 = 0.1, lambda2 = 0.8 at the data's level.
    void start(const Layout& l, double seed, double* theta) const override
    {
        double* b = theta + l.volatility;
        b[alpha] = 0.02;
        b[gamma] = 0.10;
        b[beta] = 0.83;
        b[lambda1] = 0.10;
        b[lambda2] = 0.80;
        b[lambda0] = seed * (1.0 - b[lambda1] - b[lambda2]);
    }

    bool lagged_variance_start(const Layout& l, double seed, double persistence, double shock,
                               double* theta) const override
    {
        if (persistence < shock) return false;  // beta >= 0
        start(l, seed, theta);
        double* b = theta + l.volatility;
        b[alpha] = 0.5 * shock;
        b[gamma] = shock;  // alpha + gamma / 2 = shock at kappa = 1/2
        b[beta] = persistence - shock;
        return true;
    }

    void rescale(const Layout& l, const double* theta, double factor, double* scaled) const override
    {
        scaled[l.volatility + lambda0] = theta[l.volatility + lambda0] * factor * factor;
        for (std::size_t k = 0; k < l.vexog_count; ++k) scaled[l.vexog + k] = theta[l.vexog + k] * factor * factor;
    }

    // The intercept 1 - phi involves kappa.
    bool density_free_recursion() const noexcept override { return false; }

    // Same alpha, gamma, beta: the Gaussian model's path is the product of
    // g_G = c g and tau_G = tau / c with c = A / A_G, A = 1 - alpha - kappa
    // gamma - beta and A_G its Gaussian value (kappa = 1/2), so theta's
    // lambda0 and delta are the Gaussian ones times r = A_G / A.
    bool from_gaussian(const Layout& l, const double* u, double* theta, double* jacobian, const double* g,
                       double* curvature) const noexcept override
    {
        const int order = g ? 2 : jacobian ? 1 : 0;
        MomentResult kappa;
        if (!negative_second_moment(l.density, l.shape_count ? u + l.shapes : nullptr, order, kappa)) return false;
        const double* b = u + l.volatility;
        const double gaussian = 1.0 - b[alpha] - 0.5 * b[gamma] - b[beta];
        const double own = 1.0 - b[alpha] - kappa.value * b[gamma] - b[beta];
        if (!(gaussian > 0.0) || !(own > 0.0)) return false;
        const double r = gaussian / own;
        // dr over v = [alpha, gamma, beta, shapes] (indices in theta).
        const std::size_t d = l.dimension, nv = 3 + l.shape_count;
        std::size_t index[3 + max_shapes];
        double dN[3 + max_shapes] = {}, dD[3 + max_shapes] = {}, dr[3 + max_shapes];
        for (std::size_t j = 0; j < 3; ++j) index[j] = l.volatility + j;
        for (std::size_t s = 0; s < l.shape_count; ++s) index[3 + s] = l.shapes + s;
        dN[alpha] = -1.0, dN[gamma] = -0.5, dN[beta] = -1.0;
        dD[alpha] = -1.0, dD[gamma] = -kappa.value, dD[beta] = -1.0;
        for (std::size_t s = 0; s < l.shape_count; ++s) dD[3 + s] = -b[gamma] * kappa.gradient[s];
        for (std::size_t j = 0; j < nv; ++j) dr[j] = (dN[j] - r * dD[j]) / own;
        std::vector<std::size_t> scaled{l.volatility + lambda0};
        for (std::size_t k = 0; k < l.vexog_count; ++k) scaled.push_back(l.vexog + k);
        double weighted = 0.0;  // sum_j g_j u_j over the scaled entries
        for (std::size_t j : scaled) {
            theta[j] = u[j] * r;
            if (jacobian) {
                jacobian[j * d + j] = r;
                for (std::size_t a = 0; a < nv; ++a) jacobian[j * d + index[a]] = u[j] * dr[a];
            }
            if (g) {
                weighted += g[j] * u[j];
                for (std::size_t a = 0; a < nv; ++a) {
                    curvature[j * d + index[a]] += g[j] * dr[a];
                    curvature[index[a] * d + j] += g[j] * dr[a];
                }
            }
        }
        if (g) {
            // d2r = -(dN dD' + dD dN') / D^2 - N d2D / D^2 + 2 N dD dD' / D^3, with
            // d2D[gamma, s] = -kappa_s, d2D[s, s'] = -gamma kappa_ss'.
            auto d2D = [&](std::size_t a, std::size_t c) {
                if (a > c) std::swap(a, c);
                if (a == gamma && c >= 3) return -kappa.gradient[c - 3];
                if (a >= 3) return -b[gamma] * kappa.hessian[packed(l.shape_count, a - 3, c - 3)];
                return 0.0;
            };
            for (std::size_t a = 0; a < nv; ++a)
                for (std::size_t c = 0; c < nv; ++c) {
                    const double second = (-(dN[a] * dD[c] + dD[a] * dN[c]) - gaussian * d2D(a, c)) / (own * own)
                        + 2.0 * gaussian * dD[a] * dD[c] / (own * own * own);
                    curvature[index[a] * d + index[c]] += weighted * second;
                }
        }
        return true;
    }

    bool to_gaussian(const Layout& l, const double* theta, double* u) const noexcept override
    {
        MomentResult kappa;
        if (!negative_second_moment(l.density, l.shape_count ? theta + l.shapes : nullptr, 0, kappa)) return false;
        const double* b = theta + l.volatility;
        const double gaussian = 1.0 - b[alpha] - 0.5 * b[gamma] - b[beta];
        const double own = 1.0 - b[alpha] - kappa.value * b[gamma] - b[beta];
        if (!(gaussian > 0.0) || !(own > 0.0)) return false;
        const double r = gaussian / own;
        u[l.volatility + lambda0] = theta[l.volatility + lambda0] / r;
        for (std::size_t k = 0; k < l.vexog_count; ++k) u[l.vexog + k] = theta[l.vexog + k] / r;
        return true;
    }

    // E[g tau]: rolling, the stationary value of the AR(m) moment recursion;
    // block, its average over the block's rows (the returns are periodic).
    double unconditional_variance(const Model&, const Layout& l, std::span<const double> theta) const override
    {
        return variance(l, theta.data());
    }

    double simulation_seed(const Layout& l, const double* theta) const override
    {
        double persistence = 0.0;
        if (!this->persistence(l, theta, 0, persistence, nullptr) || !(persistence < 1.0))
            throw std::domain_error(nonstationary_message);
        const double value = variance(l, theta);
        if (!(value > 0.0) || !std::isfinite(value)) throw std::domain_error(nonstationary_message);
        return value;
    }

    double variance(const Layout& l, const double* theta) const
    {
        Coefficients c;
        if (!coefficients(l, theta, c)) return c.divergent ? inf : nan;
        double persistence = 0.0;
        if (!this->persistence(l, theta, 0, persistence, nullptr)) return persistence == inf ? inf : nan;
        if (persistence >= 1.0) return inf;
        const double* b = theta + l.volatility;
        const std::size_t m = window(l);
        const double W = static_cast<double>(m), level = b[lambda0] / (1.0 - b[lambda1] - b[lambda2]);
        double value = 0.0;
        if (!block(l)) {
            double sum = 0.0, power = 1.0;  // sum_{j=1..m} (1 - phi^j)
            for (std::size_t j = 1; j <= m; ++j) sum += 1.0 - (power *= c.phi);
            value = (b[lambda0] + level * (b[lambda2] * (1.0 - c.phi) + b[lambda1] * sum / W)) / (1.0 - persistence);
        } else {
            // M = E[g tau] at a block's first row; the rows j of the previous
            // block enter through E[g_s tau z_j^2], s - j = m - j rows later.
            double sum = 0.0;
            for (std::size_t j = 0; j < m; ++j) {
                const double later = static_cast<double>(m - j);
                sum += level * (1.0 - std::pow(c.phi, later))
                    + std::pow(c.phi, later - 1.0) * c.phi4 * (1.0 - std::pow(c.phi, static_cast<double>(j))) * level;
            }
            const double M = (b[lambda0] + b[lambda2] * (1.0 - std::pow(c.phi, W)) * level + b[lambda1] * sum / W)
                / (1.0 - persistence);
            double average = 0.0, power = 1.0;
            for (std::size_t i = 0; i < m; ++i, power *= c.phi) average += level + power * (M - level);
            value = average / W;
        }
        return std::isfinite(value) && value > 0.0 ? value : nan;
    }

    // E[sigma2_s] from the filtered row T = observed (g_T, tau_T known):
    //   E g_s = 1 + phi^(s-T) (g_T - 1),
    //   E tau_s = L_s + lambda1 / m sum_j E x_{s-j} + lambda2 E tau_{s-1}  (update rows),
    //   E[g_s tau_s] = L_s E g_s + lambda2 E[g_s tau_{s-1}] + lambda1 / m sum_j E[g_s x_{s-j}],
    //   E[g_s tau_{s-1}] = (1 - phi) E tau_{s-1} + phi E[g_{s-1} tau_{s-1}],
    //   E[g_s x_k] = (1 - phi^(s-k)) E tau_k + phi^(s-k-1) phi4 E[g_k tau_k]   (k >= T),
    //   E[g_s x_k] = E g_s x_k   (k < T, x observed; tau_0 before the sample),
    // and between block updates E[g_s tau_s] = E[g_s tau_{s-1}].
    void variance_forecast(const Layout& l, const double* theta, const FilteredPaths& r,
                           std::span<double> out) const override
    {
        if (out.empty()) return;
        Coefficients c;
        const bool available = coefficients(l, theta, c);
        if (!available && !c.divergent) throw std::domain_error("the density's moments are not available at theta");
        const double* b = theta + l.volatility;
        const std::size_t T = r.observed, H = out.size(), m = window(l);
        const double W = static_cast<double>(m);
        const double* path = r.components.data();
        const double tau0 = path[1];
        std::vector<double> Eg(H), Et(H), Egt(H);
        auto x = [&](std::ptrdiff_t k) {  // observed x_k
            return k < 0 ? tau0 : r.e[k] * r.e[k] / path[2 * k];
        };
        Eg[0] = path[2 * T];
        Et[0] = path[2 * T + 1];
        Egt[0] = r.next_variance;
        out[0] = Egt[0];
        for (std::size_t f = 1; f < H; ++f) {
            const std::size_t s = T + f;
            Eg[f] = 1.0 + std::pow(c.phi, static_cast<double>(f)) * (Eg[0] - 1.0);
            const double lagged = (1.0 - c.phi) * Et[f - 1] + c.phi * Egt[f - 1];
            if (block(l) && s % m != 0) {
                Et[f] = Et[f - 1];
                Egt[f] = lagged;
            } else {
                const double level = b[lambda0] + r.regressor_term(f);
                double sx = 0.0, sgx = 0.0;
                for (std::size_t j = 1; j <= m; ++j) {
                    const std::ptrdiff_t k = static_cast<std::ptrdiff_t>(s) - static_cast<std::ptrdiff_t>(j);
                    if (k < static_cast<std::ptrdiff_t>(T)) {
                        sx += x(k);
                        sgx += Eg[f] * x(k);
                    } else {
                        const std::size_t i = static_cast<std::size_t>(k) - T;
                        const double later = static_cast<double>(j);
                        sx += Et[i];
                        sgx += (1.0 - std::pow(c.phi, later)) * Et[i]
                            + (c.phi4 == inf ? inf : std::pow(c.phi, later - 1.0) * c.phi4 * Egt[i]);
                    }
                }
                Et[f] = level + b[lambda1] * sx / W + b[lambda2] * Et[f - 1];
                Egt[f] = level * Eg[f] + b[lambda2] * lagged + b[lambda1] * sgx / W;
            }
            out[f] = Egt[f];
        }
    }

    // The next variance at each latest residual e, from g = 1, tau = v (so
    // sigma2 = v) and the window's earlier rows at E x = tau:
    //   g' = 1 - phi + (alpha + gamma 1(e < 0)) e^2 / v + beta,
    //   tau' = lambda0 + lambda1 (e^2 + (m - 1) v) / m + lambda2 v  (rolling; v within a block).
    void news_impact(const Layout& l, const double* theta, double v, std::span<const double> e,
                     std::span<double> out) const override
    {
        MomentResult kappa;
        if (!negative_second_moment(l.density, l.shape_count ? theta + l.shapes : nullptr, 0, kappa))
            throw std::domain_error("the density's negative second moment is not available at theta");
        const double* b = theta + l.volatility;
        const double W = static_cast<double>(window(l)), a = 1.0 - b[alpha] - kappa.value * b[gamma];
        for (std::size_t k = 0; k < e.size(); ++k) {
            const double e2 = e[k] * e[k];
            const double g = a + (b[alpha] + (e[k] < 0.0 ? b[gamma] : 0.0)) * e2 / v;
            const double tau = block(l) ? v : b[lambda0] + b[lambda1] * (e2 + (W - 1.0) * v) / W + b[lambda2] * v;
            out[k] = g * tau;
        }
    }

    // MF2 nests GJR-GARCH(1,1) at lambda1 = lambda2 = 0 with omega =
    // lambda0 (1 - phi), not a coordinate restriction; and at lambda1 = 0
    // lambda2 is unidentified. Only the generic restrictions (regressors,
    // mean) apply.
    void restrictions(const Layout&, RestrictionBuilder&) const override {}

    bool identified(const Layout& l, const double* theta) const override
    {
        const double* b = theta + l.volatility;
        return b[lambda1] != 0.0 && (b[alpha] != 0.0 || b[gamma] != 0.0);
    }

private:
    static std::size_t window(const Layout& l) noexcept { return l.window; }
    static bool block(const Layout& l) noexcept { return l.window_kind == Window::block; }

    struct Coefficients {
        double phi = nan, phi4 = nan;
        bool divergent = false;
    };
    // phi and phi4 at theta; phi4 infinite (and false) where E z^4 diverges.
    static bool coefficients(const Layout& l, const double* theta, Coefficients& c)
    {
        const double* b = theta + l.volatility;
        Moments m;
        const bool available = moments(l, theta, 0, m);
        if (!available && !m.divergent) return false;
        c.phi = b[alpha] + m.kappa.value * b[gamma] + b[beta];
        c.phi4 = available ? b[alpha] * m.fourth.value + b[gamma] * m.negative_fourth.value + b[beta]
                           : (b[alpha] != 0.0 || b[gamma] != 0.0 ? inf : b[beta]);
        c.divergent = !available;
        return available || c.phi4 != inf;
    }
};

const Mf2 instance;

}  // namespace

const VolatilityFamily& mf2_family() noexcept { return instance; }

}  // namespace scivolapi::detail
