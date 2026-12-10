#pragma once

#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace scivolapi {

// constant: h_t = sigma2, the mean model alone (p = q = 0).
// mf2: MF2-GARCH (Conrad and Engle 2025), h_t = g_t tau_t with a GJR(1,1)
// short-term component g and a long-term component tau driven by an average
// of g-standardized squared residuals over a window of `window` rows.
enum class VolatilityKind { garch, gjr, egarch, aparch, constant, mf2 };
// How a long-term component averages over its window: a rolling window of
// the last m rows, updated every row, or non-overlapping blocks of m rows,
// the component constant within a block.
enum class Window { rolling, block };
// The declared stationarity domain of the variance recursion.
//   covariance  GARCH, GJR, APARCH persistence < 1; EGARCH a stable beta
//               polynomial; MF2 Gamma < 1 (the textbook domains, the default);
//   integrated  GARCH, GJR, APARCH, MF2 persistence <= 1 (IGARCH admitted);
//   none        no stationarity condition: positivity only (GARCH, GJR,
//               APARCH; MF2 keeps its components' own conditions), any
//               finite beta (EGARCH).
enum class Stationarity { covariance, integrated, none };
enum class DensityKind {
    normal,
    student_t,
    skew_t,  // Hansen (1994)
    ged,
    generalized_hyperbolic,
    nig,
    hyperbolic,
    variance_gamma,
};

// The conditional variance in the mean (ARCH-in-mean): the mean adds
// archm * sigma_t (volatility) or archm * h_t (variance).
enum class InMean { none, volatility, variance };

// The conditional mean, one ARMAX equation:
//   y_t = r_t' b + archm g(h_t) + sum_{j<=ma} theta_j e_{t-j} + e_t,
// with the regressor row r_t = [1 (if constant), y_{t-1..t-ar}, HAR averages
// mean(y_{t-1..t-w}) for each window w, exogenous x_t (contemporaneous)] and,
// in the mean, g(h) = sqrt(h) or h (no term without one).
// The autoregressive part is either AR lags or HAR windows (AR(p) is HAR(1..p)).
// Exogenous regressors are named; their coefficients carry the names.
// No entries: the residuals are the data.
//
// With arma_errors (regression with ARMA errors, AR lags only, no variance in
// the mean) the AR lags act on the regression's errors instead of y:
//   u_t = y_t - c - beta' x_t,  u_t = sum_i phi_i u_{t-i} + sum_j theta_j e_{t-j} + e_t,
// so beta is x's whole effect on y_t and c is y's mean. Same coefficients and
// layout as the ARMAX equation; the residual is bilinear in (phi, c, beta).
struct MeanSpec {
    bool constant = false;
    std::size_t ar = 0;
    std::vector<std::size_t> har;   // HAR windows, strictly increasing
    std::vector<std::string> exog;  // exogenous regressor names, in column order
    std::size_t ma = 0;
    InMean in_mean = InMean::none;
    bool arma_errors = false;
    bool operator==(const MeanSpec&) const = default;

    // Entries of the regressor row r_t (the design).
    [[nodiscard]] std::size_t regressors() const noexcept
    {
        return (constant ? 1u : 0u) + ar + har.size() + exog.size();
    }
    [[nodiscard]] std::size_t width() const noexcept { return regressors() + (in_mean != InMean::none) + ma; }
    // Rows that only supply lags: the largest y lag a regressor uses.
    [[nodiscard]] std::size_t conditioning() const noexcept
    {
        return har.empty() ? ar : (ar > har.back() ? ar : har.back());
    }
};

// A standardized (zero mean, unit variance) innovation density and its
// estimated shape values, in theta order.
struct InnovationDensity {
    DensityKind density = DensityKind::normal;
    std::vector<double> shape;
};

// Every shape of a density by name: the estimated ones in theta order, then the
// constants its definition fixes (NIG: lambda = -1/2; Hyperbolic: lambda = 1).
std::vector<std::pair<std::string, double>> named_shapes(const InnovationDensity& density);
std::vector<std::pair<std::string, double>> derived_shapes(const InnovationDensity& density);

// What the generic machinery (fitting, inference, forecasting, the Python layer)
// may ask of a model. Consumers ask; they never inspect the specification.
struct ModelCapabilities {
    bool chart_covers_domain = true;     // z covers the domain apart from closed boundary faces
    bool density_free_recursion = true;  // the variance recursion does not involve the density's shapes
    bool likelihood_can_have_gradient_kinks = false; // moving residuals can cross a nondifferentiable likelihood face
    bool residual_kink_decomposition = false; // Jet can expose residual faces and their one-sided pieces
    std::size_t exact_variance_horizon = static_cast<std::size_t>(-1);  // horizons with exact variance forecasts
    // Horizons with exact forecasts of y's mean and variance (one with the
    // variance in the mean, whose E g(h) is not available in closed form).
    std::size_t exact_mean_horizon = static_cast<std::size_t>(-1);
};

// What the user asked for. Compiled once into a Model.
//
// Variance regressors z_t (contemporaneous, like the mean's) enter the
// recursion's state equation exactly as its intercept does: omega + delta' z_t
// in h_t (GARCH, GJR), log h_t (EGARCH) or sigma_t^delta (APARCH). Their
// coefficients end the volatility block and carry the regressors' names.
struct ModelSpec {
    MeanSpec mean;
    VolatilityKind volatility = VolatilityKind::garch;
    std::size_t p = 1;  // ARCH (squared-residual) lags; zero orders are supported
    std::size_t q = 1;  // GARCH (variance) lags; zero gives an ARCH recursion
    Stationarity stationarity = Stationarity::covariance;
    DensityKind density = DensityKind::normal;
    std::vector<std::string> variance_exog;  // variance regressor names, in column order
    // The long-term component's window (MF2): m rows, zero for families without one.
    std::size_t window = 0;
    Window window_kind = Window::rolling;
    bool operator==(const ModelSpec&) const = default;

    // Every regressor the model takes, in the column order of its x: the
    // mean's, then the variance's.
    [[nodiscard]] std::vector<std::string> regressors() const
    {
        std::vector<std::string> names = mean.exog;
        names.insert(names.end(), variance_exog.begin(), variance_exog.end());
        return names;
    }
    [[nodiscard]] std::size_t columns() const noexcept { return mean.exog.size() + variance_exog.size(); }
    // Whether the variance moves with the data, by shocks (p >= 1) or variance
    // regressors; the variance in the mean needs it to be identified.
    [[nodiscard]] bool variance_moves() const noexcept { return p > 0 || !variance_exog.empty(); }
};

enum class RestrictionType { interior_equality, closed_boundary };
enum class Identification { conditional, unidentified_under_null };

// theta_parent = offset + embedding theta_child. Each row of directions gives
// one tested coordinate in parent theta, at the corresponding null value.
struct Restriction {
    std::string name;
    ModelSpec parent, child;
    std::vector<RestrictionType> types;
    Identification identification = Identification::conditional;
    std::string condition;
    std::vector<double> offset, embedding, directions, null_values;
    // Child entries held at given values in the child's fit (NaN: estimated;
    // empty: none). Each is one more tested direction: the child is the
    // child model with these entries fixed.
    std::vector<double> child_fixed;

    // The model restricted to itself (no tested direction).
    [[nodiscard]] static Restriction identity(const ModelSpec& spec);
    // This restriction with the child's entries `values` (NaN: estimated)
    // also held fixed: a closed-boundary direction where a value is on a
    // closed bound of its domain, an interior one inside it. A value on an
    // excluded bound (omega = 0) has no regular law: the identification is
    // then unidentified_under_null.
    [[nodiscard]] Restriction fixing(std::span<const double> values) const;
    [[nodiscard]] Restriction then(const Restriction& next) const;
    [[nodiscard]] std::optional<std::vector<double>> embed(std::span<const double> theta) const;
    [[nodiscard]] std::optional<std::vector<double>> map_start(std::span<const double> theta) const;
    // A start for fitting the child: the projection, with the intercept scaled
    // by (1 - P_child) / (1 - P_parent) for the models' persistence P, which
    // keeps the unconditional level omega / (1 - P) of the variance state
    // (variance, E sigma^delta, or E log h). Removing a lag otherwise leaves an
    // intercept sized for the parent's persistence.
    [[nodiscard]] std::optional<std::vector<double>> warm_start(std::span<const double> theta) const;
    [[nodiscard]] bool on_face(std::span<const double> theta) const;
    [[nodiscard]] bool identified(std::span<const double> child_theta) const;
};

// Owns one comparison's input span and named exogenous columns (rows x
// columns, row-major). Each model takes the columns its regressors name. All
// recursions begin at first_scored with this fixed seed.
class ComparisonPlan {
public:
    ComparisonPlan(std::span<const double> y, std::size_t first_scored,
                   std::span<const double> x = {}, std::vector<std::string> names = {},
                   double variance_seed = std::numeric_limits<double>::quiet_NaN());
    [[nodiscard]] std::span<const double> y() const noexcept { return y_; }
    [[nodiscard]] std::span<const double> x() const noexcept { return x_; }
    [[nodiscard]] std::size_t columns() const noexcept { return names_.size(); }
    [[nodiscard]] const std::vector<std::string>& names() const noexcept { return names_; }
    [[nodiscard]] std::size_t first_scored() const noexcept { return first_; }
    [[nodiscard]] double variance_seed() const noexcept { return seed_; }
    [[nodiscard]] const std::shared_ptr<const void>& identity() const noexcept { return identity_; }
    [[nodiscard]] ComparisonPlan rescaled(double factor) const;

private:
    std::vector<double> y_, x_;
    std::vector<std::string> names_;
    std::size_t first_;
    double seed_;
    std::shared_ptr<const void> identity_ = std::make_shared<const unsigned char>(0);
};

// The sample plan: the observations, how the recursions are conditioned, and
// which rows the likelihood scores. The first `first_scored` rows only supply
// the mean's lags; the recursions start on the first scored row with variance
// `variance_seed` and pre-sample residuals zero. Borrows y (the caller keeps it
// alive) and owns the mean's regressor rows for the scored rows.
struct Sample {
    std::span<const double> y;
    double variance_seed = 0.0;    // h of the first scored row, constant in the parameters
    std::size_t first_scored = 0;  // conditioning rows
    std::vector<double> design;    // scored rows x regressors, row-major
    std::vector<double> variance_design;  // scored rows x variance regressors, row-major
    // With ARMA errors: the mean regressors x of the ar rows before the first
    // scored one (ar x exog, row-major), the errors' first lags.
    std::vector<double> presample_exog;

    [[nodiscard]] std::size_t size() const noexcept { return y.size(); }
    [[nodiscard]] std::size_t scored() const noexcept { return y.size() - first_scored; }
};

// A compiled model. Sole owner of the parameter layout, the theoretical domain,
// the coordinate map between theta and the unconstrained z, starting values and
// the sample plan. Every consumer (jet, optimizer, finalizer, Python) asks the
// Model; none defines these itself.
class Model {
public:
    explicit Model(const ModelSpec& spec);

    [[nodiscard]] const ModelSpec& spec() const noexcept { return spec_; }
    [[nodiscard]] std::size_t dimension() const noexcept { return names_.size(); }
    [[nodiscard]] const std::vector<std::string>& parameter_names() const noexcept { return names_; }
    // The variance's multiplicative components, when the family has several
    // (MF2: "short_term", "long_term"), whose product is the variance; Jet
    // paths report each one's path. Empty for a single recursion.
    [[nodiscard]] std::vector<std::string> component_names() const;

    // Sample plan for y and, with exogenous regressors, x (rows x spec().columns(),
    // row-major, aligned with y: the mean's columns, then the variance's).
    // Throws std::invalid_argument for unusable data, including negative
    // variance regressors where the family needs them nonnegative.
    [[nodiscard]] Sample prepare(std::span<const double> y, std::span<const double> x = {}) const;
    [[nodiscard]] Sample prepare(const ComparisonPlan& plan) const;

    // Exact, spec-representable immediate restrictions. Identification and
    // tangent coordinates belong to the model, not to its consumers.
    [[nodiscard]] std::vector<Restriction> restrictions() const;

    // Theoretical domain. Entries flagged in `fixed` (held at given values in a
    // fit) need only lie in the closure of their bounds (omega = 0 where the
    // likelihood is defined there).
    [[nodiscard]] bool feasible(std::span<const double> theta, std::span<const char> fixed = {}) const;
    // Where the likelihood itself is defined (may be wider than the domain).
    [[nodiscard]] bool evaluable(std::span<const double> theta) const;
    // Lower/upper bounds on theta (NaN = unbounded) and inequality constraints
    // c(theta) >= 0 beyond the bounds.
    void bounds(std::span<double> lower, std::span<double> upper) const;
    // Which finite bounds are representational endpoints of an open domain
    // (omega > 0 stored as the smallest normal, |rho| < 1, nu > 2): 1 where the
    // bound itself is excluded, 0 where it is closed (alpha >= 0, eta >= 0) or absent.
    void open_bounds(std::span<char> lower, std::span<char> upper) const;
    [[nodiscard]] std::size_t constraint_count() const noexcept;
    void constraints(std::span<const double> theta, std::span<double> values,
                     std::span<double> jacobian) const;
    // Which constraints are strict in the declared domain (persistence < 1,
    // a stable lag polynomial): 1 where c(theta) = 0 is excluded, stored as a
    // representational margin; 0 where it is part of the domain (alpha + gamma >= 0).
    void open_constraints(std::span<char> open) const;
    // The condition each constraint row declares, for reporting ("persistence < 1").
    [[nodiscard]] std::vector<std::string> constraint_names() const;

    // Active closed-domain face normals, row-major with dimension() columns.
    // Excludes representational chart margins at genuinely open boundaries.
    [[nodiscard]] std::vector<double> closed_face_normals(std::span<const double> theta) const;

    [[nodiscard]] std::vector<double> start(const Sample& sample) const;
    // Candidate starts for a multi-start fit: start(sample) first, then
    // structurally different regions where separate maxima occur (a
    // near-integrated variance recursion). All lie inside the domain.
    [[nodiscard]] std::vector<std::vector<double>> starts(const Sample& sample) const;

    // Exact data scaling: theta for data y maps to `scaled` for data y * factor
    // (exogenous regressors unchanged), with the same likelihood up to the change
    // of variables.
    void rescale(std::span<const double> theta, double factor, std::span<double> scaled) const;

    // Coordinate map theta = theta(z), always differentiated at the given z.
    void to_theta(std::span<const double> z, std::span<double> theta) const;
    [[nodiscard]] bool to_z(std::span<const double> theta, std::span<double> z) const;

    [[nodiscard]] ModelCapabilities capabilities() const noexcept;
    // 0: no gradient kink from this residual; 1: finite absolute-value kink;
    // NaN: a moving estimated power makes the face non-Lipschitz. `future`
    // counts scored rows following this residual, excluding unused lag terms.
    [[nodiscard]] double residual_kink_order(std::span<const double> theta, std::size_t future) const;
    // The persistence of the variance recursion at theta, the quantity the
    // stationarity condition bounds by one, as the volatility family defines it
    // (GARCH: sum alpha + sum beta; GJR and APARCH weight the coefficients by
    // density moments; EGARCH: sum beta; constant variance: zero). NaN where a
    // moment it needs does not exist.
    [[nodiscard]] double persistence(std::span<const double> theta) const;
    // Whether theta is on the persistence face: the family declares a
    // stationarity condition on the persistence (not under stationarity
    // "none") and the persistence is within the active-constraint tolerance of
    // its limit (1, or the strict condition's floating-point margin below 1).
    // Daily returns' likelihoods can have several separate maxima there.
    [[nodiscard]] bool on_persistence_face(std::span<const double> theta) const;
    // Exact stationary E[h], as the volatility family computes it (GARCH, GJR
    // and APARCH at delta = 2: omega/(1-persistence); EGARCH: its stationary
    // exponential-moment product). Infinity means a divergent moment; NaN means
    // unavailable (variance regressors, whose means are unknown), nonstationary,
    // invalid, or not representable in double precision.
    [[nodiscard]] double unconditional_variance(std::span<const double> theta) const;
    // The news impact curve (Engle and Ng 1993): the next variance at each
    // latest residual, with the lagged variances at `variance` and the earlier
    // residuals' terms at their expectation given it, and variance regressors at
    // zero. NaN `variance`: the
    // stationary level of the recursion's state, from which a simulation
    // starts (E[h] for GARCH and GJR, exp(E log h) for EGARCH, (E sigma^delta)^(2/delta)
    // for APARCH); throws std::domain_error when theta is nonstationary.
    [[nodiscard]] std::vector<double> news_impact(std::span<const double> theta, std::span<const double> residuals,
                                                  double variance = std::numeric_limits<double>::quiet_NaN()) const;
    // Stationary E[y] = intercept/(1-sum AR-sum HAR), the intercept including
    // archm E[h] with the variance in the mean. NaN for an unstable implied AR
    // polynomial, exogenous regressors whose means are unknown, or sigma in
    // the mean (E sigma is not available).
    [[nodiscard]] double unconditional_mean(std::span<const double> theta) const;
    // The innovation density at theta.
    [[nodiscard]] InnovationDensity innovation_density(std::span<const double> theta) const;
    // Same mean/variance equation with Gaussian innovations, for QMLE scores.
    [[nodiscard]] Model gaussian_model() const;
    // The theta with the same variance path as the Gaussian model at u (u: the
    // Gaussian model's parameters, then this model's shapes); with `jacobian`,
    // d theta/du (dimension^2); with `g`, sum_i g_i d2 theta_i/du du' added to
    // `curvature`. The identity unless the recursion uses the density (EGARCH
    // centres |z| with the density's E|z|). False where a moment it needs does
    // not exist.
    bool from_gaussian(std::span<const double> u, std::span<double> theta, std::span<double> jacobian = {},
                       std::span<const double> g = {}, std::span<double> curvature = {}) const;
    // Its inverse.
    bool to_gaussian(std::span<const double> theta, std::span<double> u) const;
    // Conventional dynamic-mean df adjustment for residual portmanteau tests.
    [[nodiscard]] std::size_t residual_degrees_of_freedom() const noexcept;
    // A representational endpoint of an open scalar/stability bound is not
    // an attained interior estimate. Ordinary information-based diagnostic
    // laws are unavailable there, even if an optimizer reports convergence.
    // Entries flagged in `fixed` are not estimates and are skipped.
    [[nodiscard]] bool at_open_bound(std::span<const double> theta, std::span<const char> fixed = {}) const;
    [[nodiscard]] bool constant_variance() const noexcept;
    // E[(|z|-gamma*z)^power]; NaN if the moment does not exist or cannot be evaluated.
    [[nodiscard]] double innovation_power_moment(std::span<const double> theta, double gamma, double power) const;

private:
    ModelSpec spec_;
    std::vector<std::string> names_;
    std::vector<std::string> constraint_names_;
    std::vector<char> open_constraints_;
    std::size_t family_constraints_ = 0;  // the volatility family's own rows, last
};

}  // namespace scivolapi
