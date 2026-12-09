// MARK: - Transparent Scalar Distribution Value Type

/// Closed, optimizer-transparent specification of any scalar probability distribution.
///
/// Every method dispatches exhaustively via `@inlinable` switches onto `DistributionRecipes` and
/// `TruncatedRecipes`, preserving full visibility for symbolic IR compilers and constant-hoisting passes.
public enum ScalarDistribution<Value> {
    case uniform(min: Value, max: Value)
    case normal(mean: Value, std: Value)
    case triangular(min: Value, mode: Value, max: Value)
    case pert(min: Value, mode: Value, max: Value)
    case logNormal(mu: Value, sigma: Value)
    case studentT(df: Value, loc: Value, scale: Value)
    case beta(alpha: Value, beta: Value)
    case gamma(shape: Value, scale: Value)
    case exponential(rate: Value)
    case bernoulli(probability: Value)
    case categorical(weights: [Value], values: [Value])
    case discreteUniform(min: Value, max: Value)
    case geometric(probability: Value)
    case poisson(rate: Value)
    case negativeBinomial(successes: Value, probability: Value)
    case binomial(trials: Value, probability: Value)

    /// Canonical catalog identifier for this distribution.
    @inlinable
    public var id: DistributionID {
        switch self {
        case .uniform: .uniform

        case .normal: .normal

        case .triangular: .triangular

        case .pert: .pert

        case .logNormal: .logNormal

        case .studentT: .studentT

        case .beta: .beta

        case .gamma: .gamma

        case .exponential: .exponential

        case .bernoulli: .bernoulli

        case .categorical: .categorical

        case .discreteUniform: .discreteUniform

        case .geometric: .geometric

        case .poisson: .poisson

        case .negativeBinomial: .negativeBinomial

        case .binomial: .binomial
        }
    }

    /// Samples directly from this distribution using the fast primitive recipe on `backend`.
    @inlinable
    public func sample<B: DistributionBackend>(using backend: inout B) -> Value where B.Value == Value {
        switch self {
        case let .uniform(min, max):
            DistributionRecipes.uniformSample(min: min, max: max, using: &backend)

        case let .normal(mean, std):
            DistributionRecipes.normalSample(mean: mean, std: std, using: &backend)

        case let .triangular(min, mode, max):
            DistributionRecipes.triangularSample(min: min, mode: mode, max: max, using: &backend)

        case let .pert(min, mode, max):
            DistributionRecipes.pertSample(min: min, mode: mode, max: max, using: &backend)

        case let .logNormal(mu, sigma):
            DistributionRecipes.logNormalSample(mu: mu, sigma: sigma, using: &backend)

        case let .studentT(df, loc, scale):
            DistributionRecipes.studentTSample(df: df, loc: loc, scale: scale, using: &backend)

        case let .beta(alpha, beta):
            DistributionRecipes.betaSample(alpha: alpha, beta: beta, using: &backend)

        case let .gamma(shape, scale):
            DistributionRecipes.gammaSample(shape: shape, scale: scale, using: &backend)

        case let .exponential(rate):
            DistributionRecipes.exponentialSample(rate: rate, using: &backend)

        case let .bernoulli(probability):
            DistributionRecipes.bernoulliSample(probability: probability, using: &backend)

        case let .categorical(weights, values):
            DistributionRecipes.categoricalSample(weights: weights, values: values, using: &backend)

        case let .discreteUniform(min, max):
            DistributionRecipes.discreteUniformSample(min: min, max: max, using: &backend)

        case let .geometric(probability):
            DistributionRecipes.geometricSample(probability: probability, using: &backend)

        case let .poisson(rate):
            DistributionRecipes.poissonSample(rate: rate, using: &backend)

        case let .negativeBinomial(successes, probability):
            DistributionRecipes.negativeBinomialSample(successes: successes, probability: probability, using: &backend)

        case let .binomial(trials, probability):
            DistributionRecipes.binomialSample(trials: trials, probability: probability, using: &backend)
        }
    }
}

extension ScalarDistribution {
    /// Evaluates the cumulative distribution function `F(x)` on `backend`.
    @inlinable
    public func cdf<B: DistributionBackend>(_ x: Value, using _: B.Type) -> Value where B.Value == Value {
        switch self {
        case let .uniform(min, max):
            DistributionRecipes.uniformCDF(x, min: min, max: max, using: B.self)

        case let .normal(mean, std):
            DistributionRecipes.normalCDF(x, mean: mean, std: std, using: B.self)

        case let .triangular(min, mode, max):
            DistributionRecipes.triangularCDF(x, min: min, mode: mode, max: max, using: B.self)

        case let .pert(min, mode, max):
            DistributionRecipes.pertCDF(x, min: min, mode: mode, max: max, using: B.self)

        case let .logNormal(mu, sigma):
            DistributionRecipes.logNormalCDF(x, mu: mu, sigma: sigma, using: B.self)

        case let .studentT(df, loc, scale):
            DistributionRecipes.studentTCDF(x, df: df, loc: loc, scale: scale, using: B.self)

        case let .beta(alpha, beta):
            DistributionRecipes.betaCDF(x, alpha: alpha, beta: beta, using: B.self)

        case let .gamma(shape, scale):
            DistributionRecipes.gammaCDF(x, shape: shape, scale: scale, using: B.self)

        case let .exponential(rate):
            DistributionRecipes.exponentialCDF(x, rate: rate, using: B.self)

        case let .bernoulli(probability):
            DistributionRecipes.bernoulliCDF(x, probability: probability, using: B.self)

        case let .categorical(weights, values):
            DistributionRecipes.categoricalCDF(x, weights: weights, values: values, using: B.self)

        case let .discreteUniform(min, max):
            DistributionRecipes.discreteUniformCDF(x, min: min, max: max, using: B.self)

        case let .geometric(probability):
            DistributionRecipes.geometricCDF(x, probability: probability, using: B.self)

        case let .poisson(rate):
            DistributionRecipes.poissonCDF(x, rate: rate, using: B.self)

        case let .negativeBinomial(successes, probability):
            DistributionRecipes.negativeBinomialCDF(x, successes: successes, probability: probability, using: B.self)

        case let .binomial(trials, probability):
            DistributionRecipes.binomialCDF(x, trials: trials, probability: probability, using: B.self)
        }
    }

    /// Evaluates the inverse cumulative distribution function `F^{-1}(u)` on `backend`.
    @inlinable
    public func invCDF<B: DistributionBackend>(u: Value, using _: B.Type) -> Value where B.Value == Value {
        switch self {
        case let .uniform(min, max):
            DistributionRecipes.uniformInvCDF(u: u, min: min, max: max, using: B.self)

        case let .normal(mean, std):
            DistributionRecipes.normalInvCDF(u: u, mean: mean, std: std, using: B.self)

        case let .triangular(min, mode, max):
            DistributionRecipes.triangularInvCDF(u: u, min: min, mode: mode, max: max, using: B.self)

        case let .pert(min, mode, max):
            DistributionRecipes.pertInvCDF(u: u, min: min, mode: mode, max: max, using: B.self)

        case let .logNormal(mu, sigma):
            DistributionRecipes.logNormalInvCDF(u: u, mu: mu, sigma: sigma, using: B.self)

        case let .studentT(df, loc, scale):
            DistributionRecipes.studentTInvCDF(u: u, df: df, loc: loc, scale: scale, using: B.self)

        case let .beta(alpha, beta):
            DistributionRecipes.betaInvCDF(u: u, alpha: alpha, beta: beta, using: B.self)

        case let .gamma(shape, scale):
            DistributionRecipes.gammaInvCDF(u: u, shape: shape, scale: scale, using: B.self)

        case let .exponential(rate):
            DistributionRecipes.exponentialInvCDF(u: u, rate: rate, using: B.self)

        case let .bernoulli(probability):
            DistributionRecipes.bernoulliInvCDF(u: u, probability: probability, using: B.self)

        case let .categorical(weights, values):
            DistributionRecipes.categoricalInvCDF(u: u, weights: weights, values: values, using: B.self)

        case let .discreteUniform(min, max):
            DistributionRecipes.discreteUniformInvCDF(u: u, min: min, max: max, using: B.self)

        case let .geometric(probability):
            DistributionRecipes.geometricInvCDF(u: u, probability: probability, using: B.self)

        case let .poisson(rate):
            DistributionRecipes.poissonInvCDF(u: u, rate: rate, using: B.self)

        case let .negativeBinomial(successes, probability):
            DistributionRecipes.negativeBinomialInvCDF(
                u: u, successes: successes, probability: probability, using: B.self)

        case let .binomial(trials, probability):
            DistributionRecipes.binomialInvCDF(u: u, trials: trials, probability: probability, using: B.self)
        }
    }

    /// Evaluates `F^{-1}(u)` with an optional pre-drawn Gaussian copula `latentNormal`, skipping `erfc` for Normal/LogNormal.
    @inlinable
    public func invCDF<B: DistributionBackend>(
        u: Value,
        latentNormal: Value?,
        using _: B.Type
    ) -> Value where B.Value == Value {
        if let z = latentNormal {
            switch self {
            case let .normal(mean, std):
                return DistributionRecipes.normalFromStandardNormal(
                    mean: mean, std: std, drawNormal: { z }, using: B.self)

            case let .logNormal(mu, sigma):
                return DistributionRecipes.logNormalFromStandardNormal(
                    mu: mu, sigma: sigma, drawNormal: { z }, using: B.self)

            case .uniform, .triangular, .pert, .studentT, .beta, .gamma, .exponential,
                .bernoulli, .categorical, .discreteUniform, .geometric, .poisson, .negativeBinomial, .binomial:
                break
            }
        }
        return invCDF(u: u, using: B.self)
    }

    /// Evaluates the interval-truncated inverse CDF on `[min, max]` for any scalar distribution.
    @inlinable
    public func truncatedInvCDF<B: DistributionBackend>(
        u: Value,
        min: Value?,
        max: Value?,
        using _: B.Type
    ) -> Value where B.Value == Value {
        if case let .categorical(weights, values) = self {
            return TruncatedRecipes.categoricalTruncatedInvCDF(
                u: u, weights: weights, values: values, min: min, max: max, using: B.self)
        }
        if id.isDiscrete {
            return TruncatedRecipes.discreteTruncatedInvCDF(
                u: u,
                min: min,
                max: max,
                baseCDF: { cdf($0, using: B.self) },
                baseInvCDF: { invCDF(u: $0, using: B.self) },
                using: B.self)
        }
        return TruncatedRecipes.continuousTruncatedInvCDF(
            u: u,
            min: min,
            max: max,
            baseCDF: { cdf($0, using: B.self) },
            baseInvCDF: { invCDF(u: $0, using: B.self) },
            using: B.self)
    }

    /// Samples directly from the interval-truncated distribution on `[min, max]` using a uniform draw on `backend`.
    @inlinable
    public func truncatedSample<B: DistributionBackend>(
        min: Value?,
        max: Value?,
        using backend: inout B
    ) -> Value where B.Value == Value {
        let u = backend.drawUniform01(for: id)
        return truncatedInvCDF(u: u, min: min, max: max, using: B.self)
    }

    /// Evaluates the interval-truncated CDF `F_T(x)` on `[min, max]` for any scalar distribution.
    @inlinable
    public func truncatedCDF<B: DistributionBackend>(
        _ x: Value,
        min: Value?,
        max: Value?,
        using _: B.Type
    ) -> Value where B.Value == Value {
        if case let .categorical(weights, values) = self {
            return TruncatedRecipes.categoricalTruncatedCDF(
                x, weights: weights, values: values, min: min, max: max, using: B.self)
        }
        if id.isDiscrete {
            return TruncatedRecipes.discreteTruncatedCDF(
                x, min: min, max: max, baseCDF: { cdf($0, using: B.self) }, using: B.self)
        }
        return TruncatedRecipes.continuousTruncatedCDF(
            x, min: min, max: max, baseCDF: { cdf($0, using: B.self) }, using: B.self)
    }
}

extension ScalarDistribution: Sendable where Value: Sendable {}
