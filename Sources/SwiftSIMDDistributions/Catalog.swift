// MARK: - Vector Width Catalog

/// Exhaustive catalog of every SIMD vector width exported by `SwiftSIMDDistributions`.
public enum SIMDVectorWidth: Int, CaseIterable, Sendable {
    case lanes2 = 2
    case lanes4 = 4
    case lanes8 = 8

    /// Number of IEEE-754 Binary64 lanes in this vector width.
    public var laneCount: Int { rawValue }

    /// Exact Swift type spelling required on every `SIMDDistributions` public SIMD overload.
    public var swiftTypeName: String {
        switch self {
        case .lanes2: "SIMD2<Double>"
        case .lanes4: "SIMD4<Double>"
        case .lanes8: "SIMD8<Double>"
        }
    }
}

/// Exhaustive catalog of every public evaluation width exported by `SwiftSIMDDistributions`,
/// combining scalar `Double` with every `SIMDVectorWidth`.
public enum EvaluationWidth: CaseIterable, Equatable, Hashable, Sendable {
    case scalar
    case simd(SIMDVectorWidth)

    public static let allCases: [Self] = [.scalar] + SIMDVectorWidth.allCases.map(Self.simd)

    /// Number of IEEE-754 Binary64 lanes in this evaluation width.
    public var laneCount: Int {
        switch self {
        case .scalar: 1
        case let .simd(vectorWidth): vectorWidth.laneCount
        }
    }

    /// Exact Swift type spelling required on every `SIMDDistributions` public overload.
    public var swiftTypeName: String {
        switch self {
        case .scalar: "Double"
        case let .simd(vectorWidth): vectorWidth.swiftTypeName
        }
    }
}

// MARK: - Distribution Categories & Catalog

/// Top-level classification of probability distributions.
public enum DistributionCategory: String, CaseIterable, Sendable {
    case continuous
    case discrete
    case multivariate
}

/// Exhaustive single-source-of-truth catalog of every distribution in `SwiftSIMDDistributions`.
public enum DistributionID: String, CaseIterable, Sendable {
    case uniform
    case normal
    case triangular
    case pert
    case logNormal
    case studentT
    case beta
    case gamma
    case exponential
    case dirichlet
    case bernoulli
    case categorical
    case discreteUniform
    case geometric
    case poisson
    case negativeBinomial
    case binomial

    /// Structural category of this distribution.
    public var category: DistributionCategory {
        switch self {
        case .uniform, .normal, .triangular, .pert, .logNormal, .studentT, .beta, .gamma, .exponential:
            .continuous

        case .bernoulli, .categorical, .discreteUniform, .geometric, .poisson, .negativeBinomial, .binomial:
            .discrete

        case .dirichlet:
            .multivariate
        }
    }

    /// True if this distribution is scalar-valued and supports copula correlation.
    public var isScalarCorrelatable: Bool {
        switch self {
        case .uniform, .normal, .triangular, .pert, .logNormal, .studentT, .beta, .gamma, .exponential,
            .bernoulli, .categorical, .discreteUniform, .geometric, .poisson, .negativeBinomial, .binomial:
            true

        case .dirichlet:
            false
        }
    }

    /// True if this distribution supports interval truncation via `TruncatedRecipes`.
    public var supportsTruncation: Bool {
        switch self {
        case .uniform, .normal, .triangular, .pert, .logNormal, .studentT, .beta, .gamma, .exponential,
            .bernoulli, .categorical, .discreteUniform, .geometric, .poisson, .negativeBinomial, .binomial:
            true

        case .dirichlet:
            false
        }
    }

    /// True if this distribution has integer/discrete support.
    public var isDiscrete: Bool {
        switch self {
        case .bernoulli, .categorical, .discreteUniform, .geometric, .poisson, .negativeBinomial, .binomial:
            true

        case .uniform, .normal, .triangular, .pert, .logNormal, .studentT, .beta, .gamma, .exponential, .dirichlet:
            false
        }
    }

    /// The irreducible stochastic primitives consumed by this distribution's direct sampling recipe.
    public var requiredPrimitives: Set<StochasticPrimitive> {
        switch self {
        case .uniform, .triangular, .exponential, .bernoulli, .categorical, .discreteUniform, .geometric:
            [.uniform01]

        case .normal, .logNormal:
            [.standardNormal]

        case .pert, .beta, .gamma, .dirichlet:
            [.standardGamma]

        case .studentT:
            [.standardNormal, .standardGamma]

        case .poisson:
            [.poisson]

        case .negativeBinomial:
            [.standardGamma, .poisson]

        case .binomial:
            [.binomial]
        }
    }

    public static var scalarCorrelatableCases: [Self] {
        Self.allCases.filter(\.isScalarCorrelatable)
    }

    public static var truncatableCases: [Self] {
        Self.allCases.filter(\.supportsTruncation)
    }
}

// MARK: - Primitives, Special Functions, Quantiles & Copulas

/// Irreducible stochastic atoms every `DistributionBackend` must supply.
public enum StochasticPrimitive: String, CaseIterable, Sendable {
    case uniform01
    case standardNormal
    case standardGamma
    case poisson
    case binomial
}

/// Arity classification for `SpecialFunctionID`.
public enum SpecialFunctionArity: String, CaseIterable, Sendable {
    case unary
    case binary
    case ternary
}

/// Core special and inverse-CDF quantile functions exported by `SwiftSIMDDistributions`
/// across scalar `Double` and all `SIMDVectorWidth`s.
public enum SpecialFunctionID: String, CaseIterable, Sendable {
    case normalCDF
    case studentTCDF
    case regularizedLowerGamma
    case regularizedUpperGamma
    case regularizedIncompleteBeta
    case standardNormalInvCDF
    case gammaInvCDF
    case betaInvCDF
    case poissonInvCDF
    case binomialInvCDF
    case negBinomialInvCDF

    /// Arity of this special or inverse-CDF function.
    public var arity: SpecialFunctionArity {
        switch self {
        case .normalCDF, .standardNormalInvCDF:
            .unary

        case .studentTCDF, .regularizedLowerGamma, .regularizedUpperGamma, .gammaInvCDF, .poissonInvCDF:
            .binary

        case .regularizedIncompleteBeta, .betaInvCDF, .binomialInvCDF, .negBinomialInvCDF:
            .ternary
        }
    }

    /// True when this function returns exact integer counts rather than continuous reals.
    public var isDiscreteQuantile: Bool {
        switch self {
        case .poissonInvCDF, .binomialInvCDF, .negBinomialInvCDF:
            true

        case .normalCDF, .standardNormalInvCDF, .studentTCDF, .regularizedLowerGamma,
            .regularizedUpperGamma, .regularizedIncompleteBeta, .gammaInvCDF, .betaInvCDF:
            false
        }
    }
}

/// Supported copula families for multivariate dependence modeling.
public enum CopulaKind: String, CaseIterable, Sendable {
    case gaussian
    case studentT
}
