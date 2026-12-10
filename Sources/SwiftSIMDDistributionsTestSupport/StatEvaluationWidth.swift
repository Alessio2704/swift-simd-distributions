public import SwiftSIMDDistributions

// MARK: - Evaluation Width & Special Function Arity

/// Exhaustive evaluation width across scalar `Double` and every `SIMDVectorWidth`.
public enum StatEvaluationWidth: Int, CaseIterable, Sendable {
    case scalar = 1
    case lanes2 = 2
    case lanes4 = 4
    case lanes8 = 8

    public var laneCount: Int { rawValue }

    public var swiftTypeName: String {
        switch self {
        case .scalar: "Double"
        case .lanes2: "SIMD2<Double>"
        case .lanes4: "SIMD4<Double>"
        case .lanes8: "SIMD8<Double>"
        }
    }
}

/// Arity classification for `SpecialFunctionID`.
public enum SpecialFunctionArity: Sendable {
    case unary
    case binary
    case ternary
}

extension SpecialFunctionID {
    /// Arity of this special or inverse-CDF function.
    public var arity: SpecialFunctionArity {
        switch self {
        case .normalCDF, .standardNormalInvCDF:
            .unary

        case .studentTCDF, .regularizedLowerGamma, .gammaInvCDF, .poissonInvCDF:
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
            .regularizedIncompleteBeta, .gammaInvCDF, .betaInvCDF:
            false
        }
    }

    public func evaluateUnary(_ x: Double) -> Double {
        switch self {
        case .normalCDF:
            SIMDDistributions.normalCDF(x)

        case .standardNormalInvCDF:
            SIMDDistributions.standardNormalInvCDF(x)

        case .studentTCDF, .regularizedLowerGamma, .regularizedIncompleteBeta,
            .gammaInvCDF, .betaInvCDF, .poissonInvCDF, .binomialInvCDF, .negBinomialInvCDF:
            preconditionFailure("\(self) is not unary")
        }
    }

    public func evaluateUnary(_ x: SIMD2<Double>) -> SIMD2<Double> {
        switch self {
        case .normalCDF:
            SIMDDistributions.normalCDF(x)

        case .standardNormalInvCDF:
            SIMDDistributions.standardNormalInvCDF(x)

        case .studentTCDF, .regularizedLowerGamma, .regularizedIncompleteBeta,
            .gammaInvCDF, .betaInvCDF, .poissonInvCDF, .binomialInvCDF, .negBinomialInvCDF:
            preconditionFailure("\(self) is not unary")
        }
    }

    public func evaluateUnary(_ x: SIMD4<Double>) -> SIMD4<Double> {
        switch self {
        case .normalCDF:
            SIMDDistributions.normalCDF(x)

        case .standardNormalInvCDF:
            SIMDDistributions.standardNormalInvCDF(x)

        case .studentTCDF, .regularizedLowerGamma, .regularizedIncompleteBeta,
            .gammaInvCDF, .betaInvCDF, .poissonInvCDF, .binomialInvCDF, .negBinomialInvCDF:
            preconditionFailure("\(self) is not unary")
        }
    }

    public func evaluateUnary(_ x: SIMD8<Double>) -> SIMD8<Double> {
        switch self {
        case .normalCDF:
            SIMDDistributions.normalCDF(x)

        case .standardNormalInvCDF:
            SIMDDistributions.standardNormalInvCDF(x)

        case .studentTCDF, .regularizedLowerGamma, .regularizedIncompleteBeta,
            .gammaInvCDF, .betaInvCDF, .poissonInvCDF, .binomialInvCDF, .negBinomialInvCDF:
            preconditionFailure("\(self) is not unary")
        }
    }

    public func evaluateBinary(_ a: Double, _ b: Double) -> Double {
        switch self {
        case .studentTCDF:
            SIMDDistributions.studentTCDF(a, df: b)

        case .regularizedLowerGamma:
            SIMDDistributions.regularizedLowerGamma(x: a, shape: b)

        case .gammaInvCDF:
            SIMDDistributions.gammaInvCDF(u: a, shape: b)

        case .poissonInvCDF:
            SIMDDistributions.poissonInvCDF(u: a, rate: b)

        case .normalCDF, .standardNormalInvCDF, .regularizedIncompleteBeta,
            .betaInvCDF, .binomialInvCDF, .negBinomialInvCDF:
            preconditionFailure("\(self) is not binary")
        }
    }

    public func evaluateBinary(_ a: SIMD2<Double>, _ b: SIMD2<Double>) -> SIMD2<Double> {
        switch self {
        case .studentTCDF:
            SIMDDistributions.studentTCDF(a, df: b)

        case .regularizedLowerGamma:
            SIMDDistributions.regularizedLowerGamma(x: a, shape: b)

        case .gammaInvCDF:
            SIMDDistributions.gammaInvCDF(u: a, shape: b)

        case .poissonInvCDF:
            SIMDDistributions.poissonInvCDF(u: a, rate: b)

        case .normalCDF, .standardNormalInvCDF, .regularizedIncompleteBeta,
            .betaInvCDF, .binomialInvCDF, .negBinomialInvCDF:
            preconditionFailure("\(self) is not binary")
        }
    }

    public func evaluateBinary(_ a: SIMD4<Double>, _ b: SIMD4<Double>) -> SIMD4<Double> {
        switch self {
        case .studentTCDF:
            SIMDDistributions.studentTCDF(a, df: b)

        case .regularizedLowerGamma:
            SIMDDistributions.regularizedLowerGamma(x: a, shape: b)

        case .gammaInvCDF:
            SIMDDistributions.gammaInvCDF(u: a, shape: b)

        case .poissonInvCDF:
            SIMDDistributions.poissonInvCDF(u: a, rate: b)

        case .normalCDF, .standardNormalInvCDF, .regularizedIncompleteBeta,
            .betaInvCDF, .binomialInvCDF, .negBinomialInvCDF:
            preconditionFailure("\(self) is not binary")
        }
    }

    public func evaluateBinary(_ a: SIMD8<Double>, _ b: SIMD8<Double>) -> SIMD8<Double> {
        switch self {
        case .studentTCDF:
            SIMDDistributions.studentTCDF(a, df: b)

        case .regularizedLowerGamma:
            SIMDDistributions.regularizedLowerGamma(x: a, shape: b)

        case .gammaInvCDF:
            SIMDDistributions.gammaInvCDF(u: a, shape: b)

        case .poissonInvCDF:
            SIMDDistributions.poissonInvCDF(u: a, rate: b)

        case .normalCDF, .standardNormalInvCDF, .regularizedIncompleteBeta,
            .betaInvCDF, .binomialInvCDF, .negBinomialInvCDF:
            preconditionFailure("\(self) is not binary")
        }
    }

    public func evaluateTernary(_ a: Double, _ b: Double, _ c: Double) -> Double {
        switch self {
        case .regularizedIncompleteBeta:
            SIMDDistributions.regularizedIncompleteBeta(x: a, alpha: b, beta: c)

        case .betaInvCDF:
            SIMDDistributions.betaInvCDF(u: a, alpha: b, beta: c)

        case .binomialInvCDF:
            SIMDDistributions.binomialInvCDF(u: a, trials: b, probability: c)

        case .negBinomialInvCDF:
            SIMDDistributions.negBinomialInvCDF(u: a, successes: b, probability: c)

        case .normalCDF, .standardNormalInvCDF, .studentTCDF,
            .regularizedLowerGamma, .gammaInvCDF, .poissonInvCDF:
            preconditionFailure("\(self) is not ternary")
        }
    }

    public func evaluateTernary(_ a: SIMD2<Double>, _ b: SIMD2<Double>, _ c: SIMD2<Double>) -> SIMD2<Double> {
        switch self {
        case .regularizedIncompleteBeta:
            SIMDDistributions.regularizedIncompleteBeta(x: a, alpha: b, beta: c)

        case .betaInvCDF:
            SIMDDistributions.betaInvCDF(u: a, alpha: b, beta: c)

        case .binomialInvCDF:
            SIMDDistributions.binomialInvCDF(u: a, trials: b, probability: c)

        case .negBinomialInvCDF:
            SIMDDistributions.negBinomialInvCDF(u: a, successes: b, probability: c)

        case .normalCDF, .standardNormalInvCDF, .studentTCDF,
            .regularizedLowerGamma, .gammaInvCDF, .poissonInvCDF:
            preconditionFailure("\(self) is not ternary")
        }
    }

    public func evaluateTernary(_ a: SIMD4<Double>, _ b: SIMD4<Double>, _ c: SIMD4<Double>) -> SIMD4<Double> {
        switch self {
        case .regularizedIncompleteBeta:
            SIMDDistributions.regularizedIncompleteBeta(x: a, alpha: b, beta: c)

        case .betaInvCDF:
            SIMDDistributions.betaInvCDF(u: a, alpha: b, beta: c)

        case .binomialInvCDF:
            SIMDDistributions.binomialInvCDF(u: a, trials: b, probability: c)

        case .negBinomialInvCDF:
            SIMDDistributions.negBinomialInvCDF(u: a, successes: b, probability: c)

        case .normalCDF, .standardNormalInvCDF, .studentTCDF,
            .regularizedLowerGamma, .gammaInvCDF, .poissonInvCDF:
            preconditionFailure("\(self) is not ternary")
        }
    }

    public func evaluateTernary(_ a: SIMD8<Double>, _ b: SIMD8<Double>, _ c: SIMD8<Double>) -> SIMD8<Double> {
        switch self {
        case .regularizedIncompleteBeta:
            SIMDDistributions.regularizedIncompleteBeta(x: a, alpha: b, beta: c)

        case .betaInvCDF:
            SIMDDistributions.betaInvCDF(u: a, alpha: b, beta: c)

        case .binomialInvCDF:
            SIMDDistributions.binomialInvCDF(u: a, trials: b, probability: c)

        case .negBinomialInvCDF:
            SIMDDistributions.negBinomialInvCDF(u: a, successes: b, probability: c)

        case .normalCDF, .standardNormalInvCDF, .studentTCDF,
            .regularizedLowerGamma, .gammaInvCDF, .poissonInvCDF:
            preconditionFailure("\(self) is not ternary")
        }
    }
}
