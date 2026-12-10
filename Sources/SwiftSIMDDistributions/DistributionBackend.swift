import SwiftSIMDMath

// MARK: - Transparent Distribution Algebra Protocol

/// Tagless-final algebra abstracting primitive arithmetic, comparisons, special functions,
/// quantiles, and stochastic draws so derived distribution recipes run identically on
/// eager SIMD vectors and symbolic IR compilers.
public protocol DistributionBackend {
    associatedtype Value
    associatedtype Mask

    // Constants & trace-time inspection
    static func constant(_ value: Double) -> Value
    static func constantValue(of value: Value) -> Double?

    // Arithmetic & elementary math
    static func add(_ lhs: Value, _ rhs: Value) -> Value
    static func sub(_ lhs: Value, _ rhs: Value) -> Value
    static func mul(_ lhs: Value, _ rhs: Value) -> Value
    static func div(_ lhs: Value, _ rhs: Value) -> Value
    static func neg(_ x: Value) -> Value
    static func exp(_ x: Value) -> Value
    static func expm1(_ x: Value) -> Value
    static func log(_ x: Value) -> Value
    static func log1p(_ x: Value) -> Value
    static func sqrt(_ x: Value) -> Value
    static func floor(_ x: Value) -> Value
    static func erfc(_ x: Value) -> Value
    static func min(_ lhs: Value, _ rhs: Value) -> Value
    static func max(_ lhs: Value, _ rhs: Value) -> Value
    static func clamp(_ x: Value, min: Value, max: Value) -> Value

    // Comparisons & branchless selection
    static func lessThan(_ lhs: Value, _ rhs: Value) -> Mask
    static func lessThanOrEqual(_ lhs: Value, _ rhs: Value) -> Mask
    static func greaterThan(_ lhs: Value, _ rhs: Value) -> Mask
    static func greaterThanOrEqual(_ lhs: Value, _ rhs: Value) -> Mask
    static func equal(_ lhs: Value, _ rhs: Value) -> Mask
    static func isFinite(_ x: Value) -> Mask
    static func and(_ lhs: Mask, _ rhs: Mask) -> Mask
    static func not(_ mask: Mask) -> Mask
    static func select(_ mask: Mask, then thenValue: Value, else elseValue: Value) -> Value

    // Primitive stochastic draws
    mutating func drawUniform01() -> Value
    mutating func drawStandardNormal() -> Value
    mutating func drawStandardGamma(shape: Value) -> Value
    mutating func drawPoisson(rate: Value) -> Value
    mutating func drawBinomial(trials: Value, probability: Value) -> Value

    // Primitive special & quantile functions
    static func normalCDF(_ x: Value) -> Value
    static func standardNormalInvCDF(_ u: Value) -> Value
    static func studentTCDF(_ t: Value, df: Value) -> Value
    static func regularizedLowerGamma(x: Value, shape: Value) -> Value
    static func regularizedUpperGamma(x: Value, shape: Value) -> Value
    static func regularizedIncompleteBeta(x: Value, alpha: Value, beta: Value) -> Value
    static func gammaInvCDF(u: Value, shape: Value) -> Value
    static func betaInvCDF(u: Value, alpha: Value, beta: Value) -> Value
    static func poissonInvCDF(u: Value, rate: Value) -> Value
    static func binomialInvCDF(u: Value, trials: Value, probability: Value) -> Value
    static func negBinomialInvCDF(u: Value, successes: Value, probability: Value) -> Value
}

extension DistributionBackend {
    @inline(__always) @inlinable
    public static func expm1(_ x: Value) -> Value {
        sub(exp(x), constant(1.0))
    }

    @inline(__always) @inlinable
    public static func log1p(_ x: Value) -> Value {
        log(add(constant(1.0), x))
    }

    @inline(__always) @inlinable
    public static func normalCDF(_ x: Value) -> Value {
        mul(constant(0.5), erfc(mul(neg(x), constant(0.5.squareRoot()))))
    }

    @inline(__always) @inlinable
    public static func regularizedUpperGamma(x: Value, shape: Value) -> Value {
        sub(constant(1.0), regularizedLowerGamma(x: x, shape: shape))
    }
}

// MARK: - Internal Unified SIMD Lane Abstraction

package protocol SIMDFloat64Lane: SIMD where Scalar == Double, MaskStorage.Scalar == Int64 {
    static var vectorWidth: SIMDVectorWidth { get }
    static func simdExp(_ x: Self) -> Self
    static func simdExpm1(_ x: Self) -> Self
    static func simdLog(_ x: Self) -> Self
    static func simdLog1p(_ x: Self) -> Self
    static func simdErfc(_ x: Self) -> Self
    static func simdMin(_ lhs: Self, _ rhs: Self) -> Self
    static func simdMax(_ lhs: Self, _ rhs: Self) -> Self
    static func allEqual(_ x: Self) -> Bool

    static func drawUniform01(using rng: inout DualXoshiro256StarStar) -> Self
    static func drawStandardNormal(using rng: inout DualXoshiro256StarStar) -> Self
    static func drawStandardGamma(constShape: Double, using rng: inout DualXoshiro256StarStar) -> Self
    static func drawStandardGamma(shape: Self, using rng: inout DualXoshiro256StarStar) -> Self
    static func drawPoisson(constRate: Double, using rng: inout DualXoshiro256StarStar) -> Self
    static func drawPoisson(rate: Self, using rng: inout DualXoshiro256StarStar) -> Self
    static func drawBinomial(
        constTrials: Double, constProbability: Double, using rng: inout DualXoshiro256StarStar
    ) -> Self
    static func drawBinomial(trials: Self, probability: Self, using rng: inout DualXoshiro256StarStar) -> Self

    static func simdNormalCDF(_ x: Self) -> Self
    static func simdStandardNormalInvCDF(_ u: Self) -> Self
    static func simdStudentTCDF(_ t: Self, df: Self) -> Self
    static func simdRegularizedLowerGamma(x: Self, shape: Self) -> Self
    static func simdRegularizedUpperGamma(x: Self, shape: Self) -> Self
    static func simdRegularizedIncompleteBeta(x: Self, alpha: Self, beta: Self) -> Self
    static func simdGammaInvCDF(u: Self, shape: Self) -> Self
    static func simdBetaInvCDF(u: Self, alpha: Self, beta: Self) -> Self
    static func simdPoissonInvCDF(u: Self, rate: Self) -> Self
    static func simdBinomialInvCDF(u: Self, trials: Self, probability: Self) -> Self
    static func simdNegBinomialInvCDF(u: Self, successes: Self, probability: Self) -> Self
}

extension SIMD2<Double>: SIMDFloat64Lane {
    @inline(__always) package static var vectorWidth: SIMDVectorWidth { .lanes2 }
    @inline(__always) package static func simdExp(_ x: Self) -> Self { SIMDMath.exp(x) }
    @inline(__always) package static func simdExpm1(_ x: Self) -> Self { SIMDMath.expm1(x) }
    @inline(__always) package static func simdLog(_ x: Self) -> Self { SIMDMath.log(x) }
    @inline(__always) package static func simdLog1p(_ x: Self) -> Self { SIMDMath.log1p(x) }
    @inline(__always) package static func simdErfc(_ x: Self) -> Self { SIMDMath.erfc(x) }
    @inline(__always) package static func simdMin(_ lhs: Self, _ rhs: Self) -> Self { SIMDMath.min(lhs, rhs) }
    @inline(__always) package static func simdMax(_ lhs: Self, _ rhs: Self) -> Self { SIMDMath.max(lhs, rhs) }
    @inline(__always) package static func allEqual(_ x: Self) -> Bool { x[0] == x[1] }

    @inline(__always) package static func drawUniform01(using rng: inout DualXoshiro256StarStar) -> Self {
        rng.nextUniformSIMD2()
    }
    @inline(__always) package static func drawStandardNormal(using rng: inout DualXoshiro256StarStar) -> Self {
        SIMDDistributions.standardNormal2(using: &rng)
    }
    @inline(__always) package static func drawStandardGamma(
        constShape: Double, using rng: inout DualXoshiro256StarStar
    ) -> Self {
        SIMDDistributions.standardGamma2(shape: constShape, using: &rng)
    }
    @inline(__always) package static func drawStandardGamma(
        shape: Self, using rng: inout DualXoshiro256StarStar
    ) -> Self {
        SIMDDistributions.standardGamma(shape: shape, using: &rng)
    }
    @inline(__always) package static func drawPoisson(constRate: Double, using rng: inout DualXoshiro256StarStar)
        -> Self
    {
        SIMDDistributions.poisson2(rate: constRate, using: &rng)
    }
    @inline(__always) package static func drawPoisson(rate: Self, using rng: inout DualXoshiro256StarStar) -> Self {
        SIMDDistributions.poisson(rate: rate, using: &rng)
    }
    @inline(__always) package static func drawBinomial(
        constTrials: Double, constProbability: Double, using rng: inout DualXoshiro256StarStar
    ) -> Self {
        SIMDDistributions.binomial2(trials: constTrials, probability: constProbability, using: &rng)
    }
    @inline(__always) package static func drawBinomial(
        trials: Self, probability: Self, using rng: inout DualXoshiro256StarStar
    ) -> Self {
        SIMDDistributions.binomial(trials: trials, probability: probability, using: &rng)
    }
    @inline(__always) package static func simdNormalCDF(_ x: Self) -> Self {
        SIMDDistributions.normalCDF(x)
    }
    @inline(__always) package static func simdStandardNormalInvCDF(_ u: Self) -> Self {
        SIMDDistributions.standardNormalInvCDF(u)
    }
    @inline(__always) package static func simdStudentTCDF(_ t: Self, df: Self) -> Self {
        SIMDDistributions.studentTCDF(t, df: df)
    }
    @inline(__always) package static func simdRegularizedLowerGamma(x: Self, shape: Self) -> Self {
        SIMDDistributions.regularizedLowerGamma(x: x, shape: shape)
    }
    @inline(__always) package static func simdRegularizedUpperGamma(x: Self, shape: Self) -> Self {
        SpecialFunctionKernels.regularizedUpperGamma(x: x, shape: shape)
    }
    @inline(__always) package static func simdRegularizedIncompleteBeta(x: Self, alpha: Self, beta: Self) -> Self {
        SIMDDistributions.regularizedIncompleteBeta(x: x, alpha: alpha, beta: beta)
    }
    @inline(__always) package static func simdGammaInvCDF(u: Self, shape: Self) -> Self {
        SIMDDistributions.gammaInvCDF(u: u, shape: shape)
    }
    @inline(__always) package static func simdBetaInvCDF(u: Self, alpha: Self, beta: Self) -> Self {
        SIMDDistributions.betaInvCDF(u: u, alpha: alpha, beta: beta)
    }
    @inline(__always) package static func simdPoissonInvCDF(u: Self, rate: Self) -> Self {
        SIMDDistributions.poissonInvCDF(u: u, rate: rate)
    }
    @inline(__always) package static func simdBinomialInvCDF(u: Self, trials: Self, probability: Self) -> Self {
        SIMDDistributions.binomialInvCDF(u: u, trials: trials, probability: probability)
    }
    @inline(__always) package static func simdNegBinomialInvCDF(u: Self, successes: Self, probability: Self) -> Self {
        SIMDDistributions.negBinomialInvCDF(u: u, successes: successes, probability: probability)
    }
}

extension SIMD4<Double>: SIMDFloat64Lane {
    @inline(__always) package static var vectorWidth: SIMDVectorWidth { .lanes4 }
    @inline(__always) package static func simdExp(_ x: Self) -> Self { SIMDMath.exp(x) }
    @inline(__always) package static func simdExpm1(_ x: Self) -> Self { SIMDMath.expm1(x) }
    @inline(__always) package static func simdLog(_ x: Self) -> Self { SIMDMath.log(x) }
    @inline(__always) package static func simdLog1p(_ x: Self) -> Self { SIMDMath.log1p(x) }
    @inline(__always) package static func simdErfc(_ x: Self) -> Self { SIMDMath.erfc(x) }
    @inline(__always) package static func simdMin(_ lhs: Self, _ rhs: Self) -> Self { SIMDMath.min(lhs, rhs) }
    @inline(__always) package static func simdMax(_ lhs: Self, _ rhs: Self) -> Self { SIMDMath.max(lhs, rhs) }
    @inline(__always) package static func allEqual(_ x: Self) -> Bool { all(x .== Self(repeating: x[0])) }

    @inline(__always) package static func drawUniform01(using rng: inout DualXoshiro256StarStar) -> Self {
        rng.nextUniformSIMD4()
    }
    @inline(__always) package static func drawStandardNormal(using rng: inout DualXoshiro256StarStar) -> Self {
        SIMDDistributions.standardNormal4(using: &rng)
    }
    @inline(__always) package static func drawStandardGamma(
        constShape: Double, using rng: inout DualXoshiro256StarStar
    ) -> Self {
        SIMDDistributions.standardGamma4(shape: constShape, using: &rng)
    }
    @inline(__always) package static func drawStandardGamma(
        shape: Self, using rng: inout DualXoshiro256StarStar
    ) -> Self {
        SIMDDistributions.standardGamma(shape: shape, using: &rng)
    }
    @inline(__always) package static func drawPoisson(constRate: Double, using rng: inout DualXoshiro256StarStar)
        -> Self
    {
        SIMDDistributions.poisson4(rate: constRate, using: &rng)
    }
    @inline(__always) package static func drawPoisson(rate: Self, using rng: inout DualXoshiro256StarStar) -> Self {
        SIMDDistributions.poisson(rate: rate, using: &rng)
    }
    @inline(__always) package static func drawBinomial(
        constTrials: Double, constProbability: Double, using rng: inout DualXoshiro256StarStar
    ) -> Self {
        SIMDDistributions.binomial4(trials: constTrials, probability: constProbability, using: &rng)
    }
    @inline(__always) package static func drawBinomial(
        trials: Self, probability: Self, using rng: inout DualXoshiro256StarStar
    ) -> Self {
        SIMDDistributions.binomial(trials: trials, probability: probability, using: &rng)
    }
    @inline(__always) package static func simdNormalCDF(_ x: Self) -> Self {
        SIMDDistributions.normalCDF(x)
    }
    @inline(__always) package static func simdStandardNormalInvCDF(_ u: Self) -> Self {
        SIMDDistributions.standardNormalInvCDF(u)
    }
    @inline(__always) package static func simdStudentTCDF(_ t: Self, df: Self) -> Self {
        SIMDDistributions.studentTCDF(t, df: df)
    }
    @inline(__always) package static func simdRegularizedLowerGamma(x: Self, shape: Self) -> Self {
        SIMDDistributions.regularizedLowerGamma(x: x, shape: shape)
    }
    @inline(__always) package static func simdRegularizedUpperGamma(x: Self, shape: Self) -> Self {
        SpecialFunctionKernels.regularizedUpperGamma(x: x, shape: shape)
    }
    @inline(__always) package static func simdRegularizedIncompleteBeta(x: Self, alpha: Self, beta: Self) -> Self {
        SIMDDistributions.regularizedIncompleteBeta(x: x, alpha: alpha, beta: beta)
    }
    @inline(__always) package static func simdGammaInvCDF(u: Self, shape: Self) -> Self {
        SIMDDistributions.gammaInvCDF(u: u, shape: shape)
    }
    @inline(__always) package static func simdBetaInvCDF(u: Self, alpha: Self, beta: Self) -> Self {
        SIMDDistributions.betaInvCDF(u: u, alpha: alpha, beta: beta)
    }
    @inline(__always) package static func simdPoissonInvCDF(u: Self, rate: Self) -> Self {
        SIMDDistributions.poissonInvCDF(u: u, rate: rate)
    }
    @inline(__always) package static func simdBinomialInvCDF(u: Self, trials: Self, probability: Self) -> Self {
        SIMDDistributions.binomialInvCDF(u: u, trials: trials, probability: probability)
    }
    @inline(__always) package static func simdNegBinomialInvCDF(u: Self, successes: Self, probability: Self) -> Self {
        SIMDDistributions.negBinomialInvCDF(u: u, successes: successes, probability: probability)
    }
}

extension SIMD8<Double>: SIMDFloat64Lane {
    @inline(__always) package static var vectorWidth: SIMDVectorWidth { .lanes8 }
    @inline(__always) package static func simdExp(_ x: Self) -> Self { SIMDMath.exp(x) }
    @inline(__always) package static func simdExpm1(_ x: Self) -> Self { SIMDMath.expm1(x) }
    @inline(__always) package static func simdLog(_ x: Self) -> Self { SIMDMath.log(x) }
    @inline(__always) package static func simdLog1p(_ x: Self) -> Self { SIMDMath.log1p(x) }
    @inline(__always) package static func simdErfc(_ x: Self) -> Self { SIMDMath.erfc(x) }
    @inline(__always) package static func simdMin(_ lhs: Self, _ rhs: Self) -> Self { SIMDMath.min(lhs, rhs) }
    @inline(__always) package static func simdMax(_ lhs: Self, _ rhs: Self) -> Self { SIMDMath.max(lhs, rhs) }
    @inline(__always) package static func allEqual(_ x: Self) -> Bool { all(x .== Self(repeating: x[0])) }

    @inline(__always) package static func drawUniform01(using rng: inout DualXoshiro256StarStar) -> Self {
        rng.nextUniformSIMD8()
    }
    @inline(__always) package static func drawStandardNormal(using rng: inout DualXoshiro256StarStar) -> Self {
        SIMDDistributions.standardNormal8(using: &rng)
    }
    @inline(__always) package static func drawStandardGamma(
        constShape: Double, using rng: inout DualXoshiro256StarStar
    ) -> Self {
        SIMDDistributions.standardGamma8(shape: constShape, using: &rng)
    }
    @inline(__always) package static func drawStandardGamma(
        shape: Self, using rng: inout DualXoshiro256StarStar
    ) -> Self {
        SIMDDistributions.standardGamma(shape: shape, using: &rng)
    }
    @inline(__always) package static func drawPoisson(constRate: Double, using rng: inout DualXoshiro256StarStar)
        -> Self
    {
        SIMDDistributions.poisson8(rate: constRate, using: &rng)
    }
    @inline(__always) package static func drawPoisson(rate: Self, using rng: inout DualXoshiro256StarStar) -> Self {
        SIMDDistributions.poisson(rate: rate, using: &rng)
    }
    @inline(__always) package static func drawBinomial(
        constTrials: Double, constProbability: Double, using rng: inout DualXoshiro256StarStar
    ) -> Self {
        SIMDDistributions.binomial8(trials: constTrials, probability: constProbability, using: &rng)
    }
    @inline(__always) package static func drawBinomial(
        trials: Self, probability: Self, using rng: inout DualXoshiro256StarStar
    ) -> Self {
        SIMDDistributions.binomial(trials: trials, probability: probability, using: &rng)
    }
    @inline(__always) package static func simdNormalCDF(_ x: Self) -> Self {
        SIMDDistributions.normalCDF(x)
    }
    @inline(__always) package static func simdStandardNormalInvCDF(_ u: Self) -> Self {
        SIMDDistributions.standardNormalInvCDF(u)
    }
    @inline(__always) package static func simdStudentTCDF(_ t: Self, df: Self) -> Self {
        SIMDDistributions.studentTCDF(t, df: df)
    }
    @inline(__always) package static func simdRegularizedLowerGamma(x: Self, shape: Self) -> Self {
        SIMDDistributions.regularizedLowerGamma(x: x, shape: shape)
    }
    @inline(__always) package static func simdRegularizedUpperGamma(x: Self, shape: Self) -> Self {
        SpecialFunctionKernels.regularizedUpperGamma(x: x, shape: shape)
    }
    @inline(__always) package static func simdRegularizedIncompleteBeta(x: Self, alpha: Self, beta: Self) -> Self {
        SIMDDistributions.regularizedIncompleteBeta(x: x, alpha: alpha, beta: beta)
    }
    @inline(__always) package static func simdGammaInvCDF(u: Self, shape: Self) -> Self {
        SIMDDistributions.gammaInvCDF(u: u, shape: shape)
    }
    @inline(__always) package static func simdBetaInvCDF(u: Self, alpha: Self, beta: Self) -> Self {
        SIMDDistributions.betaInvCDF(u: u, alpha: alpha, beta: beta)
    }
    @inline(__always) package static func simdPoissonInvCDF(u: Self, rate: Self) -> Self {
        SIMDDistributions.poissonInvCDF(u: u, rate: rate)
    }
    @inline(__always) package static func simdBinomialInvCDF(u: Self, trials: Self, probability: Self) -> Self {
        SIMDDistributions.binomialInvCDF(u: u, trials: trials, probability: probability)
    }
    @inline(__always) package static func simdNegBinomialInvCDF(u: Self, successes: Self, probability: Self) -> Self {
        SIMDDistributions.negBinomialInvCDF(u: u, successes: successes, probability: probability)
    }
}

// MARK: - Unified Internal Eager SIMD Backend

/// Eager `SIMD2` / `SIMD4` / `SIMD8<Double>` backend executing distribution recipes directly on ARM64 NEON.
package struct SIMDDistributionBackend<V: SIMDFloat64Lane>: DistributionBackend, Sendable {
    package typealias Value = V
    package typealias Mask = SIMDMask<V.MaskStorage>

    package var rng: DualXoshiro256StarStar

    package init(rng: DualXoshiro256StarStar) {
        self.rng = rng
    }

    @inline(__always) package static func constant(_ value: Double) -> V { V(repeating: value) }
    @inline(__always) package static func constantValue(of _: V) -> Double? { nil }
    @inline(__always) package static func add(_ lhs: V, _ rhs: V) -> V { lhs + rhs }
    @inline(__always) package static func sub(_ lhs: V, _ rhs: V) -> V { lhs - rhs }
    @inline(__always) package static func mul(_ lhs: V, _ rhs: V) -> V { lhs * rhs }
    @inline(__always) package static func div(_ lhs: V, _ rhs: V) -> V { lhs / rhs }
    @inline(__always) package static func neg(_ x: V) -> V { -x }
    @inline(__always) package static func exp(_ x: V) -> V { V.simdExp(x) }
    @inline(__always) package static func expm1(_ x: V) -> V { V.simdExpm1(x) }
    @inline(__always) package static func log(_ x: V) -> V { V.simdLog(x) }
    @inline(__always) package static func log1p(_ x: V) -> V { V.simdLog1p(x) }
    @inline(__always) package static func sqrt(_ x: V) -> V { x.squareRoot() }
    @inline(__always) package static func floor(_ x: V) -> V { x.rounded(.down) }
    @inline(__always) package static func erfc(_ x: V) -> V { V.simdErfc(x) }
    @inline(__always) package static func min(_ lhs: V, _ rhs: V) -> V { V.simdMin(lhs, rhs) }
    @inline(__always) package static func max(_ lhs: V, _ rhs: V) -> V { V.simdMax(lhs, rhs) }
    @inline(__always) package static func clamp(_ x: V, min: V, max: V) -> V { V.simdMin(V.simdMax(x, min), max) }
    @inline(__always) package static func lessThan(_ lhs: V, _ rhs: V) -> Mask { lhs .< rhs }
    @inline(__always) package static func lessThanOrEqual(_ lhs: V, _ rhs: V) -> Mask { lhs .<= rhs }
    @inline(__always) package static func greaterThan(_ lhs: V, _ rhs: V) -> Mask { lhs .> rhs }
    @inline(__always) package static func greaterThanOrEqual(_ lhs: V, _ rhs: V) -> Mask { lhs .>= rhs }
    @inline(__always) package static func equal(_ lhs: V, _ rhs: V) -> Mask { lhs .== rhs }
    @inline(__always) package static func isFinite(_ x: V) -> Mask {
        (x - x) .== V.zero
    }
    @inline(__always) package static func and(_ lhs: Mask, _ rhs: Mask) -> Mask { lhs .& rhs }
    @inline(__always) package static func not(_ mask: Mask) -> Mask { .!mask }
    @inline(__always) package static func select(_ mask: Mask, then thenValue: V, else elseValue: V) -> V {
        elseValue.replacing(with: thenValue, where: mask)
    }

    @inline(__always) package mutating func drawUniform01() -> V {
        V.drawUniform01(using: &rng)
    }
    @inline(__always) package mutating func drawStandardNormal() -> V {
        V.drawStandardNormal(using: &rng)
    }
    @inline(__always) package mutating func drawStandardGamma(shape: V) -> V {
        if V.allEqual(shape) {
            return V.drawStandardGamma(constShape: shape[0], using: &rng)
        }
        return V.drawStandardGamma(shape: shape, using: &rng)
    }
    @inline(__always) package mutating func drawPoisson(rate: V) -> V {
        if V.allEqual(rate) {
            return V.drawPoisson(constRate: rate[0], using: &rng)
        }
        return V.drawPoisson(rate: rate, using: &rng)
    }
    @inline(__always) package mutating func drawBinomial(trials: V, probability: V) -> V {
        if V.allEqual(trials), V.allEqual(probability) {
            return V.drawBinomial(constTrials: trials[0], constProbability: probability[0], using: &rng)
        }
        return V.drawBinomial(trials: trials, probability: probability, using: &rng)
    }

    @inline(__always) package static func normalCDF(_ x: V) -> V { V.simdNormalCDF(x) }
    @inline(__always) package static func standardNormalInvCDF(_ u: V) -> V { V.simdStandardNormalInvCDF(u) }
    @inline(__always) package static func studentTCDF(_ t: V, df: V) -> V { V.simdStudentTCDF(t, df: df) }
    @inline(__always) package static func regularizedLowerGamma(x: V, shape: V) -> V {
        V.simdRegularizedLowerGamma(x: x, shape: shape)
    }
    @inline(__always) package static func regularizedUpperGamma(x: V, shape: V) -> V {
        V.simdRegularizedUpperGamma(x: x, shape: shape)
    }
    @inline(__always) package static func regularizedIncompleteBeta(x: V, alpha: V, beta: V) -> V {
        V.simdRegularizedIncompleteBeta(x: x, alpha: alpha, beta: beta)
    }
    @inline(__always) package static func gammaInvCDF(u: V, shape: V) -> V { V.simdGammaInvCDF(u: u, shape: shape) }
    @inline(__always) package static func betaInvCDF(u: V, alpha: V, beta: V) -> V {
        V.simdBetaInvCDF(u: u, alpha: alpha, beta: beta)
    }
    @inline(__always) package static func poissonInvCDF(u: V, rate: V) -> V { V.simdPoissonInvCDF(u: u, rate: rate) }
    @inline(__always) package static func binomialInvCDF(u: V, trials: V, probability: V) -> V {
        V.simdBinomialInvCDF(u: u, trials: trials, probability: probability)
    }
    @inline(__always) package static func negBinomialInvCDF(u: V, successes: V, probability: V) -> V {
        V.simdNegBinomialInvCDF(u: u, successes: successes, probability: probability)
    }
}
