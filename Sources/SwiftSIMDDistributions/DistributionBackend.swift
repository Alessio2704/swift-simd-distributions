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
    static func log(_ x: Value) -> Value
    static func sqrt(_ x: Value) -> Value
    static func floor(_ x: Value) -> Value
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
    static func or(_ lhs: Mask, _ rhs: Mask) -> Mask
    static func not(_ mask: Mask) -> Mask
    static func select(_ mask: Mask, then thenValue: Value, else elseValue: Value) -> Value

    // Primitive stochastic draws
    mutating func drawUniform01(for kind: DistributionID) -> Value
    mutating func drawStandardNormal(for kind: DistributionID) -> Value
    mutating func drawStandardGamma(for kind: DistributionID, shape: Value) -> Value
    mutating func drawPoisson(for kind: DistributionID, rate: Value) -> Value
    mutating func drawBinomial(for kind: DistributionID, trials: Value, probability: Value) -> Value

    // Primitive special & quantile functions
    static func normalCDF(_ x: Value) -> Value
    static func standardNormalInvCDF(_ u: Value) -> Value
    static func studentTCDF(_ t: Value, df: Value) -> Value
    static func regularizedLowerGamma(x: Value, shape: Value) -> Value
    static func regularizedIncompleteBeta(x: Value, alpha: Value, beta: Value) -> Value
    static func gammaInvCDF(u: Value, shape: Value) -> Value
    static func betaInvCDF(u: Value, alpha: Value, beta: Value) -> Value
    static func poissonInvCDF(u: Value, rate: Value) -> Value
    static func binomialInvCDF(u: Value, trials: Value, probability: Value) -> Value
    static func negBinomialInvCDF(u: Value, successes: Value, probability: Value) -> Value
}

// MARK: - Eager SIMD2 Backend

/// Eager `SIMD2<Double>` backend executing distribution recipes directly on ARM64 NEON.
public struct SIMD2DistributionBackend: DistributionBackend, Sendable {
    public typealias Value = SIMD2<Double>
    public typealias Mask = SIMDMask<SIMD2<Int64>>

    public var rng: DualXoshiro256StarStar

    public init(rng: DualXoshiro256StarStar) {
        self.rng = rng
    }

    @inline(__always) public static func constant(_ value: Double) -> SIMD2<Double> { SIMD2<Double>(repeating: value) }
    @inline(__always) public static func constantValue(of _: SIMD2<Double>) -> Double? { nil }
    @inline(__always) public static func add(_ lhs: SIMD2<Double>, _ rhs: SIMD2<Double>) -> SIMD2<Double> { lhs + rhs }
    @inline(__always) public static func sub(_ lhs: SIMD2<Double>, _ rhs: SIMD2<Double>) -> SIMD2<Double> { lhs - rhs }
    @inline(__always) public static func mul(_ lhs: SIMD2<Double>, _ rhs: SIMD2<Double>) -> SIMD2<Double> { lhs * rhs }
    @inline(__always) public static func div(_ lhs: SIMD2<Double>, _ rhs: SIMD2<Double>) -> SIMD2<Double> { lhs / rhs }
    @inline(__always) public static func neg(_ x: SIMD2<Double>) -> SIMD2<Double> { -x }
    @inline(__always) public static func exp(_ x: SIMD2<Double>) -> SIMD2<Double> { SIMDMath.exp(x) }
    @inline(__always) public static func log(_ x: SIMD2<Double>) -> SIMD2<Double> { SIMDMath.log(x) }
    @inline(__always) public static func sqrt(_ x: SIMD2<Double>) -> SIMD2<Double> { x.squareRoot() }
    @inline(__always) public static func floor(_ x: SIMD2<Double>) -> SIMD2<Double> { x.rounded(.down) }
    @inline(__always) public static func min(_ lhs: SIMD2<Double>, _ rhs: SIMD2<Double>) -> SIMD2<Double> {
        SIMDMath.min(lhs, rhs)
    }
    @inline(__always) public static func max(_ lhs: SIMD2<Double>, _ rhs: SIMD2<Double>) -> SIMD2<Double> {
        SIMDMath.max(lhs, rhs)
    }
    @inline(__always) public static func clamp(
        _ x: SIMD2<Double>, min: SIMD2<Double>, max: SIMD2<Double>
    ) -> SIMD2<Double> {
        SIMDMath.min(SIMDMath.max(x, min), max)
    }
    @inline(__always) public static func lessThan(_ lhs: SIMD2<Double>, _ rhs: SIMD2<Double>) -> Mask { lhs .< rhs }
    @inline(__always) public static func lessThanOrEqual(_ lhs: SIMD2<Double>, _ rhs: SIMD2<Double>) -> Mask {
        lhs .<= rhs
    }
    @inline(__always) public static func greaterThan(_ lhs: SIMD2<Double>, _ rhs: SIMD2<Double>) -> Mask { lhs .> rhs }
    @inline(__always) public static func greaterThanOrEqual(_ lhs: SIMD2<Double>, _ rhs: SIMD2<Double>) -> Mask {
        lhs .>= rhs
    }
    @inline(__always) public static func equal(_ lhs: SIMD2<Double>, _ rhs: SIMD2<Double>) -> Mask { lhs .== rhs }
    @inline(__always) public static func isFinite(_ x: SIMD2<Double>) -> Mask {
        (x .< SIMD2<Double>(repeating: .infinity)) .& (x .> SIMD2<Double>(repeating: -.infinity))
    }
    @inline(__always) public static func and(_ lhs: Mask, _ rhs: Mask) -> Mask { lhs .& rhs }
    @inline(__always) public static func or(_ lhs: Mask, _ rhs: Mask) -> Mask { lhs .| rhs }
    @inline(__always) public static func not(_ mask: Mask) -> Mask { .!mask }
    @inline(__always) public static func select(
        _ mask: Mask, then thenValue: SIMD2<Double>, else elseValue: SIMD2<Double>
    ) -> SIMD2<Double> {
        elseValue.replacing(with: thenValue, where: mask)
    }

    @inline(__always) public mutating func drawUniform01(for _: DistributionID) -> SIMD2<Double> {
        rng.nextUniformSIMD2()
    }
    @inline(__always) public mutating func drawStandardNormal(for _: DistributionID) -> SIMD2<Double> {
        SIMDDistributions.standardNormal(using: &rng)
    }
    @inline(__always) public mutating func drawStandardGamma(
        for _: DistributionID, shape: SIMD2<Double>
    ) -> SIMD2<Double> {
        if shape[0] == shape[1] {
            return SIMDDistributions.standardGamma(shape: shape[0], using: &rng)
        }
        return SIMDDistributions.standardGamma(shape: shape, using: &rng)
    }
    @inline(__always) public mutating func drawPoisson(
        for _: DistributionID, rate: SIMD2<Double>
    ) -> SIMD2<Double> {
        if rate[0] == rate[1] {
            return SIMDDistributions.poisson(rate: rate[0], using: &rng)
        }
        return SIMDDistributions.poisson(rate: rate, using: &rng)
    }
    @inline(__always) public mutating func drawBinomial(
        for _: DistributionID, trials: SIMD2<Double>, probability: SIMD2<Double>
    ) -> SIMD2<Double> {
        if trials[0] == trials[1], probability[0] == probability[1] {
            return SIMDDistributions.binomial(trials: trials[0], probability: probability[0], using: &rng)
        }
        return SIMDDistributions.binomial(trials: trials, probability: probability, using: &rng)
    }

    @inline(__always) public static func normalCDF(_ x: SIMD2<Double>) -> SIMD2<Double> {
        SIMDDistributions.normalCDF(x)
    }
    @inline(__always) public static func standardNormalInvCDF(_ u: SIMD2<Double>) -> SIMD2<Double> {
        SIMDDistributions.standardNormalInvCDF(u)
    }
    @inline(__always) public static func studentTCDF(_ t: SIMD2<Double>, df: SIMD2<Double>) -> SIMD2<Double> {
        SIMDDistributions.studentTCDF(t, df: df)
    }
    @inline(__always) public static func regularizedLowerGamma(
        x: SIMD2<Double>, shape: SIMD2<Double>
    ) -> SIMD2<Double> {
        SIMDDistributions.regularizedLowerGamma(x: x, shape: shape)
    }
    @inline(__always) public static func regularizedIncompleteBeta(
        x: SIMD2<Double>, alpha: SIMD2<Double>, beta: SIMD2<Double>
    ) -> SIMD2<Double> {
        SIMDDistributions.regularizedIncompleteBeta(x: x, alpha: alpha, beta: beta)
    }
    @inline(__always) public static func gammaInvCDF(u: SIMD2<Double>, shape: SIMD2<Double>) -> SIMD2<Double> {
        SIMDDistributions.gammaInvCDF(u: u, shape: shape)
    }
    @inline(__always) public static func betaInvCDF(
        u: SIMD2<Double>, alpha: SIMD2<Double>, beta: SIMD2<Double>
    ) -> SIMD2<Double> {
        SIMDDistributions.betaInvCDF(u: u, alpha: alpha, beta: beta)
    }
    @inline(__always) public static func poissonInvCDF(u: SIMD2<Double>, rate: SIMD2<Double>) -> SIMD2<Double> {
        SIMDDistributions.poissonInvCDF(u: u, rate: rate)
    }
    @inline(__always) public static func binomialInvCDF(
        u: SIMD2<Double>, trials: SIMD2<Double>, probability: SIMD2<Double>
    ) -> SIMD2<Double> {
        SIMDDistributions.binomialInvCDF(u: u, trials: trials, probability: probability)
    }
    @inline(__always) public static func negBinomialInvCDF(
        u: SIMD2<Double>, successes: SIMD2<Double>, probability: SIMD2<Double>
    ) -> SIMD2<Double> {
        SIMDDistributions.negBinomialInvCDF(u: u, successes: successes, probability: probability)
    }
}

// MARK: - Eager SIMD4 Backend

/// Eager `SIMD4<Double>` backend executing distribution recipes directly on ARM64 NEON.
public struct SIMD4DistributionBackend: DistributionBackend, Sendable {
    public typealias Value = SIMD4<Double>
    public typealias Mask = SIMDMask<SIMD4<Int64>>

    public var rng: DualXoshiro256StarStar

    public init(rng: DualXoshiro256StarStar) {
        self.rng = rng
    }

    @inline(__always) public static func constant(_ value: Double) -> SIMD4<Double> { SIMD4<Double>(repeating: value) }
    @inline(__always) public static func constantValue(of _: SIMD4<Double>) -> Double? { nil }
    @inline(__always) public static func add(_ lhs: SIMD4<Double>, _ rhs: SIMD4<Double>) -> SIMD4<Double> { lhs + rhs }
    @inline(__always) public static func sub(_ lhs: SIMD4<Double>, _ rhs: SIMD4<Double>) -> SIMD4<Double> { lhs - rhs }
    @inline(__always) public static func mul(_ lhs: SIMD4<Double>, _ rhs: SIMD4<Double>) -> SIMD4<Double> { lhs * rhs }
    @inline(__always) public static func div(_ lhs: SIMD4<Double>, _ rhs: SIMD4<Double>) -> SIMD4<Double> { lhs / rhs }
    @inline(__always) public static func neg(_ x: SIMD4<Double>) -> SIMD4<Double> { -x }
    @inline(__always) public static func exp(_ x: SIMD4<Double>) -> SIMD4<Double> { SIMDMath.exp(x) }
    @inline(__always) public static func log(_ x: SIMD4<Double>) -> SIMD4<Double> { SIMDMath.log(x) }
    @inline(__always) public static func sqrt(_ x: SIMD4<Double>) -> SIMD4<Double> { x.squareRoot() }
    @inline(__always) public static func floor(_ x: SIMD4<Double>) -> SIMD4<Double> { x.rounded(.down) }
    @inline(__always) public static func min(_ lhs: SIMD4<Double>, _ rhs: SIMD4<Double>) -> SIMD4<Double> {
        SIMDMath.min(lhs, rhs)
    }
    @inline(__always) public static func max(_ lhs: SIMD4<Double>, _ rhs: SIMD4<Double>) -> SIMD4<Double> {
        SIMDMath.max(lhs, rhs)
    }
    @inline(__always) public static func clamp(
        _ x: SIMD4<Double>, min: SIMD4<Double>, max: SIMD4<Double>
    ) -> SIMD4<Double> {
        SIMDMath.min(SIMDMath.max(x, min), max)
    }
    @inline(__always) public static func lessThan(_ lhs: SIMD4<Double>, _ rhs: SIMD4<Double>) -> Mask { lhs .< rhs }
    @inline(__always) public static func lessThanOrEqual(_ lhs: SIMD4<Double>, _ rhs: SIMD4<Double>) -> Mask {
        lhs .<= rhs
    }
    @inline(__always) public static func greaterThan(_ lhs: SIMD4<Double>, _ rhs: SIMD4<Double>) -> Mask { lhs .> rhs }
    @inline(__always) public static func greaterThanOrEqual(_ lhs: SIMD4<Double>, _ rhs: SIMD4<Double>) -> Mask {
        lhs .>= rhs
    }
    @inline(__always) public static func equal(_ lhs: SIMD4<Double>, _ rhs: SIMD4<Double>) -> Mask { lhs .== rhs }
    @inline(__always) public static func isFinite(_ x: SIMD4<Double>) -> Mask {
        (x .< SIMD4<Double>(repeating: .infinity)) .& (x .> SIMD4<Double>(repeating: -.infinity))
    }
    @inline(__always) public static func and(_ lhs: Mask, _ rhs: Mask) -> Mask { lhs .& rhs }
    @inline(__always) public static func or(_ lhs: Mask, _ rhs: Mask) -> Mask { lhs .| rhs }
    @inline(__always) public static func not(_ mask: Mask) -> Mask { .!mask }
    @inline(__always) public static func select(
        _ mask: Mask, then thenValue: SIMD4<Double>, else elseValue: SIMD4<Double>
    ) -> SIMD4<Double> {
        elseValue.replacing(with: thenValue, where: mask)
    }

    @inline(__always) public mutating func drawUniform01(for _: DistributionID) -> SIMD4<Double> {
        rng.nextUniformSIMD4()
    }
    @inline(__always) public mutating func drawStandardNormal(for _: DistributionID) -> SIMD4<Double> {
        SIMDDistributions.standardNormal4(using: &rng)
    }
    @inline(__always) public mutating func drawStandardGamma(
        for _: DistributionID, shape: SIMD4<Double>
    ) -> SIMD4<Double> {
        if all(shape .== SIMD4<Double>(repeating: shape[0])) {
            return SIMDDistributions.standardGamma4(shape: shape[0], using: &rng)
        }
        return SIMDDistributions.standardGamma(shape: shape, using: &rng)
    }
    @inline(__always) public mutating func drawPoisson(
        for _: DistributionID, rate: SIMD4<Double>
    ) -> SIMD4<Double> {
        if all(rate .== SIMD4<Double>(repeating: rate[0])) {
            return SIMDDistributions.poisson4(rate: rate[0], using: &rng)
        }
        return SIMDDistributions.poisson(rate: rate, using: &rng)
    }
    @inline(__always) public mutating func drawBinomial(
        for _: DistributionID, trials: SIMD4<Double>, probability: SIMD4<Double>
    ) -> SIMD4<Double> {
        if all(trials .== SIMD4<Double>(repeating: trials[0])),
            all(probability .== SIMD4<Double>(repeating: probability[0]))
        {
            return SIMDDistributions.binomial4(trials: trials[0], probability: probability[0], using: &rng)
        }
        return SIMDDistributions.binomial(trials: trials, probability: probability, using: &rng)
    }

    @inline(__always) public static func normalCDF(_ x: SIMD4<Double>) -> SIMD4<Double> {
        SIMDDistributions.normalCDF(x)
    }
    @inline(__always) public static func standardNormalInvCDF(_ u: SIMD4<Double>) -> SIMD4<Double> {
        SIMDDistributions.standardNormalInvCDF(u)
    }
    @inline(__always) public static func studentTCDF(_ t: SIMD4<Double>, df: SIMD4<Double>) -> SIMD4<Double> {
        SIMDDistributions.studentTCDF(t, df: df)
    }
    @inline(__always) public static func regularizedLowerGamma(
        x: SIMD4<Double>, shape: SIMD4<Double>
    ) -> SIMD4<Double> {
        SIMDDistributions.regularizedLowerGamma(x: x, shape: shape)
    }
    @inline(__always) public static func regularizedIncompleteBeta(
        x: SIMD4<Double>, alpha: SIMD4<Double>, beta: SIMD4<Double>
    ) -> SIMD4<Double> {
        SIMDDistributions.regularizedIncompleteBeta(x: x, alpha: alpha, beta: beta)
    }
    @inline(__always) public static func gammaInvCDF(u: SIMD4<Double>, shape: SIMD4<Double>) -> SIMD4<Double> {
        SIMDDistributions.gammaInvCDF(u: u, shape: shape)
    }
    @inline(__always) public static func betaInvCDF(
        u: SIMD4<Double>, alpha: SIMD4<Double>, beta: SIMD4<Double>
    ) -> SIMD4<Double> {
        SIMDDistributions.betaInvCDF(u: u, alpha: alpha, beta: beta)
    }
    @inline(__always) public static func poissonInvCDF(u: SIMD4<Double>, rate: SIMD4<Double>) -> SIMD4<Double> {
        SIMDDistributions.poissonInvCDF(u: u, rate: rate)
    }
    @inline(__always) public static func binomialInvCDF(
        u: SIMD4<Double>, trials: SIMD4<Double>, probability: SIMD4<Double>
    ) -> SIMD4<Double> {
        SIMDDistributions.binomialInvCDF(u: u, trials: trials, probability: probability)
    }
    @inline(__always) public static func negBinomialInvCDF(
        u: SIMD4<Double>, successes: SIMD4<Double>, probability: SIMD4<Double>
    ) -> SIMD4<Double> {
        SIMDDistributions.negBinomialInvCDF(u: u, successes: successes, probability: probability)
    }
}

// MARK: - Eager SIMD8 Backend

/// Eager `SIMD8<Double>` backend executing distribution recipes directly on ARM64 NEON.
public struct SIMD8DistributionBackend: DistributionBackend, Sendable {
    public typealias Value = SIMD8<Double>
    public typealias Mask = SIMDMask<SIMD8<Int64>>

    public var rng: DualXoshiro256StarStar

    public init(rng: DualXoshiro256StarStar) {
        self.rng = rng
    }

    @inline(__always) public static func constant(_ value: Double) -> SIMD8<Double> { SIMD8<Double>(repeating: value) }
    @inline(__always) public static func constantValue(of _: SIMD8<Double>) -> Double? { nil }
    @inline(__always) public static func add(_ lhs: SIMD8<Double>, _ rhs: SIMD8<Double>) -> SIMD8<Double> { lhs + rhs }
    @inline(__always) public static func sub(_ lhs: SIMD8<Double>, _ rhs: SIMD8<Double>) -> SIMD8<Double> { lhs - rhs }
    @inline(__always) public static func mul(_ lhs: SIMD8<Double>, _ rhs: SIMD8<Double>) -> SIMD8<Double> { lhs * rhs }
    @inline(__always) public static func div(_ lhs: SIMD8<Double>, _ rhs: SIMD8<Double>) -> SIMD8<Double> { lhs / rhs }
    @inline(__always) public static func neg(_ x: SIMD8<Double>) -> SIMD8<Double> { -x }
    @inline(__always) public static func exp(_ x: SIMD8<Double>) -> SIMD8<Double> { SIMDMath.exp(x) }
    @inline(__always) public static func log(_ x: SIMD8<Double>) -> SIMD8<Double> { SIMDMath.log(x) }
    @inline(__always) public static func sqrt(_ x: SIMD8<Double>) -> SIMD8<Double> { x.squareRoot() }
    @inline(__always) public static func floor(_ x: SIMD8<Double>) -> SIMD8<Double> { x.rounded(.down) }
    @inline(__always) public static func min(_ lhs: SIMD8<Double>, _ rhs: SIMD8<Double>) -> SIMD8<Double> {
        SIMDMath.min(lhs, rhs)
    }
    @inline(__always) public static func max(_ lhs: SIMD8<Double>, _ rhs: SIMD8<Double>) -> SIMD8<Double> {
        SIMDMath.max(lhs, rhs)
    }
    @inline(__always) public static func clamp(
        _ x: SIMD8<Double>, min: SIMD8<Double>, max: SIMD8<Double>
    ) -> SIMD8<Double> {
        SIMDMath.min(SIMDMath.max(x, min), max)
    }
    @inline(__always) public static func lessThan(_ lhs: SIMD8<Double>, _ rhs: SIMD8<Double>) -> Mask { lhs .< rhs }
    @inline(__always) public static func lessThanOrEqual(_ lhs: SIMD8<Double>, _ rhs: SIMD8<Double>) -> Mask {
        lhs .<= rhs
    }
    @inline(__always) public static func greaterThan(_ lhs: SIMD8<Double>, _ rhs: SIMD8<Double>) -> Mask { lhs .> rhs }
    @inline(__always) public static func greaterThanOrEqual(_ lhs: SIMD8<Double>, _ rhs: SIMD8<Double>) -> Mask {
        lhs .>= rhs
    }
    @inline(__always) public static func equal(_ lhs: SIMD8<Double>, _ rhs: SIMD8<Double>) -> Mask { lhs .== rhs }
    @inline(__always) public static func isFinite(_ x: SIMD8<Double>) -> Mask {
        (x .< SIMD8<Double>(repeating: .infinity)) .& (x .> SIMD8<Double>(repeating: -.infinity))
    }
    @inline(__always) public static func and(_ lhs: Mask, _ rhs: Mask) -> Mask { lhs .& rhs }
    @inline(__always) public static func or(_ lhs: Mask, _ rhs: Mask) -> Mask { lhs .| rhs }
    @inline(__always) public static func not(_ mask: Mask) -> Mask { .!mask }
    @inline(__always) public static func select(
        _ mask: Mask, then thenValue: SIMD8<Double>, else elseValue: SIMD8<Double>
    ) -> SIMD8<Double> {
        elseValue.replacing(with: thenValue, where: mask)
    }

    @inline(__always) public mutating func drawUniform01(for _: DistributionID) -> SIMD8<Double> {
        rng.nextUniformSIMD8()
    }
    @inline(__always) public mutating func drawStandardNormal(for _: DistributionID) -> SIMD8<Double> {
        SIMDDistributions.standardNormal8(using: &rng)
    }
    @inline(__always) public mutating func drawStandardGamma(
        for _: DistributionID, shape: SIMD8<Double>
    ) -> SIMD8<Double> {
        if all(shape .== SIMD8<Double>(repeating: shape[0])) {
            return SIMDDistributions.standardGamma8(shape: shape[0], using: &rng)
        }
        return SIMDDistributions.standardGamma(shape: shape, using: &rng)
    }
    @inline(__always) public mutating func drawPoisson(
        for _: DistributionID, rate: SIMD8<Double>
    ) -> SIMD8<Double> {
        if all(rate .== SIMD8<Double>(repeating: rate[0])) {
            return SIMDDistributions.poisson8(rate: rate[0], using: &rng)
        }
        return SIMDDistributions.poisson(rate: rate, using: &rng)
    }
    @inline(__always) public mutating func drawBinomial(
        for _: DistributionID, trials: SIMD8<Double>, probability: SIMD8<Double>
    ) -> SIMD8<Double> {
        if all(trials .== SIMD8<Double>(repeating: trials[0])),
            all(probability .== SIMD8<Double>(repeating: probability[0]))
        {
            return SIMDDistributions.binomial8(trials: trials[0], probability: probability[0], using: &rng)
        }
        return SIMDDistributions.binomial(trials: trials, probability: probability, using: &rng)
    }

    @inline(__always) public static func normalCDF(_ x: SIMD8<Double>) -> SIMD8<Double> {
        SIMDDistributions.normalCDF(x)
    }
    @inline(__always) public static func standardNormalInvCDF(_ u: SIMD8<Double>) -> SIMD8<Double> {
        SIMDDistributions.standardNormalInvCDF(u)
    }
    @inline(__always) public static func studentTCDF(_ t: SIMD8<Double>, df: SIMD8<Double>) -> SIMD8<Double> {
        SIMDDistributions.studentTCDF(t, df: df)
    }
    @inline(__always) public static func regularizedLowerGamma(
        x: SIMD8<Double>, shape: SIMD8<Double>
    ) -> SIMD8<Double> {
        SIMDDistributions.regularizedLowerGamma(x: x, shape: shape)
    }
    @inline(__always) public static func regularizedIncompleteBeta(
        x: SIMD8<Double>, alpha: SIMD8<Double>, beta: SIMD8<Double>
    ) -> SIMD8<Double> {
        SIMDDistributions.regularizedIncompleteBeta(x: x, alpha: alpha, beta: beta)
    }
    @inline(__always) public static func gammaInvCDF(u: SIMD8<Double>, shape: SIMD8<Double>) -> SIMD8<Double> {
        SIMDDistributions.gammaInvCDF(u: u, shape: shape)
    }
    @inline(__always) public static func betaInvCDF(
        u: SIMD8<Double>, alpha: SIMD8<Double>, beta: SIMD8<Double>
    ) -> SIMD8<Double> {
        SIMDDistributions.betaInvCDF(u: u, alpha: alpha, beta: beta)
    }
    @inline(__always) public static func poissonInvCDF(u: SIMD8<Double>, rate: SIMD8<Double>) -> SIMD8<Double> {
        SIMDDistributions.poissonInvCDF(u: u, rate: rate)
    }
    @inline(__always) public static func binomialInvCDF(
        u: SIMD8<Double>, trials: SIMD8<Double>, probability: SIMD8<Double>
    ) -> SIMD8<Double> {
        SIMDDistributions.binomialInvCDF(u: u, trials: trials, probability: probability)
    }
    @inline(__always) public static func negBinomialInvCDF(
        u: SIMD8<Double>, successes: SIMD8<Double>, probability: SIMD8<Double>
    ) -> SIMD8<Double> {
        SIMDDistributions.negBinomialInvCDF(u: u, successes: successes, probability: probability)
    }
}
