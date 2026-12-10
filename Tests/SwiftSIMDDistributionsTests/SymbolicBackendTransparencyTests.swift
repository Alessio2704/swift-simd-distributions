import SwiftSIMDDistributions
import SwiftSIMDDistributionsTestSupport
import Testing

// MARK: - Toy Symbolic AST Backend (Proving Optimizer Transparency)

private indirect enum ASTExpr: Sendable {
    case constant(Double)
    case uniform01(Int)
    case standardNormal(Int)
    case standardGamma(Int, Self)
    case poisson(Int, Self)
    case binomial(Int, Self, Self)
    case add(Self, Self)
    case sub(Self, Self)
    case mul(Self, Self)
    case div(Self, Self)
    case neg(Self)
    case exp(Self)
    case expm1(Self)
    case log(Self)
    case log1p(Self)
    case sqrt(Self)
    case floor(Self)
    case erfc(Self)
    case min(Self, Self)
    case max(Self, Self)
    case clamp(Self, Self, Self)
    case select(ASTMask, Self, Self)
    case normalCDF(Self)
    case standardNormalInvCDF(Self)
    case studentTCDF(Self, Self)
    case regularizedLowerGamma(Self, Self)
    case regularizedUpperGamma(Self, Self)
    case regularizedIncompleteBeta(Self, Self, Self)
    case gammaInvCDF(Self, Self)
    case betaInvCDF(Self, Self, Self)
    case poissonInvCDF(Self, Self)
    case binomialInvCDF(Self, Self, Self)
    case negBinomialInvCDF(Self, Self, Self)
}

private indirect enum ASTMask: Sendable {
    case lessThan(ASTExpr, ASTExpr)
    case lessThanOrEqual(ASTExpr, ASTExpr)
    case greaterThan(ASTExpr, ASTExpr)
    case greaterThanOrEqual(ASTExpr, ASTExpr)
    case equal(ASTExpr, ASTExpr)
    case isFinite(ASTExpr)
    case and(Self, Self)
    case not(Self)
}

private struct SymbolicValue: Sendable {
    let expr: ASTExpr
}

private struct SymbolicMask: Sendable {
    let mask: ASTMask
}

private struct FoldingBackend: DistributionBackend {
    typealias Value = SymbolicValue
    typealias Mask = SymbolicMask
    var drawCount = 0
    var emittedDraws: [(id: Int, expr: ASTExpr)] = []

    static func constant(_ value: Double) -> Value { SymbolicValue(expr: .constant(value)) }
    static func constantValue(of value: Value) -> Double? {
        if case let .constant(v) = value.expr { return v }
        return nil
    }
    static func add(_ lhs: Value, _ rhs: Value) -> Value { SymbolicValue(expr: .add(lhs.expr, rhs.expr)) }
    static func sub(_ lhs: Value, _ rhs: Value) -> Value { SymbolicValue(expr: .sub(lhs.expr, rhs.expr)) }
    static func mul(_ lhs: Value, _ rhs: Value) -> Value { SymbolicValue(expr: .mul(lhs.expr, rhs.expr)) }
    static func div(_ lhs: Value, _ rhs: Value) -> Value { SymbolicValue(expr: .div(lhs.expr, rhs.expr)) }
    static func neg(_ x: Value) -> Value { SymbolicValue(expr: .neg(x.expr)) }
    static func exp(_ x: Value) -> Value { SymbolicValue(expr: .exp(x.expr)) }
    static func expm1(_ x: Value) -> Value { SymbolicValue(expr: .expm1(x.expr)) }
    static func log(_ x: Value) -> Value { SymbolicValue(expr: .log(x.expr)) }
    static func log1p(_ x: Value) -> Value { SymbolicValue(expr: .log1p(x.expr)) }
    static func sqrt(_ x: Value) -> Value { SymbolicValue(expr: .sqrt(x.expr)) }
    static func floor(_ x: Value) -> Value { SymbolicValue(expr: .floor(x.expr)) }
    static func erfc(_ x: Value) -> Value { SymbolicValue(expr: .erfc(x.expr)) }
    static func min(_ lhs: Value, _ rhs: Value) -> Value { SymbolicValue(expr: .min(lhs.expr, rhs.expr)) }
    static func max(_ lhs: Value, _ rhs: Value) -> Value { SymbolicValue(expr: .max(lhs.expr, rhs.expr)) }
    static func clamp(_ x: Value, min: Value, max: Value) -> Value {
        SymbolicValue(expr: .clamp(x.expr, min.expr, max.expr))
    }
    static func lessThan(_ lhs: Value, _ rhs: Value) -> Mask { SymbolicMask(mask: .lessThan(lhs.expr, rhs.expr)) }
    static func lessThanOrEqual(_ lhs: Value, _ rhs: Value) -> Mask {
        SymbolicMask(mask: .lessThanOrEqual(lhs.expr, rhs.expr))
    }
    static func greaterThan(_ lhs: Value, _ rhs: Value) -> Mask {
        SymbolicMask(mask: .greaterThan(lhs.expr, rhs.expr))
    }
    static func greaterThanOrEqual(_ lhs: Value, _ rhs: Value) -> Mask {
        SymbolicMask(mask: .greaterThanOrEqual(lhs.expr, rhs.expr))
    }
    static func equal(_ lhs: Value, _ rhs: Value) -> Mask { SymbolicMask(mask: .equal(lhs.expr, rhs.expr)) }
    static func isFinite(_ x: Value) -> Mask { SymbolicMask(mask: .isFinite(x.expr)) }
    static func and(_ lhs: Mask, _ rhs: Mask) -> Mask { SymbolicMask(mask: .and(lhs.mask, rhs.mask)) }
    static func not(_ mask: Mask) -> Mask { SymbolicMask(mask: .not(mask.mask)) }
    static func select(_ mask: Mask, then thenValue: Value, else elseValue: Value) -> Value {
        SymbolicValue(expr: .select(mask.mask, thenValue.expr, elseValue.expr))
    }

    mutating func drawUniform01() -> Value {
        let id = drawCount
        drawCount += 1
        let e = ASTExpr.uniform01(id)
        emittedDraws.append((id, e))
        return SymbolicValue(expr: e)
    }

    mutating func drawStandardNormal() -> Value {
        let id = drawCount
        drawCount += 1
        let e = ASTExpr.standardNormal(id)
        emittedDraws.append((id, e))
        return SymbolicValue(expr: e)
    }

    mutating func drawStandardGamma(shape: Value) -> Value {
        let id = drawCount
        drawCount += 1
        let e = ASTExpr.standardGamma(id, shape.expr)
        emittedDraws.append((id, e))
        return SymbolicValue(expr: e)
    }

    mutating func drawPoisson(rate: Value) -> Value {
        let id = drawCount
        drawCount += 1
        let e = ASTExpr.poisson(id, rate.expr)
        emittedDraws.append((id, e))
        return SymbolicValue(expr: e)
    }

    mutating func drawBinomial(trials: Value, probability: Value) -> Value {
        let id = drawCount
        drawCount += 1
        let e = ASTExpr.binomial(id, trials.expr, probability.expr)
        emittedDraws.append((id, e))
        return SymbolicValue(expr: e)
    }

    static func normalCDF(_ x: Value) -> Value { SymbolicValue(expr: .normalCDF(x.expr)) }
    static func standardNormalInvCDF(_ u: Value) -> Value { SymbolicValue(expr: .standardNormalInvCDF(u.expr)) }
    static func studentTCDF(_ t: Value, df: Value) -> Value { SymbolicValue(expr: .studentTCDF(t.expr, df.expr)) }
    static func regularizedLowerGamma(x: Value, shape: Value) -> Value {
        SymbolicValue(expr: .regularizedLowerGamma(x.expr, shape.expr))
    }
    static func regularizedUpperGamma(x: Value, shape: Value) -> Value {
        SymbolicValue(expr: .regularizedUpperGamma(x.expr, shape.expr))
    }
    static func regularizedIncompleteBeta(x: Value, alpha: Value, beta: Value) -> Value {
        SymbolicValue(expr: .regularizedIncompleteBeta(x.expr, alpha.expr, beta.expr))
    }
    static func gammaInvCDF(u: Value, shape: Value) -> Value { SymbolicValue(expr: .gammaInvCDF(u.expr, shape.expr)) }
    static func betaInvCDF(u: Value, alpha: Value, beta: Value) -> Value {
        SymbolicValue(expr: .betaInvCDF(u.expr, alpha.expr, beta.expr))
    }
    static func poissonInvCDF(u: Value, rate: Value) -> Value { SymbolicValue(expr: .poissonInvCDF(u.expr, rate.expr)) }
    static func binomialInvCDF(u: Value, trials: Value, probability: Value) -> Value {
        SymbolicValue(expr: .binomialInvCDF(u.expr, trials.expr, probability.expr))
    }
    static func negBinomialInvCDF(u: Value, successes: Value, probability: Value) -> Value {
        SymbolicValue(expr: .negBinomialInvCDF(u.expr, successes.expr, probability.expr))
    }
}

private struct DynamicSymbolicBackend: DistributionBackend {
    typealias Value = SymbolicValue
    typealias Mask = SymbolicMask
    var drawCount = 0
    var emittedDraws: [(id: Int, expr: ASTExpr)] = []

    static func constant(_ value: Double) -> Value { FoldingBackend.constant(value) }
    static func constantValue(of _: Value) -> Double? { nil }
    static func add(_ lhs: Value, _ rhs: Value) -> Value { FoldingBackend.add(lhs, rhs) }
    static func sub(_ lhs: Value, _ rhs: Value) -> Value { FoldingBackend.sub(lhs, rhs) }
    static func mul(_ lhs: Value, _ rhs: Value) -> Value { FoldingBackend.mul(lhs, rhs) }
    static func div(_ lhs: Value, _ rhs: Value) -> Value { FoldingBackend.div(lhs, rhs) }
    static func neg(_ x: Value) -> Value { FoldingBackend.neg(x) }
    static func exp(_ x: Value) -> Value { FoldingBackend.exp(x) }
    static func expm1(_ x: Value) -> Value { FoldingBackend.expm1(x) }
    static func log(_ x: Value) -> Value { FoldingBackend.log(x) }
    static func log1p(_ x: Value) -> Value { FoldingBackend.log1p(x) }
    static func sqrt(_ x: Value) -> Value { FoldingBackend.sqrt(x) }
    static func floor(_ x: Value) -> Value { FoldingBackend.floor(x) }
    static func erfc(_ x: Value) -> Value { FoldingBackend.erfc(x) }
    static func min(_ lhs: Value, _ rhs: Value) -> Value { FoldingBackend.min(lhs, rhs) }
    static func max(_ lhs: Value, _ rhs: Value) -> Value { FoldingBackend.max(lhs, rhs) }
    static func clamp(_ x: Value, min: Value, max: Value) -> Value { FoldingBackend.clamp(x, min: min, max: max) }
    static func lessThan(_ lhs: Value, _ rhs: Value) -> Mask { FoldingBackend.lessThan(lhs, rhs) }
    static func lessThanOrEqual(_ lhs: Value, _ rhs: Value) -> Mask { FoldingBackend.lessThanOrEqual(lhs, rhs) }
    static func greaterThan(_ lhs: Value, _ rhs: Value) -> Mask { FoldingBackend.greaterThan(lhs, rhs) }
    static func greaterThanOrEqual(_ lhs: Value, _ rhs: Value) -> Mask { FoldingBackend.greaterThanOrEqual(lhs, rhs) }
    static func equal(_ lhs: Value, _ rhs: Value) -> Mask { FoldingBackend.equal(lhs, rhs) }
    static func isFinite(_ x: Value) -> Mask { FoldingBackend.isFinite(x) }
    static func and(_ lhs: Mask, _ rhs: Mask) -> Mask { FoldingBackend.and(lhs, rhs) }
    static func not(_ mask: Mask) -> Mask { FoldingBackend.not(mask) }
    static func select(_ mask: Mask, then thenValue: Value, else elseValue: Value) -> Value {
        FoldingBackend.select(mask, then: thenValue, else: elseValue)
    }

    mutating func drawUniform01() -> Value {
        let id = drawCount
        drawCount += 1
        let e = ASTExpr.uniform01(id)
        emittedDraws.append((id, e))
        return SymbolicValue(expr: e)
    }

    mutating func drawStandardNormal() -> Value {
        let id = drawCount
        drawCount += 1
        let e = ASTExpr.standardNormal(id)
        emittedDraws.append((id, e))
        return SymbolicValue(expr: e)
    }

    mutating func drawStandardGamma(shape: Value) -> Value {
        let id = drawCount
        drawCount += 1
        let e = ASTExpr.standardGamma(id, shape.expr)
        emittedDraws.append((id, e))
        return SymbolicValue(expr: e)
    }

    mutating func drawPoisson(rate: Value) -> Value {
        let id = drawCount
        drawCount += 1
        let e = ASTExpr.poisson(id, rate.expr)
        emittedDraws.append((id, e))
        return SymbolicValue(expr: e)
    }

    mutating func drawBinomial(trials: Value, probability: Value) -> Value {
        let id = drawCount
        drawCount += 1
        let e = ASTExpr.binomial(id, trials.expr, probability.expr)
        emittedDraws.append((id, e))
        return SymbolicValue(expr: e)
    }

    static func normalCDF(_ x: Value) -> Value { FoldingBackend.normalCDF(x) }
    static func standardNormalInvCDF(_ u: Value) -> Value { FoldingBackend.standardNormalInvCDF(u) }
    static func studentTCDF(_ t: Value, df: Value) -> Value { FoldingBackend.studentTCDF(t, df: df) }
    static func regularizedLowerGamma(x: Value, shape: Value) -> Value {
        FoldingBackend.regularizedLowerGamma(x: x, shape: shape)
    }
    static func regularizedUpperGamma(x: Value, shape: Value) -> Value {
        FoldingBackend.regularizedUpperGamma(x: x, shape: shape)
    }
    static func regularizedIncompleteBeta(x: Value, alpha: Value, beta: Value) -> Value {
        FoldingBackend.regularizedIncompleteBeta(x: x, alpha: alpha, beta: beta)
    }
    static func gammaInvCDF(u: Value, shape: Value) -> Value { FoldingBackend.gammaInvCDF(u: u, shape: shape) }
    static func betaInvCDF(u: Value, alpha: Value, beta: Value) -> Value {
        FoldingBackend.betaInvCDF(u: u, alpha: alpha, beta: beta)
    }
    static func poissonInvCDF(u: Value, rate: Value) -> Value { FoldingBackend.poissonInvCDF(u: u, rate: rate) }
    static func binomialInvCDF(u: Value, trials: Value, probability: Value) -> Value {
        FoldingBackend.binomialInvCDF(u: u, trials: trials, probability: probability)
    }
    static func negBinomialInvCDF(u: Value, successes: Value, probability: Value) -> Value {
        FoldingBackend.negBinomialInvCDF(u: u, successes: successes, probability: probability)
    }
}

private enum ASTInterpreter {
    private static func evalUniform(
        id: Int, using backend: inout SIMDDistributionBackend<SIMD8<Double>>, cache: inout [Int: SIMD8<Double>]
    ) -> SIMD8<Double> {
        if let cached = cache[id] { return cached }
        let val = backend.drawUniform01()
        cache[id] = val
        return val
    }

    private static func evalNormal(
        id: Int, using backend: inout SIMDDistributionBackend<SIMD8<Double>>, cache: inout [Int: SIMD8<Double>]
    ) -> SIMD8<Double> {
        if let cached = cache[id] { return cached }
        let val = backend.drawStandardNormal()
        cache[id] = val
        return val
    }

    private static func evalGamma(
        id: Int, shapeExpr: ASTExpr,
        using backend: inout SIMDDistributionBackend<SIMD8<Double>>, cache: inout [Int: SIMD8<Double>]
    ) -> SIMD8<Double> {
        if let cached = cache[id] { return cached }
        let shape = evalExpr(shapeExpr, using: &backend, cache: &cache)
        let val = backend.drawStandardGamma(shape: shape)
        cache[id] = val
        return val
    }

    private static func evalPoisson(
        id: Int, rateExpr: ASTExpr,
        using backend: inout SIMDDistributionBackend<SIMD8<Double>>, cache: inout [Int: SIMD8<Double>]
    ) -> SIMD8<Double> {
        if let cached = cache[id] { return cached }
        let rate = evalExpr(rateExpr, using: &backend, cache: &cache)
        let val = backend.drawPoisson(rate: rate)
        cache[id] = val
        return val
    }

    private static func evalBinomial(
        id: Int, trialsExpr: ASTExpr, probExpr: ASTExpr,
        using backend: inout SIMDDistributionBackend<SIMD8<Double>>, cache: inout [Int: SIMD8<Double>]
    ) -> SIMD8<Double> {
        if let cached = cache[id] { return cached }
        let trials = evalExpr(trialsExpr, using: &backend, cache: &cache)
        let prob = evalExpr(probExpr, using: &backend, cache: &cache)
        let val = backend.drawBinomial(trials: trials, probability: prob)
        cache[id] = val
        return val
    }

    static func evalExpr(
        _ expr: ASTExpr,
        using backend: inout SIMDDistributionBackend<SIMD8<Double>>,
        cache: inout [Int: SIMD8<Double>]
    ) -> SIMD8<Double> {
        switch expr {
        case let .constant(v): SIMDDistributionBackend<SIMD8<Double>>.constant(v)
        case let .uniform01(id): evalUniform(id: id, using: &backend, cache: &cache)
        case let .standardNormal(id): evalNormal(id: id, using: &backend, cache: &cache)

        case let .standardGamma(id, s):
            evalGamma(id: id, shapeExpr: s, using: &backend, cache: &cache)

        case let .poisson(id, r):
            evalPoisson(id: id, rateExpr: r, using: &backend, cache: &cache)

        case let .binomial(id, t, p):
            evalBinomial(id: id, trialsExpr: t, probExpr: p, using: &backend, cache: &cache)

        case let .add(a, b):
            SIMDDistributionBackend<SIMD8<Double>>.add(
                evalExpr(a, using: &backend, cache: &cache), evalExpr(b, using: &backend, cache: &cache))

        case let .sub(a, b):
            SIMDDistributionBackend<SIMD8<Double>>.sub(
                evalExpr(a, using: &backend, cache: &cache), evalExpr(b, using: &backend, cache: &cache))

        case let .mul(a, b):
            SIMDDistributionBackend<SIMD8<Double>>.mul(
                evalExpr(a, using: &backend, cache: &cache), evalExpr(b, using: &backend, cache: &cache))

        case let .div(a, b):
            SIMDDistributionBackend<SIMD8<Double>>.div(
                evalExpr(a, using: &backend, cache: &cache), evalExpr(b, using: &backend, cache: &cache))

        case let .neg(x): SIMDDistributionBackend<SIMD8<Double>>.neg(evalExpr(x, using: &backend, cache: &cache))
        case let .exp(x): SIMDDistributionBackend<SIMD8<Double>>.exp(evalExpr(x, using: &backend, cache: &cache))
        case let .expm1(x): SIMDDistributionBackend<SIMD8<Double>>.expm1(evalExpr(x, using: &backend, cache: &cache))
        case let .log(x): SIMDDistributionBackend<SIMD8<Double>>.log(evalExpr(x, using: &backend, cache: &cache))
        case let .log1p(x): SIMDDistributionBackend<SIMD8<Double>>.log1p(evalExpr(x, using: &backend, cache: &cache))
        case let .sqrt(x): SIMDDistributionBackend<SIMD8<Double>>.sqrt(evalExpr(x, using: &backend, cache: &cache))
        case let .floor(x): SIMDDistributionBackend<SIMD8<Double>>.floor(evalExpr(x, using: &backend, cache: &cache))
        case let .erfc(x): SIMDDistributionBackend<SIMD8<Double>>.erfc(evalExpr(x, using: &backend, cache: &cache))

        case let .min(a, b):
            SIMDDistributionBackend<SIMD8<Double>>.min(
                evalExpr(a, using: &backend, cache: &cache), evalExpr(b, using: &backend, cache: &cache))

        case let .max(a, b):
            SIMDDistributionBackend<SIMD8<Double>>.max(
                evalExpr(a, using: &backend, cache: &cache), evalExpr(b, using: &backend, cache: &cache))

        case let .clamp(x, lo, hi):
            SIMDDistributionBackend<SIMD8<Double>>.clamp(
                evalExpr(x, using: &backend, cache: &cache),
                min: evalExpr(lo, using: &backend, cache: &cache),
                max: evalExpr(hi, using: &backend, cache: &cache))

        case let .select(m, t, e):
            SIMDDistributionBackend<SIMD8<Double>>.select(
                evalMask(m, using: &backend, cache: &cache),
                then: evalExpr(t, using: &backend, cache: &cache),
                else: evalExpr(e, using: &backend, cache: &cache))

        case let .normalCDF(x):
            SIMDDistributionBackend<SIMD8<Double>>.normalCDF(evalExpr(x, using: &backend, cache: &cache))

        case let .standardNormalInvCDF(u):
            SIMDDistributionBackend<SIMD8<Double>>.standardNormalInvCDF(evalExpr(u, using: &backend, cache: &cache))

        case let .studentTCDF(t, df):
            SIMDDistributionBackend<SIMD8<Double>>.studentTCDF(
                evalExpr(t, using: &backend, cache: &cache), df: evalExpr(df, using: &backend, cache: &cache))

        case let .regularizedLowerGamma(x, s):
            SIMDDistributionBackend<SIMD8<Double>>.regularizedLowerGamma(
                x: evalExpr(x, using: &backend, cache: &cache), shape: evalExpr(s, using: &backend, cache: &cache))

        case let .regularizedUpperGamma(x, s):
            SIMDDistributionBackend<SIMD8<Double>>.regularizedUpperGamma(
                x: evalExpr(x, using: &backend, cache: &cache), shape: evalExpr(s, using: &backend, cache: &cache))

        case let .regularizedIncompleteBeta(x, a, b):
            SIMDDistributionBackend<SIMD8<Double>>.regularizedIncompleteBeta(
                x: evalExpr(x, using: &backend, cache: &cache),
                alpha: evalExpr(a, using: &backend, cache: &cache),
                beta: evalExpr(b, using: &backend, cache: &cache))

        case let .gammaInvCDF(u, s):
            SIMDDistributionBackend<SIMD8<Double>>.gammaInvCDF(
                u: evalExpr(u, using: &backend, cache: &cache), shape: evalExpr(s, using: &backend, cache: &cache))

        case let .betaInvCDF(u, a, b):
            SIMDDistributionBackend<SIMD8<Double>>.betaInvCDF(
                u: evalExpr(u, using: &backend, cache: &cache),
                alpha: evalExpr(a, using: &backend, cache: &cache),
                beta: evalExpr(b, using: &backend, cache: &cache))

        case let .poissonInvCDF(u, r):
            SIMDDistributionBackend<SIMD8<Double>>.poissonInvCDF(
                u: evalExpr(u, using: &backend, cache: &cache), rate: evalExpr(r, using: &backend, cache: &cache))

        case let .binomialInvCDF(u, t, p):
            SIMDDistributionBackend<SIMD8<Double>>.binomialInvCDF(
                u: evalExpr(u, using: &backend, cache: &cache),
                trials: evalExpr(t, using: &backend, cache: &cache),
                probability: evalExpr(p, using: &backend, cache: &cache))

        case let .negBinomialInvCDF(u, r, p):
            SIMDDistributionBackend<SIMD8<Double>>.negBinomialInvCDF(
                u: evalExpr(u, using: &backend, cache: &cache),
                successes: evalExpr(r, using: &backend, cache: &cache),
                probability: evalExpr(p, using: &backend, cache: &cache))
        }
    }

    static func evalMask(
        _ mask: ASTMask,
        using backend: inout SIMDDistributionBackend<SIMD8<Double>>,
        cache: inout [Int: SIMD8<Double>]
    ) -> SIMDMask<SIMD8<Int64>> {
        switch mask {
        case let .lessThan(a, b):
            SIMDDistributionBackend<SIMD8<Double>>.lessThan(
                evalExpr(a, using: &backend, cache: &cache), evalExpr(b, using: &backend, cache: &cache))

        case let .lessThanOrEqual(a, b):
            SIMDDistributionBackend<SIMD8<Double>>.lessThanOrEqual(
                evalExpr(a, using: &backend, cache: &cache), evalExpr(b, using: &backend, cache: &cache))

        case let .greaterThan(a, b):
            SIMDDistributionBackend<SIMD8<Double>>.greaterThan(
                evalExpr(a, using: &backend, cache: &cache), evalExpr(b, using: &backend, cache: &cache))

        case let .greaterThanOrEqual(a, b):
            SIMDDistributionBackend<SIMD8<Double>>.greaterThanOrEqual(
                evalExpr(a, using: &backend, cache: &cache), evalExpr(b, using: &backend, cache: &cache))

        case let .equal(a, b):
            SIMDDistributionBackend<SIMD8<Double>>.equal(
                evalExpr(a, using: &backend, cache: &cache), evalExpr(b, using: &backend, cache: &cache))

        case let .isFinite(x):
            SIMDDistributionBackend<SIMD8<Double>>.isFinite(evalExpr(x, using: &backend, cache: &cache))

        case let .and(a, b):
            SIMDDistributionBackend<SIMD8<Double>>.and(
                evalMask(a, using: &backend, cache: &cache), evalMask(b, using: &backend, cache: &cache))

        case let .not(m): SIMDDistributionBackend<SIMD8<Double>>.not(evalMask(m, using: &backend, cache: &cache))
        }
    }
}

extension ASTInterpreter {
    static func countSelects(_ expr: ASTExpr) -> Int {
        switch expr {
        case .constant, .uniform01, .standardNormal:
            return 0

        case let .standardGamma(_, s), let .poisson(_, s):
            return countSelects(s)

        case let .binomial(_, a, b), let .add(a, b), let .sub(a, b), let .mul(a, b), let .div(a, b),
            let .min(a, b), let .max(a, b), let .studentTCDF(a, b), let .regularizedLowerGamma(a, b),
            let .regularizedUpperGamma(a, b), let .gammaInvCDF(a, b), let .poissonInvCDF(a, b):
            return countSelects(a) + countSelects(b)

        case let .neg(x), let .exp(x), let .expm1(x), let .log(x), let .log1p(x), let .sqrt(x), let .floor(x),
            let .erfc(x), let .normalCDF(x), let .standardNormalInvCDF(x):
            return countSelects(x)

        case let .clamp(a, b, c), let .regularizedIncompleteBeta(a, b, c),
            let .betaInvCDF(a, b, c), let .binomialInvCDF(a, b, c), let .negBinomialInvCDF(a, b, c):
            return countSelects(a) + countSelects(b) + countSelects(c)

        case let .select(_, t, e):
            return 1 + countSelects(t) + countSelects(e)
        }
    }

    static func countSpecialInvNormal(_ expr: ASTExpr) -> Int {
        switch expr {
        case .constant, .uniform01, .standardNormal:
            return 0

        case let .standardGamma(_, s), let .poisson(_, s):
            return countSpecialInvNormal(s)

        case let .binomial(_, a, b), let .add(a, b), let .sub(a, b), let .mul(a, b), let .div(a, b),
            let .min(a, b), let .max(a, b), let .studentTCDF(a, b), let .regularizedLowerGamma(a, b),
            let .regularizedUpperGamma(a, b), let .gammaInvCDF(a, b), let .poissonInvCDF(a, b):
            return countSpecialInvNormal(a) + countSpecialInvNormal(b)

        case let .neg(x), let .exp(x), let .expm1(x), let .log(x), let .log1p(x), let .sqrt(x), let .floor(x):
            return countSpecialInvNormal(x)

        case let .erfc(x), let .normalCDF(x), let .standardNormalInvCDF(x):
            return 1 + countSpecialInvNormal(x)

        case let .clamp(a, b, c), let .regularizedIncompleteBeta(a, b, c),
            let .betaInvCDF(a, b, c), let .binomialInvCDF(a, b, c), let .negBinomialInvCDF(a, b, c):
            return countSpecialInvNormal(a) + countSpecialInvNormal(b) + countSpecialInvNormal(c)

        case let .select(_, t, e):
            return countSpecialInvNormal(t) + countSpecialInvNormal(e)
        }
    }
}

@Suite("Symbolic Backend Transparency Tests")
struct SymbolicBackendTransparencyTests {
    @Test("Every DistributionID, Truncated, and Copula recipe evaluates identically on symbolic AST and eager SIMD8")
    func verifySymbolicTransparency() {
        for (idx, id) in DistributionID.allCases.enumerated() {
            var symBackend = FoldingBackend()
            let ast = DistributionOracleCatalog.sampleGeneric(id: id, using: &symBackend)
            #expect(symBackend.drawCount >= 1, "\(id) emitted no stochastic primitive in symbolic AST")

            var dynBackend = DynamicSymbolicBackend()
            let dynAst = DistributionOracleCatalog.sampleGeneric(id: id, using: &dynBackend)
            #expect(
                ASTInterpreter.countSelects(ast.expr) <= ASTInterpreter.countSelects(dynAst.expr),
                "\(id) folding backend should emit <= selects than dynamic backend")
            if id == .pert || id == .normal || id == .binomial {
                #expect(
                    ASTInterpreter.countSelects(ast.expr) < ASTInterpreter.countSelects(dynAst.expr),
                    "\(id) constant folding must eliminate runtime validation selects")
            }

            var eagerBackend = SIMDDistributionBackend<SIMD8<Double>>(
                rng: DualXoshiro256StarStar(seed: 0x9999_0001 &+ UInt64(idx)))
            var astBackend = SIMDDistributionBackend<SIMD8<Double>>(
                rng: DualXoshiro256StarStar(seed: 0x9999_0001 &+ UInt64(idx)))
            var dynEvalBackend = SIMDDistributionBackend<SIMD8<Double>>(
                rng: DualXoshiro256StarStar(seed: 0x9999_0001 &+ UInt64(idx)))

            var astCache: [Int: SIMD8<Double>] = [:]
            var dynCache: [Int: SIMD8<Double>] = [:]
            let eagerVal = DistributionOracleCatalog.sampleGeneric(id: id, using: &eagerBackend)
            let astVal = ASTInterpreter.evalExpr(ast.expr, using: &astBackend, cache: &astCache)
            let dynVal = ASTInterpreter.evalExpr(dynAst.expr, using: &dynEvalBackend, cache: &dynCache)

            for lane in 0..<8 {
                #expect(
                    statULPDistance(eagerVal[lane], astVal[lane]) <= 1,
                    "\(id) symbolic vs eager divergence at lane \(lane): \(eagerVal[lane]) vs \(astVal[lane])")
                #expect(
                    statULPDistance(eagerVal[lane], dynVal[lane]) <= 1,
                    "\(id) dynamic symbolic vs eager divergence at lane \(lane)")
            }
        }

        for copulaKind in CopulaKind.allCases {
            let copula = DistributionOracleCatalog.copulaSpec(for: copulaKind, studentTDF: 4.0)
            var symBackend = FoldingBackend()
            let (u0, u1) = CopulaRecipes.bivariateUniforms(
                rho: 0.6, kind: .spearman, copula: copula, using: &symBackend)
            let trunc = ScalarDistribution.normal(
                mean: FoldingBackend.constant(1.0), std: FoldingBackend.constant(2.0)
            ).truncatedInvCDF(
                u: u0, min: FoldingBackend.constant(0.0), max: FoldingBackend.constant(5.0),
                using: FoldingBackend.self)
            let sumAST = FoldingBackend.add(
                trunc,
                ScalarDistribution.pert(
                    min: FoldingBackend.constant(1.0),
                    mode: FoldingBackend.constant(3.0),
                    max: FoldingBackend.constant(7.0)
                ).invCDF(u: u1, latentNormal: nil, using: FoldingBackend.self))
            #expect(ASTInterpreter.countSelects(sumAST.expr) >= 1)

            var astBackend = SIMDDistributionBackend<SIMD8<Double>>(rng: DualXoshiro256StarStar(seed: 0x3141_5926))
            var eagerBackend = SIMDDistributionBackend<SIMD8<Double>>(rng: DualXoshiro256StarStar(seed: 0x3141_5926))
            var copulaCache: [Int: SIMD8<Double>] = [:]
            for (_, drawExpr) in symBackend.emittedDraws {
                _ = ASTInterpreter.evalExpr(drawExpr, using: &astBackend, cache: &copulaCache)
            }
            let astOut = ASTInterpreter.evalExpr(sumAST.expr, using: &astBackend, cache: &copulaCache)

            let (eu0, eu1) = CopulaRecipes.bivariateUniforms(
                rho: 0.6, kind: .spearman, copula: copula, using: &eagerBackend)
            let etrunc = ScalarDistribution.normal(
                mean: SIMDDistributionBackend<SIMD8<Double>>.constant(1.0),
                std: SIMDDistributionBackend<SIMD8<Double>>.constant(2.0)
            ).truncatedInvCDF(
                u: eu0, min: SIMDDistributionBackend<SIMD8<Double>>.constant(0.0),
                max: SIMDDistributionBackend<SIMD8<Double>>.constant(5.0),
                using: SIMDDistributionBackend<SIMD8<Double>>.self)
            let eagerOut = SIMDDistributionBackend<SIMD8<Double>>.add(
                etrunc,
                ScalarDistribution.pert(
                    min: SIMDDistributionBackend<SIMD8<Double>>.constant(1.0),
                    mode: SIMDDistributionBackend<SIMD8<Double>>.constant(3.0),
                    max: SIMDDistributionBackend<SIMD8<Double>>.constant(7.0)
                ).invCDF(u: eu1, latentNormal: nil, using: SIMDDistributionBackend<SIMD8<Double>>.self))

            for lane in 0..<8 {
                #expect(
                    statULPDistance(eagerOut[lane], astOut[lane]) <= 1,
                    "\(copulaKind) symbolic copula+truncated divergence at lane \(lane)")
            }
        }
    }
}

extension SymbolicBackendTransparencyTests {
    @Test("All 16 scalar distributions match eager SIMD8 across CDF, InvCDF, latentNormal, and Truncated recipes")
    func verifyAllScalarRecipesSymbolicParity() {
        for (idx, id) in DistributionID.scalarCorrelatableCases.enumerated() {
            let spec = DistributionOracleCatalog.spec(for: id)
            let (a, b) = spec.truncationTwoSided
            let xVal = 0.5 * (a + b)
            let uVal = 0.37
            let zVal = 0.42

            let eagerDist = DistributionOracleCatalog.scalarDistribution(
                id: id, using: SIMDDistributionBackend<SIMD8<Double>>.self)
            let foldDist = DistributionOracleCatalog.scalarDistribution(id: id, using: FoldingBackend.self)
            let dynDist = DistributionOracleCatalog.scalarDistribution(id: id, using: DynamicSymbolicBackend.self)

            let eagerCDF = eagerDist.cdf(SIMD8(repeating: xVal), using: SIMDDistributionBackend<SIMD8<Double>>.self)
            let foldCDF = foldDist.cdf(FoldingBackend.constant(xVal), using: FoldingBackend.self)
            let dynCDF = dynDist.cdf(DynamicSymbolicBackend.constant(xVal), using: DynamicSymbolicBackend.self)
            assertSymbolicMatchesEager(eagerCDF, foldExpr: foldCDF.expr, dynExpr: dynCDF.expr, label: "\(id) cdf")

            let eagerInv = eagerDist.invCDF(
                u: SIMD8(repeating: uVal), latentNormal: SIMD8(repeating: zVal),
                using: SIMDDistributionBackend<SIMD8<Double>>.self)
            let foldInv = foldDist.invCDF(
                u: FoldingBackend.constant(uVal), latentNormal: FoldingBackend.constant(zVal),
                using: FoldingBackend.self)
            let dynInv = dynDist.invCDF(
                u: DynamicSymbolicBackend.constant(uVal), latentNormal: DynamicSymbolicBackend.constant(zVal),
                using: DynamicSymbolicBackend.self)
            assertSymbolicMatchesEager(eagerInv, foldExpr: foldInv.expr, dynExpr: dynInv.expr, label: "\(id) invCDF")

            if id == .normal || id == .logNormal {
                #expect(ASTInterpreter.countSpecialInvNormal(foldInv.expr) == 0, "\(id) should skip erfc/invCDF")
            }

            let eagerTCDF = eagerDist.truncatedCDF(
                SIMD8(repeating: xVal), min: SIMD8(repeating: a), max: SIMD8(repeating: b),
                using: SIMDDistributionBackend<SIMD8<Double>>.self)
            let foldTCDF = foldDist.truncatedCDF(
                FoldingBackend.constant(xVal), min: FoldingBackend.constant(a), max: FoldingBackend.constant(b),
                using: FoldingBackend.self)
            let dynTCDF = dynDist.truncatedCDF(
                DynamicSymbolicBackend.constant(xVal), min: DynamicSymbolicBackend.constant(a),
                max: DynamicSymbolicBackend.constant(b), using: DynamicSymbolicBackend.self)
            assertSymbolicMatchesEager(
                eagerTCDF, foldExpr: foldTCDF.expr, dynExpr: dynTCDF.expr, label: "\(id) truncatedCDF")

            let eagerTInv = eagerDist.truncatedInvCDF(
                u: SIMD8(repeating: uVal), min: SIMD8(repeating: a), max: SIMD8(repeating: b),
                using: SIMDDistributionBackend<SIMD8<Double>>.self)
            let foldTInv = foldDist.truncatedInvCDF(
                u: FoldingBackend.constant(uVal), min: FoldingBackend.constant(a), max: FoldingBackend.constant(b),
                using: FoldingBackend.self)
            let dynTInv = dynDist.truncatedInvCDF(
                u: DynamicSymbolicBackend.constant(uVal), min: DynamicSymbolicBackend.constant(a),
                max: DynamicSymbolicBackend.constant(b), using: DynamicSymbolicBackend.self)
            assertSymbolicMatchesEager(
                eagerTInv, foldExpr: foldTInv.expr, dynExpr: dynTInv.expr, label: "\(id) truncatedInvCDF")

            verifyTruncatedSampleSymbolicParity(id: id, seedOffset: idx, min: a, max: b)
        }
    }

    @Test("Dynamic invalid parameters and reversed truncation bounds propagate NaN across all 16 scalar distributions")
    func verifyDynamicInvalidNaNPropagation() {
        for (idx, id) in DistributionID.scalarCorrelatableCases.enumerated() {
            let seed = 0x7777_0001 &+ UInt64(idx)
            var dynBackend = DynamicSymbolicBackend()
            let invalidDist = DistributionOracleCatalog.invalidScalarDistribution(
                id: id, using: DynamicSymbolicBackend.self)
            let validDist = DistributionOracleCatalog.scalarDistribution(id: id, using: DynamicSymbolicBackend.self)

            let sampleAST = invalidDist.sample(using: &dynBackend)
            let cdfAST = invalidDist.cdf(DynamicSymbolicBackend.constant(0.5), using: DynamicSymbolicBackend.self)
            let invAST = invalidDist.invCDF(u: DynamicSymbolicBackend.constant(0.5), using: DynamicSymbolicBackend.self)
            let truncAST = validDist.truncatedSample(
                min: DynamicSymbolicBackend.constant(100.0), max: DynamicSymbolicBackend.constant(50.0),
                using: &dynBackend)

            var evalBackend = SIMDDistributionBackend<SIMD8<Double>>(rng: DualXoshiro256StarStar(seed: seed))
            var cache: [Int: SIMD8<Double>] = [:]
            for (_, drawExpr) in dynBackend.emittedDraws {
                _ = ASTInterpreter.evalExpr(drawExpr, using: &evalBackend, cache: &cache)
            }
            for (name, expr) in [
                ("sample", sampleAST.expr), ("cdf", cdfAST.expr), ("invCDF", invAST.expr),
                ("reversedTruncatedSample", truncAST.expr)
            ] {
                let out = ASTInterpreter.evalExpr(expr, using: &evalBackend, cache: &cache)
                for lane in 0..<8 {
                    #expect(out[lane].isNaN, "\(id) dynamic \(name) lane \(lane) should be NaN, got \(out[lane])")
                }
            }
        }
    }

    @Test("Multivariate CopulaRecipes.correlatedUniforms matches eager SIMD8 on 3x3 and 4x4 matrices")
    func verifyMultivariateCopulaSymbolicParity() {
        let matrix3: [[Double]] = [
            [1.0, 0.6, -0.3],
            [0.6, 1.0, 0.2],
            [-0.3, 0.2, 1.0]
        ]
        let matrix4: [[Double]] = [
            [1.0, 0.5, -0.2, 0.3],
            [0.5, 1.0, 0.4, -0.1],
            [-0.2, 0.4, 1.0, 0.25],
            [0.3, -0.1, 0.25, 1.0]
        ]

        for (mIdx, rawRows) in [matrix3, matrix4].enumerated() {
            let cholesky = CopulaLinearAlgebra.cholesky(rawRows: rawRows, kind: .spearman)
            for (cIdx, copulaKind) in CopulaKind.allCases.enumerated() {
                let copula = DistributionOracleCatalog.copulaSpec(for: copulaKind, studentTDF: 4.0)
                let seed = 0x5555_0001 &+ UInt64(mIdx * 8 + cIdx)

                var foldBackend = FoldingBackend()
                let symUniforms = CopulaRecipes.correlatedUniforms(
                    choleskyRows: cholesky, copula: copula, using: &foldBackend)

                var astBackend = SIMDDistributionBackend<SIMD8<Double>>(rng: DualXoshiro256StarStar(seed: seed))
                var eagerBackend = SIMDDistributionBackend<SIMD8<Double>>(rng: DualXoshiro256StarStar(seed: seed))
                var cache: [Int: SIMD8<Double>] = [:]
                for (_, drawExpr) in foldBackend.emittedDraws {
                    _ = ASTInterpreter.evalExpr(drawExpr, using: &astBackend, cache: &cache)
                }
                let eagerUniforms = CopulaRecipes.correlatedUniforms(
                    choleskyRows: cholesky, copula: copula, using: &eagerBackend)

                #expect(symUniforms.count == eagerUniforms.count)
                for dim in symUniforms.indices {
                    let astOut = ASTInterpreter.evalExpr(symUniforms[dim].expr, using: &astBackend, cache: &cache)
                    for lane in 0..<8 {
                        #expect(
                            statULPDistance(eagerUniforms[dim][lane], astOut[lane]) <= 1,
                            "Multivariate \(rawRows.count)D \(copulaKind) dim \(dim) lane \(lane) mismatch")
                    }
                }
            }
        }
    }

    private func verifyTruncatedSampleSymbolicParity(
        id: DistributionID,
        seedOffset: Int,
        min: Double,
        max: Double
    ) {
        let seed = 0x8888_0001 &+ UInt64(seedOffset)
        var foldBackend = FoldingBackend()
        let foldAST = DistributionOracleCatalog.scalarDistribution(id: id, using: FoldingBackend.self).truncatedSample(
            min: FoldingBackend.constant(min), max: FoldingBackend.constant(max), using: &foldBackend)

        var dynBackend = DynamicSymbolicBackend()
        let dynAST = DistributionOracleCatalog.scalarDistribution(id: id, using: DynamicSymbolicBackend.self)
            .truncatedSample(
                min: DynamicSymbolicBackend.constant(min), max: DynamicSymbolicBackend.constant(max),
                using: &dynBackend)

        var eagerBackend = SIMDDistributionBackend<SIMD8<Double>>(rng: DualXoshiro256StarStar(seed: seed))
        var foldEval = SIMDDistributionBackend<SIMD8<Double>>(rng: DualXoshiro256StarStar(seed: seed))
        var dynEval = SIMDDistributionBackend<SIMD8<Double>>(rng: DualXoshiro256StarStar(seed: seed))
        var foldCache: [Int: SIMD8<Double>] = [:]
        var dynCache: [Int: SIMD8<Double>] = [:]
        for (_, d) in foldBackend.emittedDraws { _ = ASTInterpreter.evalExpr(d, using: &foldEval, cache: &foldCache) }
        for (_, d) in dynBackend.emittedDraws { _ = ASTInterpreter.evalExpr(d, using: &dynEval, cache: &dynCache) }

        let eagerOut = DistributionOracleCatalog.scalarDistribution(
            id: id, using: SIMDDistributionBackend<SIMD8<Double>>.self
        )
        .truncatedSample(min: SIMD8(repeating: min), max: SIMD8(repeating: max), using: &eagerBackend)
        let foldOut = ASTInterpreter.evalExpr(foldAST.expr, using: &foldEval, cache: &foldCache)
        let dynOut = ASTInterpreter.evalExpr(dynAST.expr, using: &dynEval, cache: &dynCache)

        for lane in 0..<8 {
            #expect(statULPDistance(eagerOut[lane], foldOut[lane]) <= 1, "\(id) truncatedSample fold")
            #expect(statULPDistance(eagerOut[lane], dynOut[lane]) <= 1, "\(id) truncatedSample dyn")
        }
    }

    private func assertSymbolicMatchesEager(
        _ eager: SIMD8<Double>,
        foldExpr: ASTExpr,
        dynExpr: ASTExpr,
        label: String
    ) {
        var b1 = SIMDDistributionBackend<SIMD8<Double>>(rng: DualXoshiro256StarStar(seed: 1))
        var b2 = SIMDDistributionBackend<SIMD8<Double>>(rng: DualXoshiro256StarStar(seed: 1))
        var c1: [Int: SIMD8<Double>] = [:]
        var c2: [Int: SIMD8<Double>] = [:]
        let foldOut = ASTInterpreter.evalExpr(foldExpr, using: &b1, cache: &c1)
        let dynOut = ASTInterpreter.evalExpr(dynExpr, using: &b2, cache: &c2)
        for lane in 0..<8 {
            #expect(
                statULPDistance(eager[lane], foldOut[lane]) <= 1,
                "\(label) fold divergence at lane \(lane): \(eager[lane]) vs \(foldOut[lane])")
            #expect(
                statULPDistance(eager[lane], dynOut[lane]) <= 1,
                "\(label) dyn divergence at lane \(lane): \(eager[lane]) vs \(dynOut[lane])")
        }
    }
}
