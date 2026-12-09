// MARK: - Transparent Truncated Distribution Recipes

/// Single-source-of-truth transparent formulas for one-sided and two-sided truncated distributions.
public enum TruncatedRecipes {
    /// Evaluates truncated inverse-CDF sampling / quantile transform for a continuous distribution.
    @inlinable
    public static func continuousTruncatedInvCDF<B: DistributionBackend>(
        u: B.Value,
        min: B.Value?,
        max: B.Value?,
        baseCDF: (B.Value) -> B.Value,
        baseInvCDF: (B.Value) -> B.Value,
        using _: B.Type
    ) -> B.Value {
        let fa = min.map(baseCDF) ?? B.constant(0.0)
        let fb = max.map(baseCDF) ?? B.constant(1.0)
        var valid = B.and(
            B.and(B.isFinite(fa), B.isFinite(fb)),
            B.and(
                B.greaterThan(fb, fa),
                B.and(B.greaterThanOrEqual(fa, B.constant(0.0)), B.lessThanOrEqual(fb, B.constant(1.0)))
            )
        )
        if let minVal = min { valid = B.and(valid, B.isFinite(minVal)) }
        if let maxVal = max { valid = B.and(valid, B.isFinite(maxVal)) }
        if let minVal = min, let maxVal = max {
            valid = B.and(valid, B.lessThanOrEqual(minVal, maxVal))
        }

        let safeU = B.clamp(u, min: B.constant(0.0), max: B.constant(1.0))
        let uPrime = B.clamp(B.add(fa, B.mul(safeU, B.sub(fb, fa))), min: fa, max: fb)
        var x = baseInvCDF(uPrime)
        if let minVal = min { x = B.max(x, minVal) }
        if let maxVal = max { x = B.min(x, maxVal) }
        return B.select(valid, then: x, else: B.constant(.nan))
    }

    /// Evaluates truncated inverse-CDF sampling / quantile transform for an integer-supported discrete distribution.
    @inlinable
    public static func discreteTruncatedInvCDF<B: DistributionBackend>(
        u: B.Value,
        min: B.Value?,
        max: B.Value?,
        baseCDF: (B.Value) -> B.Value,
        baseInvCDF: (B.Value) -> B.Value,
        using _: B.Type
    ) -> B.Value {
        let ceilMin = min.map { B.neg(B.floor(B.neg($0))) }
        let floorMax = max.map { B.floor($0) }
        let fa = ceilMin.map { baseCDF(B.sub($0, B.constant(1.0))) } ?? B.constant(0.0)
        let fb = floorMax.map(baseCDF) ?? B.constant(1.0)

        var valid = B.and(
            B.and(B.isFinite(fa), B.isFinite(fb)),
            B.and(
                B.greaterThan(fb, fa),
                B.and(B.greaterThanOrEqual(fa, B.constant(0.0)), B.lessThanOrEqual(fb, B.constant(1.0)))
            )
        )
        if let minVal = min { valid = B.and(valid, B.isFinite(minVal)) }
        if let maxVal = max { valid = B.and(valid, B.isFinite(maxVal)) }
        if let loInt = ceilMin, let hiInt = floorMax {
            valid = B.and(valid, B.lessThanOrEqual(loInt, hiInt))
        }

        let safeU = B.clamp(u, min: B.constant(1.0e-15), max: B.constant(1.0 - 1.0e-15))
        let uPrime = B.clamp(B.add(fa, B.mul(safeU, B.sub(fb, fa))), min: fa, max: fb)
        var x = baseInvCDF(uPrime)
        if let loInt = ceilMin { x = B.max(x, loInt) }
        if let hiInt = floorMax { x = B.min(x, hiInt) }
        return B.select(valid, then: x, else: B.constant(.nan))
    }

    /// Evaluates truncated CDF `F_T(x) = (F(x) - F(a)) / (F(b) - F(a))` for a continuous distribution.
    @inlinable
    public static func continuousTruncatedCDF<B: DistributionBackend>(
        _ x: B.Value,
        min: B.Value?,
        max: B.Value?,
        baseCDF: (B.Value) -> B.Value,
        using _: B.Type
    ) -> B.Value {
        let fa = min.map(baseCDF) ?? B.constant(0.0)
        let fb = max.map(baseCDF) ?? B.constant(1.0)
        var valid = B.and(B.equal(x, x), B.greaterThan(fb, fa))
        if let minVal = min { valid = B.and(valid, B.isFinite(minVal)) }
        if let maxVal = max { valid = B.and(valid, B.isFinite(maxVal)) }
        if let minVal = min, let maxVal = max {
            valid = B.and(valid, B.lessThanOrEqual(minVal, maxVal))
        }

        let safeSpan = B.select(B.greaterThan(fb, fa), then: B.sub(fb, fa), else: B.constant(1.0))
        let raw = B.clamp(B.div(B.sub(baseCDF(x), fa), safeSpan), min: B.constant(0.0), max: B.constant(1.0))
        var res = raw
        if let minVal = min {
            res = B.select(B.lessThan(x, minVal), then: B.constant(0.0), else: res)
        }
        if let maxVal = max {
            res = B.select(B.greaterThanOrEqual(x, maxVal), then: B.constant(1.0), else: res)
        }
        return B.select(valid, then: res, else: B.constant(.nan))
    }

    /// Evaluates truncated CDF `F_T(x)` for an integer-supported discrete distribution.
    @inlinable
    public static func discreteTruncatedCDF<B: DistributionBackend>(
        _ x: B.Value,
        min: B.Value?,
        max: B.Value?,
        baseCDF: (B.Value) -> B.Value,
        using _: B.Type
    ) -> B.Value {
        let ceilMin = min.map { B.neg(B.floor(B.neg($0))) }
        let floorMax = max.map { B.floor($0) }
        let fa = ceilMin.map { baseCDF(B.sub($0, B.constant(1.0))) } ?? B.constant(0.0)
        let fb = floorMax.map(baseCDF) ?? B.constant(1.0)

        var valid = B.and(B.equal(x, x), B.greaterThan(fb, fa))
        if let minVal = min { valid = B.and(valid, B.isFinite(minVal)) }
        if let maxVal = max { valid = B.and(valid, B.isFinite(maxVal)) }
        if let loInt = ceilMin, let hiInt = floorMax {
            valid = B.and(valid, B.lessThanOrEqual(loInt, hiInt))
        }

        let safeSpan = B.select(B.greaterThan(fb, fa), then: B.sub(fb, fa), else: B.constant(1.0))
        let raw = B.clamp(B.div(B.sub(baseCDF(x), fa), safeSpan), min: B.constant(0.0), max: B.constant(1.0))
        var res = raw
        if let loInt = ceilMin {
            res = B.select(B.lessThan(x, loInt), then: B.constant(0.0), else: res)
        }
        if let hiInt = floorMax {
            res = B.select(B.greaterThanOrEqual(x, hiInt), then: B.constant(1.0), else: res)
        }
        return B.select(valid, then: res, else: B.constant(.nan))
    }

    /// Evaluates truncated Categorical inverse CDF / sampling by zeroing out-of-bounds category weights.
    @inlinable
    public static func categoricalTruncatedInvCDF<B: DistributionBackend>(
        u: B.Value,
        weights: [B.Value],
        values: [B.Value],
        min: B.Value?,
        max: B.Value?,
        using _: B.Type
    ) -> B.Value {
        precondition(!weights.isEmpty, "Categorical requires at least one category")
        precondition(weights.count == values.count, "Categorical weights and values must have identical count")
        var validBounds = B.equal(B.constant(0.0), B.constant(0.0))
        if let minVal = min { validBounds = B.and(validBounds, B.isFinite(minVal)) }
        if let maxVal = max { validBounds = B.and(validBounds, B.isFinite(maxVal)) }
        if let minVal = min, let maxVal = max {
            validBounds = B.and(validBounds, B.lessThanOrEqual(minVal, maxVal))
        }

        let filteredWeights: [B.Value] = zip(weights, values).map { w, v in
            var inBounds = validBounds
            if let minVal = min { inBounds = B.and(inBounds, B.greaterThanOrEqual(v, minVal)) }
            if let maxVal = max { inBounds = B.and(inBounds, B.lessThanOrEqual(v, maxVal)) }
            return B.select(inBounds, then: w, else: B.constant(0.0))
        }
        return DistributionRecipes.categoricalInvCDF(u: u, weights: filteredWeights, values: values, using: B.self)
    }

    /// Evaluates truncated Categorical CDF.
    @inlinable
    public static func categoricalTruncatedCDF<B: DistributionBackend>(
        _ x: B.Value,
        weights: [B.Value],
        values: [B.Value],
        min: B.Value?,
        max: B.Value?,
        using _: B.Type
    ) -> B.Value {
        precondition(!weights.isEmpty, "Categorical requires at least one category")
        precondition(weights.count == values.count, "Categorical weights and values must have identical count")
        var validBounds = B.equal(x, x)
        if let minVal = min { validBounds = B.and(validBounds, B.isFinite(minVal)) }
        if let maxVal = max { validBounds = B.and(validBounds, B.isFinite(maxVal)) }
        if let minVal = min, let maxVal = max {
            validBounds = B.and(validBounds, B.lessThanOrEqual(minVal, maxVal))
        }

        let filteredWeights: [B.Value] = zip(weights, values).map { w, v in
            var inBounds = validBounds
            if let minVal = min { inBounds = B.and(inBounds, B.greaterThanOrEqual(v, minVal)) }
            if let maxVal = max { inBounds = B.and(inBounds, B.lessThanOrEqual(v, maxVal)) }
            return B.select(inBounds, then: w, else: B.constant(0.0))
        }
        return DistributionRecipes.categoricalCDF(x, weights: filteredWeights, values: values, using: B.self)
    }
}
