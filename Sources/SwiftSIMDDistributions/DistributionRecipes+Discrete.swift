// MARK: - Discrete Distribution Recipes (Transparent Tagless-Final)

extension DistributionRecipes {
    // MARK: - Bernoulli(probability)

    @inline(__always) @inlinable
    public static func bernoulliSample<B: DistributionBackend>(
        probability: B.Value,
        using backend: inout B
    ) -> B.Value {
        let pConst = B.constantValue(of: probability)
        if let pVal = pConst {
            precondition(pVal.isFinite && pVal >= 0.0 && pVal <= 1.0, "Bernoulli requires finite probability in 0...1")
            if pVal == 0.0 { return B.constant(0.0) }
            if pVal == 1.0 { return B.constant(1.0) }
            let u = backend.drawUniform01()
            return B.select(B.lessThan(u, probability), then: B.constant(1.0), else: B.constant(0.0))
        }
        let u = backend.drawUniform01()
        let valid = B.and(
            B.greaterThanOrEqual(probability, B.constant(0.0)), B.lessThanOrEqual(probability, B.constant(1.0)))
        let sampled = B.select(B.lessThan(u, probability), then: B.constant(1.0), else: B.constant(0.0))
        return B.select(valid, then: sampled, else: B.constant(.nan))
    }

    @inline(__always) @inlinable
    public static func bernoulliCDF<B: DistributionBackend>(
        _ x: B.Value,
        probability: B.Value,
        using _: B.Type
    ) -> B.Value {
        let valid = B.and(
            B.and(B.greaterThanOrEqual(probability, B.constant(0.0)), B.lessThanOrEqual(probability, B.constant(1.0))),
            B.equal(x, x)
        )
        let mid = B.select(
            B.lessThan(x, B.constant(1.0)), then: B.sub(B.constant(1.0), probability), else: B.constant(1.0))
        let res = B.select(B.lessThan(x, B.constant(0.0)), then: B.constant(0.0), else: mid)
        return B.select(valid, then: res, else: B.constant(.nan))
    }

    /// Monotonically increasing inverse CDF: returns 1 when `u >= 1 - p` (and `p > 0`), else 0.
    @inline(__always) @inlinable
    public static func bernoulliInvCDF<B: DistributionBackend>(
        u: B.Value,
        probability: B.Value,
        using _: B.Type
    ) -> B.Value {
        let safeU = clampClosedUnit(u, using: B.self)
        if let pVal = B.constantValue(of: probability) {
            precondition(pVal.isFinite && pVal >= 0.0 && pVal <= 1.0, "Bernoulli requires finite probability in 0...1")
            if pVal == 0.0 { return B.constant(0.0) }
            if pVal == 1.0 { return B.constant(1.0) }
            let threshold = B.sub(B.constant(1.0), probability)
            return B.select(B.greaterThanOrEqual(safeU, threshold), then: B.constant(1.0), else: B.constant(0.0))
        }
        let valid = B.and(
            B.greaterThanOrEqual(probability, B.constant(0.0)), B.lessThanOrEqual(probability, B.constant(1.0)))
        let threshold = B.sub(B.constant(1.0), probability)
        let sampled = B.select(
            B.and(B.greaterThan(probability, B.constant(0.0)), B.greaterThanOrEqual(safeU, threshold)),
            then: B.constant(1.0),
            else: B.constant(0.0)
        )
        return B.select(
            valid, then: B.select(B.equal(probability, B.constant(1.0)), then: B.constant(1.0), else: sampled),
            else: B.constant(.nan))
    }

    // MARK: - Categorical(weights, values)

    @inline(__always) @inlinable
    public static func categoricalSample<B: DistributionBackend>(
        weights: [B.Value],
        values: [B.Value],
        using backend: inout B
    ) -> B.Value {
        categoricalFromUniform(
            weights: weights, values: values, drawUniform: { backend.drawUniform01() }, using: B.self)
    }

    @inline(__always) @inlinable
    static func categoricalFromUniform<B: DistributionBackend>(
        weights: [B.Value],
        values: [B.Value],
        drawUniform: () -> B.Value,
        using _: B.Type
    ) -> B.Value {
        precondition(!weights.isEmpty, "Categorical requires at least one category")
        precondition(weights.count == values.count, "Categorical weights and values must have identical count")
        for w in weights {
            if let wVal = B.constantValue(of: w) {
                precondition(wVal.isFinite && wVal >= 0.0, "Categorical weights must be finite and >= 0")
            }
        }
        if weights.count == 1 {
            if let wVal = B.constantValue(of: weights[0]) {
                precondition(wVal > 0.0, "Categorical requires positive total weight")
                return values[0]
            }
            return B.select(isFinitePositive(weights[0], using: B.self), then: values[0], else: B.constant(.nan))
        }

        var total = weights[0]
        for w in weights.dropFirst() { total = B.add(total, w) }
        let totalConst = B.constantValue(of: total)
        if let totalVal = totalConst {
            precondition(totalVal.isFinite && totalVal > 0.0, "Categorical requires finite total weight > 0")
        }

        let u = drawUniform()
        let target = B.mul(u, total)
        var cdfs: [B.Value] = []
        cdfs.reserveCapacity(weights.count)
        var running = weights[0]
        cdfs.append(running)
        for w in weights.dropFirst() {
            running = B.add(running, w)
            cdfs.append(running)
        }

        func selectCategory(_ lo: Int, _ hi: Int) -> B.Value {
            if lo == hi { return values[lo] }
            let mid = (lo + hi) / 2
            return B.select(
                B.lessThan(target, cdfs[mid]),
                then: selectCategory(lo, mid),
                else: selectCategory(mid + 1, hi)
            )
        }

        let chosen = selectCategory(0, values.count - 1)
        if totalConst != nil { return chosen }

        var valid = isFinitePositive(total, using: B.self)
        for w in weights where B.constantValue(of: w) == nil {
            valid = B.and(valid, isFiniteNonNegative(w, using: B.self))
        }
        return B.select(valid, then: chosen, else: B.constant(.nan))
    }

    @inline(__always) @inlinable
    public static func categoricalCDF<B: DistributionBackend>(
        _ x: B.Value,
        weights: [B.Value],
        values: [B.Value],
        using _: B.Type
    ) -> B.Value {
        precondition(!weights.isEmpty, "Categorical requires at least one category")
        precondition(weights.count == values.count, "Categorical weights and values must have identical count")
        var total = weights[0]
        for w in weights.dropFirst() { total = B.add(total, w) }
        var valid = B.and(isFinitePositive(total, using: B.self), B.equal(x, x))
        for w in weights { valid = B.and(valid, isFiniteNonNegative(w, using: B.self)) }

        var acc = B.constant(0.0)
        for idx in weights.indices {
            let leMask = B.lessThanOrEqual(values[idx], x)
            acc = B.add(acc, B.select(leMask, then: weights[idx], else: B.constant(0.0)))
        }
        let cdfVal = clampClosedUnit(B.div(acc, total), using: B.self)
        return B.select(valid, then: cdfVal, else: B.constant(.nan))
    }

    @inline(__always) @inlinable
    public static func categoricalInvCDF<B: DistributionBackend>(
        u: B.Value,
        weights: [B.Value],
        values: [B.Value],
        using _: B.Type
    ) -> B.Value {
        let safeU = clampOpenUnit(u, using: B.self)
        return categoricalFromUniform(weights: weights, values: values, drawUniform: { safeU }, using: B.self)
    }

    // MARK: - DiscreteUniform(min, max)

    @inline(__always) @inlinable
    public static func discreteUniformSample<B: DistributionBackend>(
        min: B.Value,
        max: B.Value,
        using backend: inout B
    ) -> B.Value {
        discreteUniformFromUniform(
            min: min, max: max, drawUniform: { backend.drawUniform01() }, using: B.self)
    }

    @inline(__always) @inlinable
    static func discreteUniformFromUniform<B: DistributionBackend>(
        min: B.Value,
        max: B.Value,
        drawUniform: () -> B.Value,
        using _: B.Type
    ) -> B.Value {
        let minConst = B.constantValue(of: min)
        let maxConst = B.constantValue(of: max)
        if let lo = minConst {
            precondition(lo.isFinite && lo.rounded() == lo, "DiscreteUniform requires finite integer min")
        }
        if let hi = maxConst {
            precondition(hi.isFinite && hi.rounded() == hi, "DiscreteUniform requires finite integer max")
        }
        if let lo = minConst, let hi = maxConst {
            precondition(lo <= hi, "DiscreteUniform requires min <= max")
            if lo == hi { return min }
            let u = drawUniform()
            let span = B.add(B.sub(max, min), B.constant(1.0))
            return B.min(B.add(min, B.floor(B.mul(u, span))), max)
        }
        let u = drawUniform()
        var valid = B.and(B.and(B.isFinite(min), B.isFinite(max)), B.lessThanOrEqual(min, max))
        if minConst == nil { valid = B.and(valid, B.equal(B.floor(min), min)) }
        if maxConst == nil { valid = B.and(valid, B.equal(B.floor(max), max)) }
        let span = B.add(B.sub(max, min), B.constant(1.0))
        let sampled = B.min(B.add(min, B.floor(B.mul(u, span))), max)
        return B.select(valid, then: sampled, else: B.constant(.nan))
    }

    @inline(__always) @inlinable
    public static func discreteUniformCDF<B: DistributionBackend>(
        _ x: B.Value,
        min: B.Value,
        max: B.Value,
        using _: B.Type
    ) -> B.Value {
        let valid = B.and(
            B.and(B.and(B.isFinite(min), B.isFinite(max)), B.lessThanOrEqual(min, max)),
            B.and(
                B.and(B.equal(B.floor(min), min), B.equal(B.floor(max), max)),
                B.equal(x, x)
            )
        )
        let span = B.add(B.sub(max, min), B.constant(1.0))
        let count = B.add(B.sub(B.floor(x), min), B.constant(1.0))
        let mid = clampClosedUnit(B.div(count, span), using: B.self)
        let res = B.select(
            B.lessThan(x, min),
            then: B.constant(0.0),
            else: B.select(B.greaterThanOrEqual(x, max), then: B.constant(1.0), else: mid)
        )
        return B.select(valid, then: res, else: B.constant(.nan))
    }

    @inline(__always) @inlinable
    public static func discreteUniformInvCDF<B: DistributionBackend>(
        u: B.Value,
        min: B.Value,
        max: B.Value,
        using _: B.Type
    ) -> B.Value {
        let safeU = clampOpenUnit(u, using: B.self)
        return discreteUniformFromUniform(min: min, max: max, drawUniform: { safeU }, using: B.self)
    }

    // MARK: - Geometric(probability)

    @inline(__always) @inlinable
    public static func geometricSample<B: DistributionBackend>(
        probability: B.Value,
        using backend: inout B
    ) -> B.Value {
        geometricFromUniform(
            probability: probability, drawUniform: { backend.drawUniform01() }, using: B.self)
    }

    @inline(__always) @inlinable
    static func geometricFromUniform<B: DistributionBackend>(
        probability: B.Value,
        drawUniform: () -> B.Value,
        using _: B.Type
    ) -> B.Value {
        if let pVal = B.constantValue(of: probability) {
            precondition(pVal.isFinite && pVal > 0.0 && pVal <= 1.0, "Geometric requires finite probability in (0, 1]")
            if pVal == 1.0 { return B.constant(0.0) }
            let u = clampOpenUnit(drawUniform(), using: B.self)
            return B.floor(B.div(B.log(B.sub(B.constant(1.0), u)), B.log(B.sub(B.constant(1.0), probability))))
        }
        let u = clampOpenUnit(drawUniform(), using: B.self)
        let valid = B.and(B.greaterThan(probability, B.constant(0.0)), B.lessThanOrEqual(probability, B.constant(1.0)))
        let safeP = B.select(
            B.and(valid, B.lessThan(probability, B.constant(1.0))),
            then: probability,
            else: B.constant(0.5)
        )
        let sampled = B.floor(B.div(B.log(B.sub(B.constant(1.0), u)), B.log(B.sub(B.constant(1.0), safeP))))
        return B.select(
            valid,
            then: B.select(B.equal(probability, B.constant(1.0)), then: B.constant(0.0), else: sampled),
            else: B.constant(.nan)
        )
    }

    @inline(__always) @inlinable
    public static func geometricCDF<B: DistributionBackend>(
        _ x: B.Value,
        probability: B.Value,
        using _: B.Type
    ) -> B.Value {
        let valid = B.and(
            B.and(B.greaterThan(probability, B.constant(0.0)), B.lessThanOrEqual(probability, B.constant(1.0))),
            B.equal(x, x)
        )
        let nonNeg = B.greaterThanOrEqual(x, B.constant(0.0))
        let k = B.select(nonNeg, then: B.floor(x), else: B.constant(0.0))
        let safeP = B.select(B.lessThan(probability, B.constant(1.0)), then: probability, else: B.constant(0.5))
        let cont = B.sub(
            B.constant(1.0),
            B.exp(B.mul(B.add(k, B.constant(1.0)), B.log(B.sub(B.constant(1.0), safeP))))
        )
        let posRes = B.select(B.equal(probability, B.constant(1.0)), then: B.constant(1.0), else: cont)
        return B.select(valid, then: B.select(nonNeg, then: posRes, else: B.constant(0.0)), else: B.constant(.nan))
    }

    @inline(__always) @inlinable
    public static func geometricInvCDF<B: DistributionBackend>(
        u: B.Value,
        probability: B.Value,
        using _: B.Type
    ) -> B.Value {
        let safeU = clampOpenUnit(u, using: B.self)
        return geometricFromUniform(probability: probability, drawUniform: { safeU }, using: B.self)
    }

    // MARK: - Poisson(rate)

    @inline(__always) @inlinable
    public static func poissonSample<B: DistributionBackend>(
        rate: B.Value,
        using backend: inout B
    ) -> B.Value {
        if let rVal = B.constantValue(of: rate) {
            precondition(rVal.isFinite && rVal >= 0.0, "Poisson requires finite rate >= 0")
            if rVal == 0.0 { return B.constant(0.0) }
            return backend.drawPoisson(rate: rate)
        }
        let valid = isFiniteNonNegative(rate, using: B.self)
        let safeRate = B.select(valid, then: rate, else: B.constant(0.0))
        let sampled = backend.drawPoisson(rate: safeRate)
        return B.select(valid, then: sampled, else: B.constant(.nan))
    }

    @inline(__always) @inlinable
    public static func poissonCDF<B: DistributionBackend>(
        _ x: B.Value,
        rate: B.Value,
        using _: B.Type
    ) -> B.Value {
        let valid = B.and(isFiniteNonNegative(rate, using: B.self), B.equal(x, x))
        let nonNeg = B.greaterThanOrEqual(x, B.constant(0.0))
        let k = B.select(nonNeg, then: B.floor(x), else: B.constant(0.0))
        let safeRate = B.select(valid, then: rate, else: B.constant(1.0))
        let q = B.sub(B.constant(1.0), B.regularizedLowerGamma(x: safeRate, shape: B.add(k, B.constant(1.0))))
        let posRes = B.select(B.equal(rate, B.constant(0.0)), then: B.constant(1.0), else: q)
        return B.select(valid, then: B.select(nonNeg, then: posRes, else: B.constant(0.0)), else: B.constant(.nan))
    }

    @inline(__always) @inlinable
    public static func poissonInvCDF<B: DistributionBackend>(
        u: B.Value,
        rate: B.Value,
        using _: B.Type
    ) -> B.Value {
        let safeU = clampOpenUnit(u, using: B.self)
        if let rVal = B.constantValue(of: rate) {
            precondition(rVal.isFinite && rVal >= 0.0, "Poisson requires finite rate >= 0")
            if rVal == 0.0 { return B.constant(0.0) }
            return B.poissonInvCDF(u: safeU, rate: rate)
        }
        let valid = isFiniteNonNegative(rate, using: B.self)
        let safeRate = B.select(valid, then: rate, else: B.constant(0.0))
        return B.select(valid, then: B.poissonInvCDF(u: safeU, rate: safeRate), else: B.constant(.nan))
    }

    // MARK: - NegativeBinomial(successes, probability)

    @inline(__always) @inlinable
    public static func negativeBinomialSample<B: DistributionBackend>(
        successes: B.Value,
        probability: B.Value,
        using backend: inout B
    ) -> B.Value {
        let rConst = B.constantValue(of: successes)
        let pConst = B.constantValue(of: probability)
        if let rVal = rConst {
            precondition(rVal.isFinite && rVal > 0.0, "NegativeBinomial requires finite successes > 0")
        }
        if let pVal = pConst {
            precondition(
                pVal.isFinite && pVal > 0.0 && pVal <= 1.0, "NegativeBinomial requires finite probability in (0, 1]")
            if pVal == 1.0 {
                if rConst != nil { return B.constant(0.0) }
                return B.select(
                    isFinitePositive(successes, using: B.self), then: B.constant(0.0), else: B.constant(.nan))
            }
        }
        let valid = B.and(
            isFinitePositive(successes, using: B.self),
            B.and(B.greaterThan(probability, B.constant(0.0)), B.lessThanOrEqual(probability, B.constant(1.0)))
        )
        let safeR = rConst != nil ? successes : B.select(valid, then: successes, else: B.constant(1.0))
        let g = backend.drawStandardGamma(shape: safeR)
        let safeScale = B.select(
            valid, then: B.div(B.sub(B.constant(1.0), probability), probability), else: B.constant(0.0))
        let pois = backend.drawPoisson(rate: B.mul(g, safeScale))
        if rConst != nil, pConst != nil { return pois }
        return B.select(valid, then: pois, else: B.constant(.nan))
    }

    @inline(__always) @inlinable
    public static func negativeBinomialCDF<B: DistributionBackend>(
        _ x: B.Value,
        successes: B.Value,
        probability: B.Value,
        using _: B.Type
    ) -> B.Value {
        let valid = B.and(
            B.and(isFinitePositive(successes, using: B.self), B.equal(x, x)),
            B.and(B.greaterThan(probability, B.constant(0.0)), B.lessThanOrEqual(probability, B.constant(1.0)))
        )
        let nonNeg = B.greaterThanOrEqual(x, B.constant(0.0))
        let k = B.select(nonNeg, then: B.floor(x), else: B.constant(0.0))
        let safeR = B.select(valid, then: successes, else: B.constant(1.0))
        let safeP = B.select(valid, then: probability, else: B.constant(0.5))
        let betaCDF = B.regularizedIncompleteBeta(x: safeP, alpha: safeR, beta: B.add(k, B.constant(1.0)))
        let posRes = B.select(B.equal(probability, B.constant(1.0)), then: B.constant(1.0), else: betaCDF)
        return B.select(valid, then: B.select(nonNeg, then: posRes, else: B.constant(0.0)), else: B.constant(.nan))
    }

    @inline(__always) @inlinable
    public static func negativeBinomialInvCDF<B: DistributionBackend>(
        u: B.Value,
        successes: B.Value,
        probability: B.Value,
        using _: B.Type
    ) -> B.Value {
        let safeU = clampOpenUnit(u, using: B.self)
        let rConst = B.constantValue(of: successes)
        let pConst = B.constantValue(of: probability)
        if let rVal = rConst {
            precondition(rVal.isFinite && rVal > 0.0, "NegativeBinomial requires finite successes > 0")
        }
        if let pVal = pConst {
            precondition(
                pVal.isFinite && pVal > 0.0 && pVal <= 1.0, "NegativeBinomial requires finite probability in (0, 1]")
            if pVal == 1.0 {
                if rConst != nil { return B.constant(0.0) }
                return B.select(
                    isFinitePositive(successes, using: B.self), then: B.constant(0.0), else: B.constant(.nan))
            }
        }
        let valid = B.and(
            isFinitePositive(successes, using: B.self),
            B.and(B.greaterThan(probability, B.constant(0.0)), B.lessThanOrEqual(probability, B.constant(1.0)))
        )
        let safeR = rConst != nil ? successes : B.select(valid, then: successes, else: B.constant(1.0))
        let safeP = pConst != nil ? probability : B.select(valid, then: probability, else: B.constant(0.5))
        let sampled = B.negBinomialInvCDF(u: safeU, successes: safeR, probability: safeP)
        if rConst != nil, pConst != nil { return sampled }
        return B.select(valid, then: sampled, else: B.constant(.nan))
    }

    // MARK: - Binomial(trials, probability)

    @inline(__always) @inlinable
    public static func binomialSample<B: DistributionBackend>(
        trials: B.Value,
        probability: B.Value,
        using backend: inout B
    ) -> B.Value {
        let nConst = B.constantValue(of: trials)
        let pConst = B.constantValue(of: probability)
        if let nVal = nConst {
            precondition(
                nVal.isFinite && nVal >= 0.0 && nVal.rounded() == nVal, "Binomial requires finite integer trials >= 0")
        }
        if let pVal = pConst {
            precondition(pVal.isFinite && pVal >= 0.0 && pVal <= 1.0, "Binomial requires finite probability in 0...1")
        }
        if let nVal = nConst, let pVal = pConst {
            if nVal == 0.0 || pVal == 0.0 { return B.constant(0.0) }
            if pVal == 1.0 { return trials }
            return backend.drawBinomial(trials: trials, probability: probability)
        }
        var valid = B.and(
            isFiniteNonNegative(trials, using: B.self),
            B.and(B.greaterThanOrEqual(probability, B.constant(0.0)), B.lessThanOrEqual(probability, B.constant(1.0)))
        )
        if nConst == nil { valid = B.and(valid, B.equal(B.floor(trials), trials)) }
        let safeN = nConst != nil ? trials : B.select(valid, then: trials, else: B.constant(0.0))
        let safeP = pConst != nil ? probability : B.select(valid, then: probability, else: B.constant(0.0))
        let sampled = backend.drawBinomial(trials: safeN, probability: safeP)
        return B.select(valid, then: sampled, else: B.constant(.nan))
    }

    @inline(__always) @inlinable
    public static func binomialCDF<B: DistributionBackend>(
        _ x: B.Value,
        trials: B.Value,
        probability: B.Value,
        using _: B.Type
    ) -> B.Value {
        let valid = B.and(
            B.and(
                B.and(isFiniteNonNegative(trials, using: B.self), B.equal(B.floor(trials), trials)),
                B.and(
                    B.greaterThanOrEqual(probability, B.constant(0.0)), B.lessThanOrEqual(probability, B.constant(1.0)))
            ),
            B.equal(x, x)
        )
        let k = B.floor(x)
        let safeN = B.select(valid, then: trials, else: B.constant(1.0))
        let safeP = B.select(valid, then: probability, else: B.constant(0.5))
        let safeK = B.clamp(k, min: B.constant(0.0), max: B.max(B.sub(safeN, B.constant(1.0)), B.constant(0.0)))
        let betaCDF = B.regularizedIncompleteBeta(
            x: B.sub(B.constant(1.0), safeP),
            alpha: B.max(B.sub(safeN, safeK), B.constant(1.0)),
            beta: B.add(safeK, B.constant(1.0))
        )
        let res = B.select(
            B.lessThan(x, B.constant(0.0)),
            then: B.constant(0.0),
            else: B.select(B.greaterThanOrEqual(k, safeN), then: B.constant(1.0), else: betaCDF)
        )
        return B.select(valid, then: res, else: B.constant(.nan))
    }

    @inline(__always) @inlinable
    public static func binomialInvCDF<B: DistributionBackend>(
        u: B.Value,
        trials: B.Value,
        probability: B.Value,
        using _: B.Type
    ) -> B.Value {
        let safeU = clampClosedUnit(u, using: B.self)
        let nConst = B.constantValue(of: trials)
        let pConst = B.constantValue(of: probability)
        if let nVal = nConst {
            precondition(
                nVal.isFinite && nVal >= 0.0 && nVal.rounded() == nVal, "Binomial requires finite integer trials >= 0")
        }
        if let pVal = pConst {
            precondition(pVal.isFinite && pVal >= 0.0 && pVal <= 1.0, "Binomial requires finite probability in 0...1")
        }
        if let nVal = nConst, let pVal = pConst {
            if nVal == 0.0 || pVal == 0.0 { return B.constant(0.0) }
            if pVal == 1.0 { return trials }
            return B.binomialInvCDF(u: safeU, trials: trials, probability: probability)
        }
        var valid = B.and(
            isFiniteNonNegative(trials, using: B.self),
            B.and(B.greaterThanOrEqual(probability, B.constant(0.0)), B.lessThanOrEqual(probability, B.constant(1.0)))
        )
        if nConst == nil { valid = B.and(valid, B.equal(B.floor(trials), trials)) }
        let safeN = nConst != nil ? trials : B.select(valid, then: trials, else: B.constant(0.0))
        let safeP = pConst != nil ? probability : B.select(valid, then: probability, else: B.constant(0.0))
        let sampled = B.binomialInvCDF(u: safeU, trials: safeN, probability: safeP)
        return B.select(valid, then: sampled, else: B.constant(.nan))
    }
}
