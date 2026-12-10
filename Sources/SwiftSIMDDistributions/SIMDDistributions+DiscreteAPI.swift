// MARK: - Discrete & Copula Public SIMD API (SIMD2 / SIMD4 / SIMD8)

extension SIMDDistributions {
    // MARK: Bernoulli

    public static func bernoulli(
        probability: SIMD2<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        var b = SIMDDistributionBackend<SIMD2<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.bernoulliSample(probability: probability, using: &b)
    }

    @inline(__always)
    public static func bernoulli(
        probability: SIMD4<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        var b = SIMDDistributionBackend<SIMD4<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.bernoulliSample(probability: probability, using: &b)
    }

    @inline(__always)
    public static func bernoulli(
        probability: SIMD8<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: bernoulli(probability: probability.lowHalf, using: &rng),
            highHalf: bernoulli(probability: probability.highHalf, using: &rng)
        )
    }

    public static func bernoulliCDF(_ x: SIMD2<Double>, probability: SIMD2<Double>) -> SIMD2<Double> {
        DistributionRecipes.bernoulliCDF(
            x, probability: probability, using: SIMDDistributionBackend<SIMD2<Double>>.self)
    }

    @inline(__always)
    public static func bernoulliCDF(_ x: SIMD4<Double>, probability: SIMD4<Double>) -> SIMD4<Double> {
        DistributionRecipes.bernoulliCDF(
            x, probability: probability, using: SIMDDistributionBackend<SIMD4<Double>>.self)
    }

    @inline(__always)
    public static func bernoulliCDF(_ x: SIMD8<Double>, probability: SIMD8<Double>) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: bernoulliCDF(x.lowHalf, probability: probability.lowHalf),
            highHalf: bernoulliCDF(x.highHalf, probability: probability.highHalf)
        )
    }

    public static func bernoulliInvCDF(u: SIMD2<Double>, probability: SIMD2<Double>) -> SIMD2<Double> {
        guardUnit(
            u,
            DistributionRecipes.bernoulliInvCDF(
                u: u, probability: probability, using: SIMDDistributionBackend<SIMD2<Double>>.self)
        )
    }

    @inline(__always)
    public static func bernoulliInvCDF(u: SIMD4<Double>, probability: SIMD4<Double>) -> SIMD4<Double> {
        guardUnit(
            u,
            DistributionRecipes.bernoulliInvCDF(
                u: u, probability: probability, using: SIMDDistributionBackend<SIMD4<Double>>.self)
        )
    }

    @inline(__always)
    public static func bernoulliInvCDF(u: SIMD8<Double>, probability: SIMD8<Double>) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: bernoulliInvCDF(u: u.lowHalf, probability: probability.lowHalf),
            highHalf: bernoulliInvCDF(u: u.highHalf, probability: probability.highHalf)
        )
    }

    // MARK: Categorical

    public static func categorical(
        weights: [SIMD2<Double>], values: [SIMD2<Double>], using rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        var b = SIMDDistributionBackend<SIMD2<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.categoricalSample(weights: weights, values: values, using: &b)
    }

    @inline(__always)
    public static func categorical(
        weights: [SIMD4<Double>], values: [SIMD4<Double>], using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        var b = SIMDDistributionBackend<SIMD4<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.categoricalSample(weights: weights, values: values, using: &b)
    }

    @inline(__always)
    public static func categorical(
        weights: [SIMD8<Double>], values: [SIMD8<Double>], using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        precondition(!weights.isEmpty, "Categorical requires at least one category")
        precondition(weights.count == values.count, "Categorical weights and values must have identical count")
        var totalLo = weights[0].lowHalf
        var totalHi = weights[0].highHalf
        var validLo = (weights[0].lowHalf - weights[0].lowHalf .== .zero) .& (weights[0].lowHalf .>= 0.0)
        var validHi = (weights[0].highHalf - weights[0].highHalf .== .zero) .& (weights[0].highHalf .>= 0.0)
        for i in 1..<weights.count {
            let wl = weights[i].lowHalf
            let wh = weights[i].highHalf
            totalLo += wl
            totalHi += wh
            validLo .&= (wl - wl .== .zero) .& (wl .>= 0.0)
            validHi .&= (wh - wh .== .zero) .& (wh .>= 0.0)
        }
        validLo .&= (totalLo .> 0.0) .& (totalLo - totalLo .== .zero)
        validHi .&= (totalHi .> 0.0) .& (totalHi - totalHi .== .zero)

        let u = rng.nextUniformSIMD8()
        let targetLo = u.lowHalf * totalLo
        let targetHi = u.highHalf * totalHi
        var chosenLo = values[0].lowHalf
        var chosenHi = values[0].highHalf
        var runLo = weights[0].lowHalf
        var runHi = weights[0].highHalf
        for i in 1..<weights.count {
            chosenLo = chosenLo.replacing(with: values[i].lowHalf, where: targetLo .>= runLo)
            chosenHi = chosenHi.replacing(with: values[i].highHalf, where: targetHi .>= runHi)
            runLo += weights[i].lowHalf
            runHi += weights[i].highHalf
        }
        chosenLo = SIMD4<Double>(repeating: .nan).replacing(with: chosenLo, where: validLo)
        chosenHi = SIMD4<Double>(repeating: .nan).replacing(with: chosenHi, where: validHi)
        return SIMD8<Double>(lowHalf: chosenLo, highHalf: chosenHi)
    }

    public static func categoricalCDF(
        _ x: SIMD2<Double>, weights: [SIMD2<Double>], values: [SIMD2<Double>]
    ) -> SIMD2<Double> {
        DistributionRecipes.categoricalCDF(
            x, weights: weights, values: values, using: SIMDDistributionBackend<SIMD2<Double>>.self)
    }

    public static func categoricalCDF(
        _ x: SIMD4<Double>, weights: [SIMD4<Double>], values: [SIMD4<Double>]
    ) -> SIMD4<Double> {
        DistributionRecipes.categoricalCDF(
            x, weights: weights, values: values, using: SIMDDistributionBackend<SIMD4<Double>>.self)
    }

    public static func categoricalCDF(
        _ x: SIMD8<Double>, weights: [SIMD8<Double>], values: [SIMD8<Double>]
    ) -> SIMD8<Double> {
        DistributionRecipes.categoricalCDF(
            x, weights: weights, values: values, using: SIMDDistributionBackend<SIMD8<Double>>.self)
    }

    public static func categoricalInvCDF(
        u: SIMD2<Double>, weights: [SIMD2<Double>], values: [SIMD2<Double>]
    ) -> SIMD2<Double> {
        guardUnit(
            u,
            DistributionRecipes.categoricalInvCDF(
                u: u, weights: weights, values: values, using: SIMDDistributionBackend<SIMD2<Double>>.self))
    }

    public static func categoricalInvCDF(
        u: SIMD4<Double>, weights: [SIMD4<Double>], values: [SIMD4<Double>]
    ) -> SIMD4<Double> {
        guardUnit(
            u,
            DistributionRecipes.categoricalInvCDF(
                u: u, weights: weights, values: values, using: SIMDDistributionBackend<SIMD4<Double>>.self))
    }

    public static func categoricalInvCDF(
        u: SIMD8<Double>, weights: [SIMD8<Double>], values: [SIMD8<Double>]
    ) -> SIMD8<Double> {
        guardUnit(
            u,
            DistributionRecipes.categoricalInvCDF(
                u: u, weights: weights, values: values, using: SIMDDistributionBackend<SIMD8<Double>>.self))
    }

    // MARK: DiscreteUniform

    public static func discreteUniform(
        min: SIMD2<Double>, max: SIMD2<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        var b = SIMDDistributionBackend<SIMD2<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.discreteUniformSample(min: min, max: max, using: &b)
    }

    @inline(__always)
    public static func discreteUniform(
        min: SIMD4<Double>, max: SIMD4<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        var b = SIMDDistributionBackend<SIMD4<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.discreteUniformSample(min: min, max: max, using: &b)
    }

    @inline(__always)
    public static func discreteUniform(
        min: SIMD8<Double>, max: SIMD8<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: discreteUniform(min: min.lowHalf, max: max.lowHalf, using: &rng),
            highHalf: discreteUniform(min: min.highHalf, max: max.highHalf, using: &rng)
        )
    }

    public static func discreteUniformCDF(
        _ x: SIMD2<Double>, min: SIMD2<Double>, max: SIMD2<Double>
    ) -> SIMD2<Double> {
        DistributionRecipes.discreteUniformCDF(
            x, min: min, max: max, using: SIMDDistributionBackend<SIMD2<Double>>.self)
    }

    @inline(__always)
    public static func discreteUniformCDF(
        _ x: SIMD4<Double>, min: SIMD4<Double>, max: SIMD4<Double>
    ) -> SIMD4<Double> {
        DistributionRecipes.discreteUniformCDF(
            x, min: min, max: max, using: SIMDDistributionBackend<SIMD4<Double>>.self)
    }

    @inline(__always)
    public static func discreteUniformCDF(
        _ x: SIMD8<Double>, min: SIMD8<Double>, max: SIMD8<Double>
    ) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: discreteUniformCDF(x.lowHalf, min: min.lowHalf, max: max.lowHalf),
            highHalf: discreteUniformCDF(x.highHalf, min: min.highHalf, max: max.highHalf)
        )
    }

    public static func discreteUniformInvCDF(
        u: SIMD2<Double>, min: SIMD2<Double>, max: SIMD2<Double>
    ) -> SIMD2<Double> {
        guardUnit(
            u,
            DistributionRecipes.discreteUniformInvCDF(
                u: u, min: min, max: max, using: SIMDDistributionBackend<SIMD2<Double>>.self))
    }

    @inline(__always)
    public static func discreteUniformInvCDF(
        u: SIMD4<Double>, min: SIMD4<Double>, max: SIMD4<Double>
    ) -> SIMD4<Double> {
        guardUnit(
            u,
            DistributionRecipes.discreteUniformInvCDF(
                u: u, min: min, max: max, using: SIMDDistributionBackend<SIMD4<Double>>.self))
    }

    @inline(__always)
    public static func discreteUniformInvCDF(
        u: SIMD8<Double>, min: SIMD8<Double>, max: SIMD8<Double>
    ) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: discreteUniformInvCDF(u: u.lowHalf, min: min.lowHalf, max: max.lowHalf),
            highHalf: discreteUniformInvCDF(u: u.highHalf, min: min.highHalf, max: max.highHalf)
        )
    }

    // MARK: Geometric

    public static func geometric(
        probability: SIMD2<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        var b = SIMDDistributionBackend<SIMD2<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.geometricSample(probability: probability, using: &b)
    }

    @inline(__always)
    public static func geometric(
        probability: SIMD4<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        var b = SIMDDistributionBackend<SIMD4<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.geometricSample(probability: probability, using: &b)
    }

    @inline(__always)
    public static func geometric(
        probability: SIMD8<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: geometric(probability: probability.lowHalf, using: &rng),
            highHalf: geometric(probability: probability.highHalf, using: &rng)
        )
    }

    public static func geometricCDF(_ x: SIMD2<Double>, probability: SIMD2<Double>) -> SIMD2<Double> {
        DistributionRecipes.geometricCDF(
            x, probability: probability, using: SIMDDistributionBackend<SIMD2<Double>>.self)
    }

    @inline(__always)
    public static func geometricCDF(_ x: SIMD4<Double>, probability: SIMD4<Double>) -> SIMD4<Double> {
        DistributionRecipes.geometricCDF(
            x, probability: probability, using: SIMDDistributionBackend<SIMD4<Double>>.self)
    }

    @inline(__always)
    public static func geometricCDF(_ x: SIMD8<Double>, probability: SIMD8<Double>) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: geometricCDF(x.lowHalf, probability: probability.lowHalf),
            highHalf: geometricCDF(x.highHalf, probability: probability.highHalf)
        )
    }

    public static func geometricInvCDF(u: SIMD2<Double>, probability: SIMD2<Double>) -> SIMD2<Double> {
        guardUnit(
            u,
            DistributionRecipes.geometricInvCDF(
                u: u, probability: probability, using: SIMDDistributionBackend<SIMD2<Double>>.self)
        )
    }

    @inline(__always)
    public static func geometricInvCDF(u: SIMD4<Double>, probability: SIMD4<Double>) -> SIMD4<Double> {
        guardUnit(
            u,
            DistributionRecipes.geometricInvCDF(
                u: u, probability: probability, using: SIMDDistributionBackend<SIMD4<Double>>.self)
        )
    }

    @inline(__always)
    public static func geometricInvCDF(u: SIMD8<Double>, probability: SIMD8<Double>) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: geometricInvCDF(u: u.lowHalf, probability: probability.lowHalf),
            highHalf: geometricInvCDF(u: u.highHalf, probability: probability.highHalf)
        )
    }

    // MARK: Poisson CDF

    public static func poissonCDF(_ x: SIMD2<Double>, rate: SIMD2<Double>) -> SIMD2<Double> {
        DistributionRecipes.poissonCDF(x, rate: rate, using: SIMDDistributionBackend<SIMD2<Double>>.self)
    }

    @inline(__always)
    public static func poissonCDF(_ x: SIMD4<Double>, rate: SIMD4<Double>) -> SIMD4<Double> {
        DistributionRecipes.poissonCDF(x, rate: rate, using: SIMDDistributionBackend<SIMD4<Double>>.self)
    }

    @inline(__always)
    public static func poissonCDF(_ x: SIMD8<Double>, rate: SIMD8<Double>) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: poissonCDF(x.lowHalf, rate: rate.lowHalf),
            highHalf: poissonCDF(x.highHalf, rate: rate.highHalf)
        )
    }

    // MARK: NegativeBinomial

    public static func negativeBinomial(
        successes: SIMD2<Double>, probability: SIMD2<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        var b = SIMDDistributionBackend<SIMD2<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.negativeBinomialSample(successes: successes, probability: probability, using: &b)
    }

    @inline(__always)
    public static func negativeBinomial(
        successes: SIMD4<Double>, probability: SIMD4<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        var b = SIMDDistributionBackend<SIMD4<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.negativeBinomialSample(successes: successes, probability: probability, using: &b)
    }

    @inline(__always)
    public static func negativeBinomial(
        successes: SIMD8<Double>, probability: SIMD8<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: negativeBinomial(
                successes: successes.lowHalf, probability: probability.lowHalf, using: &rng),
            highHalf: negativeBinomial(
                successes: successes.highHalf, probability: probability.highHalf, using: &rng)
        )
    }

    public static func negativeBinomialCDF(
        _ x: SIMD2<Double>, successes: SIMD2<Double>, probability: SIMD2<Double>
    ) -> SIMD2<Double> {
        DistributionRecipes.negativeBinomialCDF(
            x, successes: successes, probability: probability, using: SIMDDistributionBackend<SIMD2<Double>>.self)
    }

    @inline(__always)
    public static func negativeBinomialCDF(
        _ x: SIMD4<Double>, successes: SIMD4<Double>, probability: SIMD4<Double>
    ) -> SIMD4<Double> {
        DistributionRecipes.negativeBinomialCDF(
            x, successes: successes, probability: probability, using: SIMDDistributionBackend<SIMD4<Double>>.self)
    }

    @inline(__always)
    public static func negativeBinomialCDF(
        _ x: SIMD8<Double>, successes: SIMD8<Double>, probability: SIMD8<Double>
    ) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: negativeBinomialCDF(
                x.lowHalf, successes: successes.lowHalf, probability: probability.lowHalf),
            highHalf: negativeBinomialCDF(
                x.highHalf, successes: successes.highHalf, probability: probability.highHalf)
        )
    }

    // MARK: Binomial CDF

    public static func binomialCDF(
        _ x: SIMD2<Double>, trials: SIMD2<Double>, probability: SIMD2<Double>
    ) -> SIMD2<Double> {
        DistributionRecipes.binomialCDF(
            x, trials: trials, probability: probability, using: SIMDDistributionBackend<SIMD2<Double>>.self)
    }

    @inline(__always)
    public static func binomialCDF(
        _ x: SIMD4<Double>, trials: SIMD4<Double>, probability: SIMD4<Double>
    ) -> SIMD4<Double> {
        DistributionRecipes.binomialCDF(
            x, trials: trials, probability: probability, using: SIMDDistributionBackend<SIMD4<Double>>.self)
    }

    @inline(__always)
    public static func binomialCDF(
        _ x: SIMD8<Double>, trials: SIMD8<Double>, probability: SIMD8<Double>
    ) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: binomialCDF(x.lowHalf, trials: trials.lowHalf, probability: probability.lowHalf),
            highHalf: binomialCDF(x.highHalf, trials: trials.highHalf, probability: probability.highHalf)
        )
    }

    // MARK: Copulas (SIMD2 / SIMD4 / SIMD8)

    public static func correlatedUniforms2(
        choleskyRows: [[Double]],
        copula: CopulaSpec = .gaussian,
        using rng: inout DualXoshiro256StarStar
    ) -> [SIMD2<Double>] {
        var b = SIMDDistributionBackend<SIMD2<Double>>(rng: rng)
        defer { rng = b.rng }
        return CopulaRecipes.correlatedUniforms(choleskyRows: choleskyRows, copula: copula, using: &b)
    }

    public static func correlatedUniforms4(
        choleskyRows: [[Double]],
        copula: CopulaSpec = .gaussian,
        using rng: inout DualXoshiro256StarStar
    ) -> [SIMD4<Double>] {
        var b = SIMDDistributionBackend<SIMD4<Double>>(rng: rng)
        defer { rng = b.rng }
        return CopulaRecipes.correlatedUniforms(choleskyRows: choleskyRows, copula: copula, using: &b)
    }

    public static func correlatedUniforms8(
        choleskyRows: [[Double]],
        copula: CopulaSpec = .gaussian,
        using rng: inout DualXoshiro256StarStar
    ) -> [SIMD8<Double>] {
        var b = SIMDDistributionBackend<SIMD8<Double>>(rng: rng)
        defer { rng = b.rng }
        return CopulaRecipes.correlatedUniforms(choleskyRows: choleskyRows, copula: copula, using: &b)
    }
}
