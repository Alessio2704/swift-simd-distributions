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

    public static func bernoulli(
        probability: SIMD4<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        var b = SIMDDistributionBackend<SIMD4<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.bernoulliSample(probability: probability, using: &b)
    }

    public static func bernoulli(
        probability: SIMD8<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        var b = SIMDDistributionBackend<SIMD8<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.bernoulliSample(probability: probability, using: &b)
    }

    public static func bernoulliCDF(_ x: SIMD2<Double>, probability: SIMD2<Double>) -> SIMD2<Double> {
        DistributionRecipes.bernoulliCDF(
            x, probability: probability, using: SIMDDistributionBackend<SIMD2<Double>>.self)
    }

    public static func bernoulliCDF(_ x: SIMD4<Double>, probability: SIMD4<Double>) -> SIMD4<Double> {
        DistributionRecipes.bernoulliCDF(
            x, probability: probability, using: SIMDDistributionBackend<SIMD4<Double>>.self)
    }

    public static func bernoulliCDF(_ x: SIMD8<Double>, probability: SIMD8<Double>) -> SIMD8<Double> {
        DistributionRecipes.bernoulliCDF(
            x, probability: probability, using: SIMDDistributionBackend<SIMD8<Double>>.self)
    }

    public static func bernoulliInvCDF(u: SIMD2<Double>, probability: SIMD2<Double>) -> SIMD2<Double> {
        guardUnit(
            u,
            DistributionRecipes.bernoulliInvCDF(
                u: u, probability: probability, using: SIMDDistributionBackend<SIMD2<Double>>.self)
        )
    }

    public static func bernoulliInvCDF(u: SIMD4<Double>, probability: SIMD4<Double>) -> SIMD4<Double> {
        guardUnit(
            u,
            DistributionRecipes.bernoulliInvCDF(
                u: u, probability: probability, using: SIMDDistributionBackend<SIMD4<Double>>.self)
        )
    }

    public static func bernoulliInvCDF(u: SIMD8<Double>, probability: SIMD8<Double>) -> SIMD8<Double> {
        guardUnit(
            u,
            DistributionRecipes.bernoulliInvCDF(
                u: u, probability: probability, using: SIMDDistributionBackend<SIMD8<Double>>.self)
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

    public static func categorical(
        weights: [SIMD4<Double>], values: [SIMD4<Double>], using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        var b = SIMDDistributionBackend<SIMD4<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.categoricalSample(weights: weights, values: values, using: &b)
    }

    public static func categorical(
        weights: [SIMD8<Double>], values: [SIMD8<Double>], using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        var b = SIMDDistributionBackend<SIMD8<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.categoricalSample(weights: weights, values: values, using: &b)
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

    public static func discreteUniform(
        min: SIMD4<Double>, max: SIMD4<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        var b = SIMDDistributionBackend<SIMD4<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.discreteUniformSample(min: min, max: max, using: &b)
    }

    public static func discreteUniform(
        min: SIMD8<Double>, max: SIMD8<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        var b = SIMDDistributionBackend<SIMD8<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.discreteUniformSample(min: min, max: max, using: &b)
    }

    public static func discreteUniformCDF(
        _ x: SIMD2<Double>, min: SIMD2<Double>, max: SIMD2<Double>
    ) -> SIMD2<Double> {
        DistributionRecipes.discreteUniformCDF(
            x, min: min, max: max, using: SIMDDistributionBackend<SIMD2<Double>>.self)
    }

    public static func discreteUniformCDF(
        _ x: SIMD4<Double>, min: SIMD4<Double>, max: SIMD4<Double>
    ) -> SIMD4<Double> {
        DistributionRecipes.discreteUniformCDF(
            x, min: min, max: max, using: SIMDDistributionBackend<SIMD4<Double>>.self)
    }

    public static func discreteUniformCDF(
        _ x: SIMD8<Double>, min: SIMD8<Double>, max: SIMD8<Double>
    ) -> SIMD8<Double> {
        DistributionRecipes.discreteUniformCDF(
            x, min: min, max: max, using: SIMDDistributionBackend<SIMD8<Double>>.self)
    }

    public static func discreteUniformInvCDF(
        u: SIMD2<Double>, min: SIMD2<Double>, max: SIMD2<Double>
    ) -> SIMD2<Double> {
        guardUnit(
            u,
            DistributionRecipes.discreteUniformInvCDF(
                u: u, min: min, max: max, using: SIMDDistributionBackend<SIMD2<Double>>.self))
    }

    public static func discreteUniformInvCDF(
        u: SIMD4<Double>, min: SIMD4<Double>, max: SIMD4<Double>
    ) -> SIMD4<Double> {
        guardUnit(
            u,
            DistributionRecipes.discreteUniformInvCDF(
                u: u, min: min, max: max, using: SIMDDistributionBackend<SIMD4<Double>>.self))
    }

    public static func discreteUniformInvCDF(
        u: SIMD8<Double>, min: SIMD8<Double>, max: SIMD8<Double>
    ) -> SIMD8<Double> {
        guardUnit(
            u,
            DistributionRecipes.discreteUniformInvCDF(
                u: u, min: min, max: max, using: SIMDDistributionBackend<SIMD8<Double>>.self))
    }

    // MARK: Geometric

    public static func geometric(
        probability: SIMD2<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        var b = SIMDDistributionBackend<SIMD2<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.geometricSample(probability: probability, using: &b)
    }

    public static func geometric(
        probability: SIMD4<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        var b = SIMDDistributionBackend<SIMD4<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.geometricSample(probability: probability, using: &b)
    }

    public static func geometric(
        probability: SIMD8<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        var b = SIMDDistributionBackend<SIMD8<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.geometricSample(probability: probability, using: &b)
    }

    public static func geometricCDF(_ x: SIMD2<Double>, probability: SIMD2<Double>) -> SIMD2<Double> {
        DistributionRecipes.geometricCDF(
            x, probability: probability, using: SIMDDistributionBackend<SIMD2<Double>>.self)
    }

    public static func geometricCDF(_ x: SIMD4<Double>, probability: SIMD4<Double>) -> SIMD4<Double> {
        DistributionRecipes.geometricCDF(
            x, probability: probability, using: SIMDDistributionBackend<SIMD4<Double>>.self)
    }

    public static func geometricCDF(_ x: SIMD8<Double>, probability: SIMD8<Double>) -> SIMD8<Double> {
        DistributionRecipes.geometricCDF(
            x, probability: probability, using: SIMDDistributionBackend<SIMD8<Double>>.self)
    }

    public static func geometricInvCDF(u: SIMD2<Double>, probability: SIMD2<Double>) -> SIMD2<Double> {
        guardUnit(
            u,
            DistributionRecipes.geometricInvCDF(
                u: u, probability: probability, using: SIMDDistributionBackend<SIMD2<Double>>.self)
        )
    }

    public static func geometricInvCDF(u: SIMD4<Double>, probability: SIMD4<Double>) -> SIMD4<Double> {
        guardUnit(
            u,
            DistributionRecipes.geometricInvCDF(
                u: u, probability: probability, using: SIMDDistributionBackend<SIMD4<Double>>.self)
        )
    }

    public static func geometricInvCDF(u: SIMD8<Double>, probability: SIMD8<Double>) -> SIMD8<Double> {
        guardUnit(
            u,
            DistributionRecipes.geometricInvCDF(
                u: u, probability: probability, using: SIMDDistributionBackend<SIMD8<Double>>.self)
        )
    }

    // MARK: Poisson CDF

    public static func poissonCDF(_ x: SIMD2<Double>, rate: SIMD2<Double>) -> SIMD2<Double> {
        DistributionRecipes.poissonCDF(x, rate: rate, using: SIMDDistributionBackend<SIMD2<Double>>.self)
    }

    public static func poissonCDF(_ x: SIMD4<Double>, rate: SIMD4<Double>) -> SIMD4<Double> {
        DistributionRecipes.poissonCDF(x, rate: rate, using: SIMDDistributionBackend<SIMD4<Double>>.self)
    }

    public static func poissonCDF(_ x: SIMD8<Double>, rate: SIMD8<Double>) -> SIMD8<Double> {
        DistributionRecipes.poissonCDF(x, rate: rate, using: SIMDDistributionBackend<SIMD8<Double>>.self)
    }

    // MARK: NegativeBinomial

    public static func negativeBinomial(
        successes: SIMD2<Double>, probability: SIMD2<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        var b = SIMDDistributionBackend<SIMD2<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.negativeBinomialSample(successes: successes, probability: probability, using: &b)
    }

    public static func negativeBinomial(
        successes: SIMD4<Double>, probability: SIMD4<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        var b = SIMDDistributionBackend<SIMD4<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.negativeBinomialSample(successes: successes, probability: probability, using: &b)
    }

    public static func negativeBinomial(
        successes: SIMD8<Double>, probability: SIMD8<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        var b = SIMDDistributionBackend<SIMD8<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.negativeBinomialSample(successes: successes, probability: probability, using: &b)
    }

    public static func negativeBinomialCDF(
        _ x: SIMD2<Double>, successes: SIMD2<Double>, probability: SIMD2<Double>
    ) -> SIMD2<Double> {
        DistributionRecipes.negativeBinomialCDF(
            x, successes: successes, probability: probability, using: SIMDDistributionBackend<SIMD2<Double>>.self)
    }

    public static func negativeBinomialCDF(
        _ x: SIMD4<Double>, successes: SIMD4<Double>, probability: SIMD4<Double>
    ) -> SIMD4<Double> {
        DistributionRecipes.negativeBinomialCDF(
            x, successes: successes, probability: probability, using: SIMDDistributionBackend<SIMD4<Double>>.self)
    }

    public static func negativeBinomialCDF(
        _ x: SIMD8<Double>, successes: SIMD8<Double>, probability: SIMD8<Double>
    ) -> SIMD8<Double> {
        DistributionRecipes.negativeBinomialCDF(
            x, successes: successes, probability: probability, using: SIMDDistributionBackend<SIMD8<Double>>.self)
    }

    // MARK: Binomial CDF

    public static func binomialCDF(
        _ x: SIMD2<Double>, trials: SIMD2<Double>, probability: SIMD2<Double>
    ) -> SIMD2<Double> {
        DistributionRecipes.binomialCDF(
            x, trials: trials, probability: probability, using: SIMDDistributionBackend<SIMD2<Double>>.self)
    }

    public static func binomialCDF(
        _ x: SIMD4<Double>, trials: SIMD4<Double>, probability: SIMD4<Double>
    ) -> SIMD4<Double> {
        DistributionRecipes.binomialCDF(
            x, trials: trials, probability: probability, using: SIMDDistributionBackend<SIMD4<Double>>.self)
    }

    public static func binomialCDF(
        _ x: SIMD8<Double>, trials: SIMD8<Double>, probability: SIMD8<Double>
    ) -> SIMD8<Double> {
        DistributionRecipes.binomialCDF(
            x, trials: trials, probability: probability, using: SIMDDistributionBackend<SIMD8<Double>>.self)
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
