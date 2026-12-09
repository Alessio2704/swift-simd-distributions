// MARK: - Scalar Double Public API (Continuous, Discrete & Copula)

extension SIMDDistributions {
    // MARK: Uniform

    @inline(__always)
    public static func uniform(min: Double, max: Double, using rng: inout DualXoshiro256StarStar) -> Double {
        uniform(min: SIMD2(repeating: min), max: SIMD2(repeating: max), using: &rng)[0]
    }

    @inline(__always)
    public static func uniformCDF(_ x: Double, min: Double, max: Double) -> Double {
        uniformCDF(SIMD2(repeating: x), min: SIMD2(repeating: min), max: SIMD2(repeating: max))[0]
    }

    @inline(__always)
    public static func uniformInvCDF(u: Double, min: Double, max: Double) -> Double {
        uniformInvCDF(u: SIMD2(repeating: u), min: SIMD2(repeating: min), max: SIMD2(repeating: max))[0]
    }

    // MARK: Normal

    @inline(__always)
    public static func normal(mean: Double, std: Double, using rng: inout DualXoshiro256StarStar) -> Double {
        normal(mean: SIMD2(repeating: mean), std: SIMD2(repeating: std), using: &rng)[0]
    }

    @inline(__always)
    public static func normalCDF(_ x: Double, mean: Double, std: Double) -> Double {
        normalCDF(SIMD2(repeating: x), mean: SIMD2(repeating: mean), std: SIMD2(repeating: std))[0]
    }

    @inline(__always)
    public static func normalInvCDF(u: Double, mean: Double, std: Double) -> Double {
        normalInvCDF(u: SIMD2(repeating: u), mean: SIMD2(repeating: mean), std: SIMD2(repeating: std))[0]
    }

    // MARK: Triangular

    @inline(__always)
    public static func triangular(
        min: Double, mode: Double, max: Double, using rng: inout DualXoshiro256StarStar
    ) -> Double {
        triangular(
            min: SIMD2(repeating: min), mode: SIMD2(repeating: mode), max: SIMD2(repeating: max), using: &rng)[0]
    }

    @inline(__always)
    public static func triangularCDF(_ x: Double, min: Double, mode: Double, max: Double) -> Double {
        triangularCDF(
            SIMD2(repeating: x), min: SIMD2(repeating: min), mode: SIMD2(repeating: mode), max: SIMD2(repeating: max)
        )[0]
    }

    @inline(__always)
    public static func triangularInvCDF(u: Double, min: Double, mode: Double, max: Double) -> Double {
        triangularInvCDF(
            u: SIMD2(repeating: u), min: SIMD2(repeating: min), mode: SIMD2(repeating: mode), max: SIMD2(repeating: max)
        )[0]
    }

    // MARK: Pert

    @inline(__always)
    public static func pert(
        min: Double, mode: Double, max: Double, using rng: inout DualXoshiro256StarStar
    ) -> Double {
        pert(min: SIMD2(repeating: min), mode: SIMD2(repeating: mode), max: SIMD2(repeating: max), using: &rng)[0]
    }

    @inline(__always)
    public static func pertCDF(_ x: Double, min: Double, mode: Double, max: Double) -> Double {
        pertCDF(
            SIMD2(repeating: x), min: SIMD2(repeating: min), mode: SIMD2(repeating: mode), max: SIMD2(repeating: max)
        )[0]
    }

    @inline(__always)
    public static func pertInvCDF(u: Double, min: Double, mode: Double, max: Double) -> Double {
        pertInvCDF(
            u: SIMD2(repeating: u), min: SIMD2(repeating: min), mode: SIMD2(repeating: mode), max: SIMD2(repeating: max)
        )[0]
    }

    // MARK: LogNormal

    @inline(__always)
    public static func logNormal(mu: Double, sigma: Double, using rng: inout DualXoshiro256StarStar) -> Double {
        logNormal(mu: SIMD2(repeating: mu), sigma: SIMD2(repeating: sigma), using: &rng)[0]
    }

    @inline(__always)
    public static func logNormalCDF(_ x: Double, mu: Double, sigma: Double) -> Double {
        logNormalCDF(SIMD2(repeating: x), mu: SIMD2(repeating: mu), sigma: SIMD2(repeating: sigma))[0]
    }

    @inline(__always)
    public static func logNormalInvCDF(u: Double, mu: Double, sigma: Double) -> Double {
        logNormalInvCDF(u: SIMD2(repeating: u), mu: SIMD2(repeating: mu), sigma: SIMD2(repeating: sigma))[0]
    }

    // MARK: StudentT

    @inline(__always)
    public static func studentT(
        df: Double, loc: Double = 0.0, scale: Double = 1.0, using rng: inout DualXoshiro256StarStar
    ) -> Double {
        studentT(
            df: SIMD2(repeating: df), loc: SIMD2(repeating: loc), scale: SIMD2(repeating: scale), using: &rng)[0]
    }

    @inline(__always)
    public static func studentTCDF(_ x: Double, df: Double, loc: Double = 0.0, scale: Double = 1.0) -> Double {
        studentTCDF(
            SIMD2(repeating: x), df: SIMD2(repeating: df), loc: SIMD2(repeating: loc), scale: SIMD2(repeating: scale)
        )[0]
    }

    @inline(__always)
    public static func studentTInvCDF(u: Double, df: Double, loc: Double = 0.0, scale: Double = 1.0) -> Double {
        studentTInvCDF(
            u: SIMD2(repeating: u), df: SIMD2(repeating: df), loc: SIMD2(repeating: loc), scale: SIMD2(repeating: scale)
        )[0]
    }

    // MARK: Beta

    @inline(__always)
    public static func beta(alpha: Double, beta: Double, using rng: inout DualXoshiro256StarStar) -> Double {
        self.beta(alpha: SIMD2(repeating: alpha), beta: SIMD2(repeating: beta), using: &rng)[0]
    }

    @inline(__always)
    public static func betaCDF(_ x: Double, alpha: Double, beta: Double) -> Double {
        betaCDF(SIMD2(repeating: x), alpha: SIMD2(repeating: alpha), beta: SIMD2(repeating: beta))[0]
    }

    // MARK: Gamma

    @inline(__always)
    public static func gamma(shape: Double, scale: Double, using rng: inout DualXoshiro256StarStar) -> Double {
        gamma(shape: SIMD2(repeating: shape), scale: SIMD2(repeating: scale), using: &rng)[0]
    }

    @inline(__always)
    public static func gammaCDF(_ x: Double, shape: Double, scale: Double) -> Double {
        gammaCDF(SIMD2(repeating: x), shape: SIMD2(repeating: shape), scale: SIMD2(repeating: scale))[0]
    }

    @inline(__always)
    public static func gammaInvCDF(u: Double, shape: Double, scale: Double) -> Double {
        gammaInvCDF(u: SIMD2(repeating: u), shape: SIMD2(repeating: shape), scale: SIMD2(repeating: scale))[0]
    }

    // MARK: Exponential

    @inline(__always)
    public static func exponential(rate: Double, using rng: inout DualXoshiro256StarStar) -> Double {
        exponential(rate: SIMD2(repeating: rate), using: &rng)[0]
    }

    @inline(__always)
    public static func exponentialCDF(_ x: Double, rate: Double) -> Double {
        exponentialCDF(SIMD2(repeating: x), rate: SIMD2(repeating: rate))[0]
    }

    @inline(__always)
    public static func exponentialInvCDF(u: Double, rate: Double) -> Double {
        exponentialInvCDF(u: SIMD2(repeating: u), rate: SIMD2(repeating: rate))[0]
    }

    // MARK: Dirichlet

    @inline(__always)
    public static func dirichlet(alphas: [Double], using rng: inout DualXoshiro256StarStar) -> [Double] {
        dirichlet(alphas: alphas.map { SIMD2(repeating: $0) }, using: &rng).map { $0[0] }
    }

    // MARK: Bernoulli

    @inline(__always)
    public static func bernoulli(probability: Double, using rng: inout DualXoshiro256StarStar) -> Double {
        bernoulli(probability: SIMD2(repeating: probability), using: &rng)[0]
    }

    @inline(__always)
    public static func bernoulliCDF(_ x: Double, probability: Double) -> Double {
        bernoulliCDF(SIMD2(repeating: x), probability: SIMD2(repeating: probability))[0]
    }

    @inline(__always)
    public static func bernoulliInvCDF(u: Double, probability: Double) -> Double {
        bernoulliInvCDF(u: SIMD2(repeating: u), probability: SIMD2(repeating: probability))[0]
    }

    // MARK: Categorical

    @inline(__always)
    public static func categorical(
        weights: [Double], values: [Double], using rng: inout DualXoshiro256StarStar
    ) -> Double {
        categorical(
            weights: weights.map { SIMD2(repeating: $0) },
            values: values.map { SIMD2(repeating: $0) },
            using: &rng
        )[0]
    }

    @inline(__always)
    public static func categoricalCDF(_ x: Double, weights: [Double], values: [Double]) -> Double {
        categoricalCDF(
            SIMD2(repeating: x),
            weights: weights.map { SIMD2(repeating: $0) },
            values: values.map { SIMD2(repeating: $0) }
        )[0]
    }

    @inline(__always)
    public static func categoricalInvCDF(u: Double, weights: [Double], values: [Double]) -> Double {
        categoricalInvCDF(
            u: SIMD2(repeating: u),
            weights: weights.map { SIMD2(repeating: $0) },
            values: values.map { SIMD2(repeating: $0) }
        )[0]
    }

    // MARK: DiscreteUniform

    @inline(__always)
    public static func discreteUniform(min: Double, max: Double, using rng: inout DualXoshiro256StarStar) -> Double {
        discreteUniform(min: SIMD2(repeating: min), max: SIMD2(repeating: max), using: &rng)[0]
    }

    @inline(__always)
    public static func discreteUniformCDF(_ x: Double, min: Double, max: Double) -> Double {
        discreteUniformCDF(SIMD2(repeating: x), min: SIMD2(repeating: min), max: SIMD2(repeating: max))[0]
    }

    @inline(__always)
    public static func discreteUniformInvCDF(u: Double, min: Double, max: Double) -> Double {
        discreteUniformInvCDF(u: SIMD2(repeating: u), min: SIMD2(repeating: min), max: SIMD2(repeating: max))[0]
    }

    // MARK: Geometric

    @inline(__always)
    public static func geometric(probability: Double, using rng: inout DualXoshiro256StarStar) -> Double {
        geometric(probability: SIMD2(repeating: probability), using: &rng)[0]
    }

    @inline(__always)
    public static func geometricCDF(_ x: Double, probability: Double) -> Double {
        geometricCDF(SIMD2(repeating: x), probability: SIMD2(repeating: probability))[0]
    }

    @inline(__always)
    public static func geometricInvCDF(u: Double, probability: Double) -> Double {
        geometricInvCDF(u: SIMD2(repeating: u), probability: SIMD2(repeating: probability))[0]
    }

    // MARK: Poisson CDF

    @inline(__always)
    public static func poissonCDF(_ x: Double, rate: Double) -> Double {
        poissonCDF(SIMD2(repeating: x), rate: SIMD2(repeating: rate))[0]
    }

    // MARK: NegativeBinomial

    @inline(__always)
    public static func negativeBinomial(
        successes: Double, probability: Double, using rng: inout DualXoshiro256StarStar
    ) -> Double {
        negativeBinomial(
            successes: SIMD2(repeating: successes), probability: SIMD2(repeating: probability), using: &rng)[0]
    }

    @inline(__always)
    public static func negativeBinomialCDF(_ x: Double, successes: Double, probability: Double) -> Double {
        negativeBinomialCDF(
            SIMD2(repeating: x), successes: SIMD2(repeating: successes), probability: SIMD2(repeating: probability))[0]
    }

    // MARK: Binomial CDF

    @inline(__always)
    public static func binomialCDF(_ x: Double, trials: Double, probability: Double) -> Double {
        binomialCDF(SIMD2(repeating: x), trials: SIMD2(repeating: trials), probability: SIMD2(repeating: probability))[
            0]
    }

    // MARK: Copulas

    @inline(__always)
    public static func correlatedUniforms(
        choleskyRows: [[Double]],
        copula: CopulaSpec = .gaussian,
        using rng: inout DualXoshiro256StarStar
    ) -> [Double] {
        correlatedUniforms2(choleskyRows: choleskyRows, copula: copula, using: &rng).map { $0[0] }
    }
}
