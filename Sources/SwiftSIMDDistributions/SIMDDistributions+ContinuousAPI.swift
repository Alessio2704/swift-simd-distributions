// MARK: - Unit-Interval Guard Helpers

@inline(__always)
func guardUnit2(_ u: SIMD2<Double>, _ value: SIMD2<Double>) -> SIMD2<Double> {
    let valid = (u .>= 0.0) .& (u .<= 1.0)
    return SIMD2<Double>(repeating: .nan).replacing(with: value, where: valid)
}

@inline(__always)
func guardUnit4(_ u: SIMD4<Double>, _ value: SIMD4<Double>) -> SIMD4<Double> {
    let valid = (u .>= 0.0) .& (u .<= 1.0)
    return SIMD4<Double>(repeating: .nan).replacing(with: value, where: valid)
}

@inline(__always)
func guardUnit8(_ u: SIMD8<Double>, _ value: SIMD8<Double>) -> SIMD8<Double> {
    let valid = (u .>= 0.0) .& (u .<= 1.0)
    return SIMD8<Double>(repeating: .nan).replacing(with: value, where: valid)
}

// MARK: - Continuous & Multivariate Public SIMD API (SIMD2 / SIMD4 / SIMD8)

extension SIMDDistributions {
    // MARK: Uniform

    public static func uniform(
        min: SIMD2<Double>, max: SIMD2<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        var b = SIMD2DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.uniformSample(min: min, max: max, using: &b)
    }

    public static func uniform(
        min: SIMD4<Double>, max: SIMD4<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        var b = SIMD4DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.uniformSample(min: min, max: max, using: &b)
    }

    public static func uniform(
        min: SIMD8<Double>, max: SIMD8<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        var b = SIMD8DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.uniformSample(min: min, max: max, using: &b)
    }

    public static func uniformCDF(_ x: SIMD2<Double>, min: SIMD2<Double>, max: SIMD2<Double>) -> SIMD2<Double> {
        DistributionRecipes.uniformCDF(x, min: min, max: max, using: SIMD2DistributionBackend.self)
    }

    public static func uniformCDF(_ x: SIMD4<Double>, min: SIMD4<Double>, max: SIMD4<Double>) -> SIMD4<Double> {
        DistributionRecipes.uniformCDF(x, min: min, max: max, using: SIMD4DistributionBackend.self)
    }

    public static func uniformCDF(_ x: SIMD8<Double>, min: SIMD8<Double>, max: SIMD8<Double>) -> SIMD8<Double> {
        DistributionRecipes.uniformCDF(x, min: min, max: max, using: SIMD8DistributionBackend.self)
    }

    public static func uniformInvCDF(u: SIMD2<Double>, min: SIMD2<Double>, max: SIMD2<Double>) -> SIMD2<Double> {
        guardUnit2(u, DistributionRecipes.uniformInvCDF(u: u, min: min, max: max, using: SIMD2DistributionBackend.self))
    }

    public static func uniformInvCDF(u: SIMD4<Double>, min: SIMD4<Double>, max: SIMD4<Double>) -> SIMD4<Double> {
        guardUnit4(u, DistributionRecipes.uniformInvCDF(u: u, min: min, max: max, using: SIMD4DistributionBackend.self))
    }

    public static func uniformInvCDF(u: SIMD8<Double>, min: SIMD8<Double>, max: SIMD8<Double>) -> SIMD8<Double> {
        guardUnit8(u, DistributionRecipes.uniformInvCDF(u: u, min: min, max: max, using: SIMD8DistributionBackend.self))
    }

    // MARK: Normal

    public static func normal(
        mean: SIMD2<Double>, std: SIMD2<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        var b = SIMD2DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.normalSample(mean: mean, std: std, using: &b)
    }

    public static func normal(
        mean: SIMD4<Double>, std: SIMD4<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        var b = SIMD4DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.normalSample(mean: mean, std: std, using: &b)
    }

    public static func normal(
        mean: SIMD8<Double>, std: SIMD8<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        var b = SIMD8DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.normalSample(mean: mean, std: std, using: &b)
    }

    public static func normalCDF(_ x: SIMD2<Double>, mean: SIMD2<Double>, std: SIMD2<Double>) -> SIMD2<Double> {
        DistributionRecipes.normalCDF(x, mean: mean, std: std, using: SIMD2DistributionBackend.self)
    }

    public static func normalCDF(_ x: SIMD4<Double>, mean: SIMD4<Double>, std: SIMD4<Double>) -> SIMD4<Double> {
        DistributionRecipes.normalCDF(x, mean: mean, std: std, using: SIMD4DistributionBackend.self)
    }

    public static func normalCDF(_ x: SIMD8<Double>, mean: SIMD8<Double>, std: SIMD8<Double>) -> SIMD8<Double> {
        DistributionRecipes.normalCDF(x, mean: mean, std: std, using: SIMD8DistributionBackend.self)
    }

    public static func normalInvCDF(u: SIMD2<Double>, mean: SIMD2<Double>, std: SIMD2<Double>) -> SIMD2<Double> {
        guardUnit2(
            u, DistributionRecipes.normalInvCDF(u: u, mean: mean, std: std, using: SIMD2DistributionBackend.self))
    }

    public static func normalInvCDF(u: SIMD4<Double>, mean: SIMD4<Double>, std: SIMD4<Double>) -> SIMD4<Double> {
        guardUnit4(
            u, DistributionRecipes.normalInvCDF(u: u, mean: mean, std: std, using: SIMD4DistributionBackend.self))
    }

    public static func normalInvCDF(u: SIMD8<Double>, mean: SIMD8<Double>, std: SIMD8<Double>) -> SIMD8<Double> {
        guardUnit8(
            u, DistributionRecipes.normalInvCDF(u: u, mean: mean, std: std, using: SIMD8DistributionBackend.self))
    }

    // MARK: Triangular

    public static func triangular(
        min: SIMD2<Double>, mode: SIMD2<Double>, max: SIMD2<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        var b = SIMD2DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.triangularSample(min: min, mode: mode, max: max, using: &b)
    }

    public static func triangular(
        min: SIMD4<Double>, mode: SIMD4<Double>, max: SIMD4<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        var b = SIMD4DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.triangularSample(min: min, mode: mode, max: max, using: &b)
    }

    public static func triangular(
        min: SIMD8<Double>, mode: SIMD8<Double>, max: SIMD8<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        var b = SIMD8DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.triangularSample(min: min, mode: mode, max: max, using: &b)
    }

    public static func triangularCDF(
        _ x: SIMD2<Double>, min: SIMD2<Double>, mode: SIMD2<Double>, max: SIMD2<Double>
    ) -> SIMD2<Double> {
        DistributionRecipes.triangularCDF(x, min: min, mode: mode, max: max, using: SIMD2DistributionBackend.self)
    }

    public static func triangularCDF(
        _ x: SIMD4<Double>, min: SIMD4<Double>, mode: SIMD4<Double>, max: SIMD4<Double>
    ) -> SIMD4<Double> {
        DistributionRecipes.triangularCDF(x, min: min, mode: mode, max: max, using: SIMD4DistributionBackend.self)
    }

    public static func triangularCDF(
        _ x: SIMD8<Double>, min: SIMD8<Double>, mode: SIMD8<Double>, max: SIMD8<Double>
    ) -> SIMD8<Double> {
        DistributionRecipes.triangularCDF(x, min: min, mode: mode, max: max, using: SIMD8DistributionBackend.self)
    }

    public static func triangularInvCDF(
        u: SIMD2<Double>, min: SIMD2<Double>, mode: SIMD2<Double>, max: SIMD2<Double>
    ) -> SIMD2<Double> {
        guardUnit2(
            u,
            DistributionRecipes.triangularInvCDF(
                u: u, min: min, mode: mode, max: max, using: SIMD2DistributionBackend.self))
    }

    public static func triangularInvCDF(
        u: SIMD4<Double>, min: SIMD4<Double>, mode: SIMD4<Double>, max: SIMD4<Double>
    ) -> SIMD4<Double> {
        guardUnit4(
            u,
            DistributionRecipes.triangularInvCDF(
                u: u, min: min, mode: mode, max: max, using: SIMD4DistributionBackend.self))
    }

    public static func triangularInvCDF(
        u: SIMD8<Double>, min: SIMD8<Double>, mode: SIMD8<Double>, max: SIMD8<Double>
    ) -> SIMD8<Double> {
        guardUnit8(
            u,
            DistributionRecipes.triangularInvCDF(
                u: u, min: min, mode: mode, max: max, using: SIMD8DistributionBackend.self))
    }

    // MARK: PERT

    public static func pert(
        min: SIMD2<Double>, mode: SIMD2<Double>, max: SIMD2<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        var b = SIMD2DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.pertSample(min: min, mode: mode, max: max, using: &b)
    }

    public static func pert(
        min: SIMD4<Double>, mode: SIMD4<Double>, max: SIMD4<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        var b = SIMD4DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.pertSample(min: min, mode: mode, max: max, using: &b)
    }

    public static func pert(
        min: SIMD8<Double>, mode: SIMD8<Double>, max: SIMD8<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        var b = SIMD8DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.pertSample(min: min, mode: mode, max: max, using: &b)
    }

    public static func pertCDF(
        _ x: SIMD2<Double>, min: SIMD2<Double>, mode: SIMD2<Double>, max: SIMD2<Double>
    ) -> SIMD2<Double> {
        DistributionRecipes.pertCDF(x, min: min, mode: mode, max: max, using: SIMD2DistributionBackend.self)
    }

    public static func pertCDF(
        _ x: SIMD4<Double>, min: SIMD4<Double>, mode: SIMD4<Double>, max: SIMD4<Double>
    ) -> SIMD4<Double> {
        DistributionRecipes.pertCDF(x, min: min, mode: mode, max: max, using: SIMD4DistributionBackend.self)
    }

    public static func pertCDF(
        _ x: SIMD8<Double>, min: SIMD8<Double>, mode: SIMD8<Double>, max: SIMD8<Double>
    ) -> SIMD8<Double> {
        DistributionRecipes.pertCDF(x, min: min, mode: mode, max: max, using: SIMD8DistributionBackend.self)
    }

    public static func pertInvCDF(
        u: SIMD2<Double>, min: SIMD2<Double>, mode: SIMD2<Double>, max: SIMD2<Double>
    ) -> SIMD2<Double> {
        guardUnit2(
            u,
            DistributionRecipes.pertInvCDF(u: u, min: min, mode: mode, max: max, using: SIMD2DistributionBackend.self))
    }

    public static func pertInvCDF(
        u: SIMD4<Double>, min: SIMD4<Double>, mode: SIMD4<Double>, max: SIMD4<Double>
    ) -> SIMD4<Double> {
        guardUnit4(
            u,
            DistributionRecipes.pertInvCDF(u: u, min: min, mode: mode, max: max, using: SIMD4DistributionBackend.self))
    }

    public static func pertInvCDF(
        u: SIMD8<Double>, min: SIMD8<Double>, mode: SIMD8<Double>, max: SIMD8<Double>
    ) -> SIMD8<Double> {
        guardUnit8(
            u,
            DistributionRecipes.pertInvCDF(u: u, min: min, mode: mode, max: max, using: SIMD8DistributionBackend.self))
    }

    // MARK: LogNormal

    public static func logNormal(
        mu: SIMD2<Double>, sigma: SIMD2<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        var b = SIMD2DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.logNormalSample(mu: mu, sigma: sigma, using: &b)
    }

    public static func logNormal(
        mu: SIMD4<Double>, sigma: SIMD4<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        var b = SIMD4DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.logNormalSample(mu: mu, sigma: sigma, using: &b)
    }

    public static func logNormal(
        mu: SIMD8<Double>, sigma: SIMD8<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        var b = SIMD8DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.logNormalSample(mu: mu, sigma: sigma, using: &b)
    }

    public static func logNormalCDF(_ x: SIMD2<Double>, mu: SIMD2<Double>, sigma: SIMD2<Double>) -> SIMD2<Double> {
        DistributionRecipes.logNormalCDF(x, mu: mu, sigma: sigma, using: SIMD2DistributionBackend.self)
    }

    public static func logNormalCDF(_ x: SIMD4<Double>, mu: SIMD4<Double>, sigma: SIMD4<Double>) -> SIMD4<Double> {
        DistributionRecipes.logNormalCDF(x, mu: mu, sigma: sigma, using: SIMD4DistributionBackend.self)
    }

    public static func logNormalCDF(_ x: SIMD8<Double>, mu: SIMD8<Double>, sigma: SIMD8<Double>) -> SIMD8<Double> {
        DistributionRecipes.logNormalCDF(x, mu: mu, sigma: sigma, using: SIMD8DistributionBackend.self)
    }

    public static func logNormalInvCDF(u: SIMD2<Double>, mu: SIMD2<Double>, sigma: SIMD2<Double>) -> SIMD2<Double> {
        guardUnit2(
            u, DistributionRecipes.logNormalInvCDF(u: u, mu: mu, sigma: sigma, using: SIMD2DistributionBackend.self))
    }

    public static func logNormalInvCDF(u: SIMD4<Double>, mu: SIMD4<Double>, sigma: SIMD4<Double>) -> SIMD4<Double> {
        guardUnit4(
            u, DistributionRecipes.logNormalInvCDF(u: u, mu: mu, sigma: sigma, using: SIMD4DistributionBackend.self))
    }

    public static func logNormalInvCDF(u: SIMD8<Double>, mu: SIMD8<Double>, sigma: SIMD8<Double>) -> SIMD8<Double> {
        guardUnit8(
            u, DistributionRecipes.logNormalInvCDF(u: u, mu: mu, sigma: sigma, using: SIMD8DistributionBackend.self))
    }

    // MARK: StudentT

    public static func studentT(
        df: SIMD2<Double>, loc: SIMD2<Double> = .zero, scale: SIMD2<Double> = SIMD2(repeating: 1.0),
        using rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        var b = SIMD2DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.studentTSample(df: df, loc: loc, scale: scale, using: &b)
    }

    public static func studentT(
        df: SIMD4<Double>, loc: SIMD4<Double> = .zero, scale: SIMD4<Double> = SIMD4(repeating: 1.0),
        using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        var b = SIMD4DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.studentTSample(df: df, loc: loc, scale: scale, using: &b)
    }

    public static func studentT(
        df: SIMD8<Double>, loc: SIMD8<Double> = .zero, scale: SIMD8<Double> = SIMD8(repeating: 1.0),
        using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        var b = SIMD8DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.studentTSample(df: df, loc: loc, scale: scale, using: &b)
    }

    public static func studentTCDF(
        _ x: SIMD2<Double>, df: SIMD2<Double>, loc: SIMD2<Double> = .zero, scale: SIMD2<Double> = SIMD2(repeating: 1.0)
    ) -> SIMD2<Double> {
        DistributionRecipes.studentTCDF(x, df: df, loc: loc, scale: scale, using: SIMD2DistributionBackend.self)
    }

    public static func studentTCDF(
        _ x: SIMD4<Double>, df: SIMD4<Double>, loc: SIMD4<Double> = .zero, scale: SIMD4<Double> = SIMD4(repeating: 1.0)
    ) -> SIMD4<Double> {
        DistributionRecipes.studentTCDF(x, df: df, loc: loc, scale: scale, using: SIMD4DistributionBackend.self)
    }

    public static func studentTCDF(
        _ x: SIMD8<Double>, df: SIMD8<Double>, loc: SIMD8<Double> = .zero, scale: SIMD8<Double> = SIMD8(repeating: 1.0)
    ) -> SIMD8<Double> {
        DistributionRecipes.studentTCDF(x, df: df, loc: loc, scale: scale, using: SIMD8DistributionBackend.self)
    }

    public static func studentTInvCDF(
        u: SIMD2<Double>, df: SIMD2<Double>, loc: SIMD2<Double> = .zero, scale: SIMD2<Double> = SIMD2(repeating: 1.0)
    ) -> SIMD2<Double> {
        guardUnit2(
            u,
            DistributionRecipes.studentTInvCDF(
                u: u, df: df, loc: loc, scale: scale, using: SIMD2DistributionBackend.self))
    }

    public static func studentTInvCDF(
        u: SIMD4<Double>, df: SIMD4<Double>, loc: SIMD4<Double> = .zero, scale: SIMD4<Double> = SIMD4(repeating: 1.0)
    ) -> SIMD4<Double> {
        guardUnit4(
            u,
            DistributionRecipes.studentTInvCDF(
                u: u, df: df, loc: loc, scale: scale, using: SIMD4DistributionBackend.self))
    }

    public static func studentTInvCDF(
        u: SIMD8<Double>, df: SIMD8<Double>, loc: SIMD8<Double> = .zero, scale: SIMD8<Double> = SIMD8(repeating: 1.0)
    ) -> SIMD8<Double> {
        guardUnit8(
            u,
            DistributionRecipes.studentTInvCDF(
                u: u, df: df, loc: loc, scale: scale, using: SIMD8DistributionBackend.self))
    }

    // MARK: Beta

    public static func beta(
        alpha: SIMD2<Double>, beta: SIMD2<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        var b = SIMD2DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.betaSample(alpha: alpha, beta: beta, using: &b)
    }

    public static func beta(
        alpha: SIMD4<Double>, beta: SIMD4<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        var b = SIMD4DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.betaSample(alpha: alpha, beta: beta, using: &b)
    }

    public static func beta(
        alpha: SIMD8<Double>, beta: SIMD8<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        var b = SIMD8DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.betaSample(alpha: alpha, beta: beta, using: &b)
    }

    public static func betaCDF(_ x: SIMD2<Double>, alpha: SIMD2<Double>, beta: SIMD2<Double>) -> SIMD2<Double> {
        DistributionRecipes.betaCDF(x, alpha: alpha, beta: beta, using: SIMD2DistributionBackend.self)
    }

    public static func betaCDF(_ x: SIMD4<Double>, alpha: SIMD4<Double>, beta: SIMD4<Double>) -> SIMD4<Double> {
        DistributionRecipes.betaCDF(x, alpha: alpha, beta: beta, using: SIMD4DistributionBackend.self)
    }

    public static func betaCDF(_ x: SIMD8<Double>, alpha: SIMD8<Double>, beta: SIMD8<Double>) -> SIMD8<Double> {
        DistributionRecipes.betaCDF(x, alpha: alpha, beta: beta, using: SIMD8DistributionBackend.self)
    }

    // MARK: Gamma

    public static func gamma(
        shape: SIMD2<Double>, scale: SIMD2<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        var b = SIMD2DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.gammaSample(shape: shape, scale: scale, using: &b)
    }

    public static func gamma(
        shape: SIMD4<Double>, scale: SIMD4<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        var b = SIMD4DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.gammaSample(shape: shape, scale: scale, using: &b)
    }

    public static func gamma(
        shape: SIMD8<Double>, scale: SIMD8<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        var b = SIMD8DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.gammaSample(shape: shape, scale: scale, using: &b)
    }

    public static func gammaCDF(_ x: SIMD2<Double>, shape: SIMD2<Double>, scale: SIMD2<Double>) -> SIMD2<Double> {
        DistributionRecipes.gammaCDF(x, shape: shape, scale: scale, using: SIMD2DistributionBackend.self)
    }

    public static func gammaCDF(_ x: SIMD4<Double>, shape: SIMD4<Double>, scale: SIMD4<Double>) -> SIMD4<Double> {
        DistributionRecipes.gammaCDF(x, shape: shape, scale: scale, using: SIMD4DistributionBackend.self)
    }

    public static func gammaCDF(_ x: SIMD8<Double>, shape: SIMD8<Double>, scale: SIMD8<Double>) -> SIMD8<Double> {
        DistributionRecipes.gammaCDF(x, shape: shape, scale: scale, using: SIMD8DistributionBackend.self)
    }

    public static func gammaInvCDF(u: SIMD2<Double>, shape: SIMD2<Double>, scale: SIMD2<Double>) -> SIMD2<Double> {
        guardUnit2(
            u, DistributionRecipes.gammaInvCDF(u: u, shape: shape, scale: scale, using: SIMD2DistributionBackend.self))
    }

    public static func gammaInvCDF(u: SIMD4<Double>, shape: SIMD4<Double>, scale: SIMD4<Double>) -> SIMD4<Double> {
        guardUnit4(
            u, DistributionRecipes.gammaInvCDF(u: u, shape: shape, scale: scale, using: SIMD4DistributionBackend.self))
    }

    public static func gammaInvCDF(u: SIMD8<Double>, shape: SIMD8<Double>, scale: SIMD8<Double>) -> SIMD8<Double> {
        guardUnit8(
            u, DistributionRecipes.gammaInvCDF(u: u, shape: shape, scale: scale, using: SIMD8DistributionBackend.self))
    }

    // MARK: Exponential

    public static func exponential(rate: SIMD2<Double>, using rng: inout DualXoshiro256StarStar) -> SIMD2<Double> {
        var b = SIMD2DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.exponentialSample(rate: rate, using: &b)
    }

    public static func exponential(rate: SIMD4<Double>, using rng: inout DualXoshiro256StarStar) -> SIMD4<Double> {
        var b = SIMD4DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.exponentialSample(rate: rate, using: &b)
    }

    public static func exponential(rate: SIMD8<Double>, using rng: inout DualXoshiro256StarStar) -> SIMD8<Double> {
        var b = SIMD8DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.exponentialSample(rate: rate, using: &b)
    }

    public static func exponentialCDF(_ x: SIMD2<Double>, rate: SIMD2<Double>) -> SIMD2<Double> {
        DistributionRecipes.exponentialCDF(x, rate: rate, using: SIMD2DistributionBackend.self)
    }

    public static func exponentialCDF(_ x: SIMD4<Double>, rate: SIMD4<Double>) -> SIMD4<Double> {
        DistributionRecipes.exponentialCDF(x, rate: rate, using: SIMD4DistributionBackend.self)
    }

    public static func exponentialCDF(_ x: SIMD8<Double>, rate: SIMD8<Double>) -> SIMD8<Double> {
        DistributionRecipes.exponentialCDF(x, rate: rate, using: SIMD8DistributionBackend.self)
    }

    public static func exponentialInvCDF(u: SIMD2<Double>, rate: SIMD2<Double>) -> SIMD2<Double> {
        guardUnit2(u, DistributionRecipes.exponentialInvCDF(u: u, rate: rate, using: SIMD2DistributionBackend.self))
    }

    public static func exponentialInvCDF(u: SIMD4<Double>, rate: SIMD4<Double>) -> SIMD4<Double> {
        guardUnit4(u, DistributionRecipes.exponentialInvCDF(u: u, rate: rate, using: SIMD4DistributionBackend.self))
    }

    public static func exponentialInvCDF(u: SIMD8<Double>, rate: SIMD8<Double>) -> SIMD8<Double> {
        guardUnit8(u, DistributionRecipes.exponentialInvCDF(u: u, rate: rate, using: SIMD8DistributionBackend.self))
    }

    // MARK: Dirichlet

    public static func dirichlet(
        alphas: [SIMD2<Double>], using rng: inout DualXoshiro256StarStar
    ) -> [SIMD2<Double>] {
        var b = SIMD2DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.dirichletSample(alphas: alphas, using: &b)
    }

    public static func dirichlet(
        alphas: [SIMD4<Double>], using rng: inout DualXoshiro256StarStar
    ) -> [SIMD4<Double>] {
        var b = SIMD4DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.dirichletSample(alphas: alphas, using: &b)
    }

    public static func dirichlet(
        alphas: [SIMD8<Double>], using rng: inout DualXoshiro256StarStar
    ) -> [SIMD8<Double>] {
        var b = SIMD8DistributionBackend(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.dirichletSample(alphas: alphas, using: &b)
    }
}
