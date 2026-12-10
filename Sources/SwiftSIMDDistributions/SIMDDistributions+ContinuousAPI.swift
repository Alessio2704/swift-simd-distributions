// MARK: - Unit-Interval Guard Helper

@inline(__always)
func guardUnit<V: SIMDFloat64Lane>(_ u: V, _ value: V) -> V {
    let valid = (u .>= 0.0) .& (u .<= 1.0)
    return V(repeating: .nan).replacing(with: value, where: valid)
}

// MARK: - Continuous & Multivariate Public SIMD API (SIMD2 / SIMD4 / SIMD8)

extension SIMDDistributions {
    // MARK: Uniform

    public static func uniform(
        min: SIMD2<Double>, max: SIMD2<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        var b = SIMDDistributionBackend<SIMD2<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.uniformSample(min: min, max: max, using: &b)
    }

    @inline(__always)
    public static func uniform(
        min: SIMD4<Double>, max: SIMD4<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        var b = SIMDDistributionBackend<SIMD4<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.uniformSample(min: min, max: max, using: &b)
    }

    @inline(__always)
    public static func uniform(
        min: SIMD8<Double>, max: SIMD8<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: uniform(min: min.lowHalf, max: max.lowHalf, using: &rng),
            highHalf: uniform(min: min.highHalf, max: max.highHalf, using: &rng)
        )
    }

    public static func uniformCDF(_ x: SIMD2<Double>, min: SIMD2<Double>, max: SIMD2<Double>) -> SIMD2<Double> {
        DistributionRecipes.uniformCDF(x, min: min, max: max, using: SIMDDistributionBackend<SIMD2<Double>>.self)
    }

    @inline(__always)
    public static func uniformCDF(_ x: SIMD4<Double>, min: SIMD4<Double>, max: SIMD4<Double>) -> SIMD4<Double> {
        DistributionRecipes.uniformCDF(x, min: min, max: max, using: SIMDDistributionBackend<SIMD4<Double>>.self)
    }

    @inline(__always)
    public static func uniformCDF(_ x: SIMD8<Double>, min: SIMD8<Double>, max: SIMD8<Double>) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: uniformCDF(x.lowHalf, min: min.lowHalf, max: max.lowHalf),
            highHalf: uniformCDF(x.highHalf, min: min.highHalf, max: max.highHalf)
        )
    }

    public static func uniformInvCDF(u: SIMD2<Double>, min: SIMD2<Double>, max: SIMD2<Double>) -> SIMD2<Double> {
        guardUnit(
            u,
            DistributionRecipes.uniformInvCDF(
                u: u, min: min, max: max, using: SIMDDistributionBackend<SIMD2<Double>>.self))
    }

    @inline(__always)
    public static func uniformInvCDF(u: SIMD4<Double>, min: SIMD4<Double>, max: SIMD4<Double>) -> SIMD4<Double> {
        guardUnit(
            u,
            DistributionRecipes.uniformInvCDF(
                u: u, min: min, max: max, using: SIMDDistributionBackend<SIMD4<Double>>.self))
    }

    @inline(__always)
    public static func uniformInvCDF(u: SIMD8<Double>, min: SIMD8<Double>, max: SIMD8<Double>) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: uniformInvCDF(u: u.lowHalf, min: min.lowHalf, max: max.lowHalf),
            highHalf: uniformInvCDF(u: u.highHalf, min: min.highHalf, max: max.highHalf)
        )
    }

    // MARK: Normal

    public static func normal(
        mean: SIMD2<Double>, std: SIMD2<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        var b = SIMDDistributionBackend<SIMD2<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.normalSample(mean: mean, std: std, using: &b)
    }

    @inline(__always)
    public static func normal(
        mean: SIMD4<Double>, std: SIMD4<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        var b = SIMDDistributionBackend<SIMD4<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.normalSample(mean: mean, std: std, using: &b)
    }

    @inline(__always)
    public static func normal(
        mean: SIMD8<Double>, std: SIMD8<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: normal(mean: mean.lowHalf, std: std.lowHalf, using: &rng),
            highHalf: normal(mean: mean.highHalf, std: std.highHalf, using: &rng)
        )
    }

    public static func normalCDF(_ x: SIMD2<Double>, mean: SIMD2<Double>, std: SIMD2<Double>) -> SIMD2<Double> {
        DistributionRecipes.normalCDF(x, mean: mean, std: std, using: SIMDDistributionBackend<SIMD2<Double>>.self)
    }

    @inline(__always)
    public static func normalCDF(_ x: SIMD4<Double>, mean: SIMD4<Double>, std: SIMD4<Double>) -> SIMD4<Double> {
        DistributionRecipes.normalCDF(x, mean: mean, std: std, using: SIMDDistributionBackend<SIMD4<Double>>.self)
    }

    @inline(__always)
    public static func normalCDF(_ x: SIMD8<Double>, mean: SIMD8<Double>, std: SIMD8<Double>) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: normalCDF(x.lowHalf, mean: mean.lowHalf, std: std.lowHalf),
            highHalf: normalCDF(x.highHalf, mean: mean.highHalf, std: std.highHalf)
        )
    }

    public static func normalInvCDF(u: SIMD2<Double>, mean: SIMD2<Double>, std: SIMD2<Double>) -> SIMD2<Double> {
        guardUnit(
            u,
            DistributionRecipes.normalInvCDF(
                u: u, mean: mean, std: std, using: SIMDDistributionBackend<SIMD2<Double>>.self))
    }

    @inline(__always)
    public static func normalInvCDF(u: SIMD4<Double>, mean: SIMD4<Double>, std: SIMD4<Double>) -> SIMD4<Double> {
        guardUnit(
            u,
            DistributionRecipes.normalInvCDF(
                u: u, mean: mean, std: std, using: SIMDDistributionBackend<SIMD4<Double>>.self))
    }

    @inline(__always)
    public static func normalInvCDF(u: SIMD8<Double>, mean: SIMD8<Double>, std: SIMD8<Double>) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: normalInvCDF(u: u.lowHalf, mean: mean.lowHalf, std: std.lowHalf),
            highHalf: normalInvCDF(u: u.highHalf, mean: mean.highHalf, std: std.highHalf)
        )
    }

    // MARK: Triangular

    public static func triangular(
        min: SIMD2<Double>, mode: SIMD2<Double>, max: SIMD2<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        var b = SIMDDistributionBackend<SIMD2<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.triangularSample(min: min, mode: mode, max: max, using: &b)
    }

    @inline(__always)
    public static func triangular(
        min: SIMD4<Double>, mode: SIMD4<Double>, max: SIMD4<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        var b = SIMDDistributionBackend<SIMD4<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.triangularSample(min: min, mode: mode, max: max, using: &b)
    }

    @inline(__always)
    public static func triangular(
        min: SIMD8<Double>, mode: SIMD8<Double>, max: SIMD8<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: triangular(min: min.lowHalf, mode: mode.lowHalf, max: max.lowHalf, using: &rng),
            highHalf: triangular(min: min.highHalf, mode: mode.highHalf, max: max.highHalf, using: &rng)
        )
    }

    public static func triangularCDF(
        _ x: SIMD2<Double>, min: SIMD2<Double>, mode: SIMD2<Double>, max: SIMD2<Double>
    ) -> SIMD2<Double> {
        DistributionRecipes.triangularCDF(
            x, min: min, mode: mode, max: max, using: SIMDDistributionBackend<SIMD2<Double>>.self)
    }

    @inline(__always)
    public static func triangularCDF(
        _ x: SIMD4<Double>, min: SIMD4<Double>, mode: SIMD4<Double>, max: SIMD4<Double>
    ) -> SIMD4<Double> {
        DistributionRecipes.triangularCDF(
            x, min: min, mode: mode, max: max, using: SIMDDistributionBackend<SIMD4<Double>>.self)
    }

    @inline(__always)
    public static func triangularCDF(
        _ x: SIMD8<Double>, min: SIMD8<Double>, mode: SIMD8<Double>, max: SIMD8<Double>
    ) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: triangularCDF(x.lowHalf, min: min.lowHalf, mode: mode.lowHalf, max: max.lowHalf),
            highHalf: triangularCDF(x.highHalf, min: min.highHalf, mode: mode.highHalf, max: max.highHalf)
        )
    }

    public static func triangularInvCDF(
        u: SIMD2<Double>, min: SIMD2<Double>, mode: SIMD2<Double>, max: SIMD2<Double>
    ) -> SIMD2<Double> {
        guardUnit(
            u,
            DistributionRecipes.triangularInvCDF(
                u: u, min: min, mode: mode, max: max, using: SIMDDistributionBackend<SIMD2<Double>>.self))
    }

    @inline(__always)
    public static func triangularInvCDF(
        u: SIMD4<Double>, min: SIMD4<Double>, mode: SIMD4<Double>, max: SIMD4<Double>
    ) -> SIMD4<Double> {
        guardUnit(
            u,
            DistributionRecipes.triangularInvCDF(
                u: u, min: min, mode: mode, max: max, using: SIMDDistributionBackend<SIMD4<Double>>.self))
    }

    @inline(__always)
    public static func triangularInvCDF(
        u: SIMD8<Double>, min: SIMD8<Double>, mode: SIMD8<Double>, max: SIMD8<Double>
    ) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: triangularInvCDF(u: u.lowHalf, min: min.lowHalf, mode: mode.lowHalf, max: max.lowHalf),
            highHalf: triangularInvCDF(u: u.highHalf, min: min.highHalf, mode: mode.highHalf, max: max.highHalf)
        )
    }

    // MARK: PERT

    public static func pert(
        min: SIMD2<Double>, mode: SIMD2<Double>, max: SIMD2<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        var b = SIMDDistributionBackend<SIMD2<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.pertSample(min: min, mode: mode, max: max, using: &b)
    }

    @inline(__always)
    public static func pert(
        min: SIMD4<Double>, mode: SIMD4<Double>, max: SIMD4<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        var b = SIMDDistributionBackend<SIMD4<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.pertSample(min: min, mode: mode, max: max, using: &b)
    }

    @inline(__always)
    public static func pert(
        min: SIMD8<Double>, mode: SIMD8<Double>, max: SIMD8<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: pert(min: min.lowHalf, mode: mode.lowHalf, max: max.lowHalf, using: &rng),
            highHalf: pert(min: min.highHalf, mode: mode.highHalf, max: max.highHalf, using: &rng)
        )
    }

    public static func pertCDF(
        _ x: SIMD2<Double>, min: SIMD2<Double>, mode: SIMD2<Double>, max: SIMD2<Double>
    ) -> SIMD2<Double> {
        DistributionRecipes.pertCDF(
            x, min: min, mode: mode, max: max, using: SIMDDistributionBackend<SIMD2<Double>>.self)
    }

    @inline(__always)
    public static func pertCDF(
        _ x: SIMD4<Double>, min: SIMD4<Double>, mode: SIMD4<Double>, max: SIMD4<Double>
    ) -> SIMD4<Double> {
        DistributionRecipes.pertCDF(
            x, min: min, mode: mode, max: max, using: SIMDDistributionBackend<SIMD4<Double>>.self)
    }

    @inline(__always)
    public static func pertCDF(
        _ x: SIMD8<Double>, min: SIMD8<Double>, mode: SIMD8<Double>, max: SIMD8<Double>
    ) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: pertCDF(x.lowHalf, min: min.lowHalf, mode: mode.lowHalf, max: max.lowHalf),
            highHalf: pertCDF(x.highHalf, min: min.highHalf, mode: mode.highHalf, max: max.highHalf)
        )
    }

    public static func pertInvCDF(
        u: SIMD2<Double>, min: SIMD2<Double>, mode: SIMD2<Double>, max: SIMD2<Double>
    ) -> SIMD2<Double> {
        guardUnit(
            u,
            DistributionRecipes.pertInvCDF(
                u: u, min: min, mode: mode, max: max, using: SIMDDistributionBackend<SIMD2<Double>>.self))
    }

    @inline(__always)
    public static func pertInvCDF(
        u: SIMD4<Double>, min: SIMD4<Double>, mode: SIMD4<Double>, max: SIMD4<Double>
    ) -> SIMD4<Double> {
        guardUnit(
            u,
            DistributionRecipes.pertInvCDF(
                u: u, min: min, mode: mode, max: max, using: SIMDDistributionBackend<SIMD4<Double>>.self))
    }

    @inline(__always)
    public static func pertInvCDF(
        u: SIMD8<Double>, min: SIMD8<Double>, mode: SIMD8<Double>, max: SIMD8<Double>
    ) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: pertInvCDF(u: u.lowHalf, min: min.lowHalf, mode: mode.lowHalf, max: max.lowHalf),
            highHalf: pertInvCDF(u: u.highHalf, min: min.highHalf, mode: mode.highHalf, max: max.highHalf)
        )
    }

    // MARK: LogNormal

    public static func logNormal(
        mu: SIMD2<Double>, sigma: SIMD2<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        var b = SIMDDistributionBackend<SIMD2<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.logNormalSample(mu: mu, sigma: sigma, using: &b)
    }

    @inline(__always)
    public static func logNormal(
        mu: SIMD4<Double>, sigma: SIMD4<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        var b = SIMDDistributionBackend<SIMD4<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.logNormalSample(mu: mu, sigma: sigma, using: &b)
    }

    @inline(__always)
    public static func logNormal(
        mu: SIMD8<Double>, sigma: SIMD8<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: logNormal(mu: mu.lowHalf, sigma: sigma.lowHalf, using: &rng),
            highHalf: logNormal(mu: mu.highHalf, sigma: sigma.highHalf, using: &rng)
        )
    }

    public static func logNormalCDF(_ x: SIMD2<Double>, mu: SIMD2<Double>, sigma: SIMD2<Double>) -> SIMD2<Double> {
        DistributionRecipes.logNormalCDF(x, mu: mu, sigma: sigma, using: SIMDDistributionBackend<SIMD2<Double>>.self)
    }

    @inline(__always)
    public static func logNormalCDF(_ x: SIMD4<Double>, mu: SIMD4<Double>, sigma: SIMD4<Double>) -> SIMD4<Double> {
        DistributionRecipes.logNormalCDF(x, mu: mu, sigma: sigma, using: SIMDDistributionBackend<SIMD4<Double>>.self)
    }

    @inline(__always)
    public static func logNormalCDF(_ x: SIMD8<Double>, mu: SIMD8<Double>, sigma: SIMD8<Double>) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: logNormalCDF(x.lowHalf, mu: mu.lowHalf, sigma: sigma.lowHalf),
            highHalf: logNormalCDF(x.highHalf, mu: mu.highHalf, sigma: sigma.highHalf)
        )
    }

    public static func logNormalInvCDF(u: SIMD2<Double>, mu: SIMD2<Double>, sigma: SIMD2<Double>) -> SIMD2<Double> {
        guardUnit(
            u,
            DistributionRecipes.logNormalInvCDF(
                u: u, mu: mu, sigma: sigma, using: SIMDDistributionBackend<SIMD2<Double>>.self))
    }

    @inline(__always)
    public static func logNormalInvCDF(u: SIMD4<Double>, mu: SIMD4<Double>, sigma: SIMD4<Double>) -> SIMD4<Double> {
        guardUnit(
            u,
            DistributionRecipes.logNormalInvCDF(
                u: u, mu: mu, sigma: sigma, using: SIMDDistributionBackend<SIMD4<Double>>.self))
    }

    @inline(__always)
    public static func logNormalInvCDF(u: SIMD8<Double>, mu: SIMD8<Double>, sigma: SIMD8<Double>) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: logNormalInvCDF(u: u.lowHalf, mu: mu.lowHalf, sigma: sigma.lowHalf),
            highHalf: logNormalInvCDF(u: u.highHalf, mu: mu.highHalf, sigma: sigma.highHalf)
        )
    }

    // MARK: StudentT

    public static func studentT(
        df: SIMD2<Double>, loc: SIMD2<Double> = .zero, scale: SIMD2<Double> = SIMD2(repeating: 1.0),
        using rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        var b = SIMDDistributionBackend<SIMD2<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.studentTSample(df: df, loc: loc, scale: scale, using: &b)
    }

    @inline(__always)
    public static func studentT(
        df: SIMD4<Double>, loc: SIMD4<Double> = .zero, scale: SIMD4<Double> = SIMD4(repeating: 1.0),
        using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        var b = SIMDDistributionBackend<SIMD4<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.studentTSample(df: df, loc: loc, scale: scale, using: &b)
    }

    @inline(__always)
    public static func studentT(
        df: SIMD8<Double>, loc: SIMD8<Double> = .zero, scale: SIMD8<Double> = SIMD8(repeating: 1.0),
        using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: studentT(df: df.lowHalf, loc: loc.lowHalf, scale: scale.lowHalf, using: &rng),
            highHalf: studentT(df: df.highHalf, loc: loc.highHalf, scale: scale.highHalf, using: &rng)
        )
    }

    public static func studentTCDF(
        _ x: SIMD2<Double>, df: SIMD2<Double>, loc: SIMD2<Double> = .zero, scale: SIMD2<Double> = SIMD2(repeating: 1.0)
    ) -> SIMD2<Double> {
        DistributionRecipes.studentTCDF(
            x, df: df, loc: loc, scale: scale, using: SIMDDistributionBackend<SIMD2<Double>>.self)
    }

    @inline(__always)
    public static func studentTCDF(
        _ x: SIMD4<Double>, df: SIMD4<Double>, loc: SIMD4<Double> = .zero, scale: SIMD4<Double> = SIMD4(repeating: 1.0)
    ) -> SIMD4<Double> {
        DistributionRecipes.studentTCDF(
            x, df: df, loc: loc, scale: scale, using: SIMDDistributionBackend<SIMD4<Double>>.self)
    }

    @inline(__always)
    public static func studentTCDF(
        _ x: SIMD8<Double>, df: SIMD8<Double>, loc: SIMD8<Double> = .zero, scale: SIMD8<Double> = SIMD8(repeating: 1.0)
    ) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: studentTCDF(x.lowHalf, df: df.lowHalf, loc: loc.lowHalf, scale: scale.lowHalf),
            highHalf: studentTCDF(x.highHalf, df: df.highHalf, loc: loc.highHalf, scale: scale.highHalf)
        )
    }

    public static func studentTInvCDF(
        u: SIMD2<Double>, df: SIMD2<Double>, loc: SIMD2<Double> = .zero, scale: SIMD2<Double> = SIMD2(repeating: 1.0)
    ) -> SIMD2<Double> {
        guardUnit(
            u,
            DistributionRecipes.studentTInvCDF(
                u: u, df: df, loc: loc, scale: scale, using: SIMDDistributionBackend<SIMD2<Double>>.self))
    }

    @inline(__always)
    public static func studentTInvCDF(
        u: SIMD4<Double>, df: SIMD4<Double>, loc: SIMD4<Double> = .zero, scale: SIMD4<Double> = SIMD4(repeating: 1.0)
    ) -> SIMD4<Double> {
        guardUnit(
            u,
            DistributionRecipes.studentTInvCDF(
                u: u, df: df, loc: loc, scale: scale, using: SIMDDistributionBackend<SIMD4<Double>>.self))
    }

    @inline(__always)
    public static func studentTInvCDF(
        u: SIMD8<Double>, df: SIMD8<Double>, loc: SIMD8<Double> = .zero, scale: SIMD8<Double> = SIMD8(repeating: 1.0)
    ) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: studentTInvCDF(u: u.lowHalf, df: df.lowHalf, loc: loc.lowHalf, scale: scale.lowHalf),
            highHalf: studentTInvCDF(u: u.highHalf, df: df.highHalf, loc: loc.highHalf, scale: scale.highHalf)
        )
    }

    // MARK: Beta

    public static func beta(
        alpha: SIMD2<Double>, beta: SIMD2<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        var b = SIMDDistributionBackend<SIMD2<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.betaSample(alpha: alpha, beta: beta, using: &b)
    }

    @inline(__always)
    public static func beta(
        alpha: SIMD4<Double>, beta: SIMD4<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        var b = SIMDDistributionBackend<SIMD4<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.betaSample(alpha: alpha, beta: beta, using: &b)
    }

    @inline(__always)
    public static func beta(
        alpha: SIMD8<Double>, beta: SIMD8<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: Self.beta(alpha: alpha.lowHalf, beta: beta.lowHalf, using: &rng),
            highHalf: Self.beta(alpha: alpha.highHalf, beta: beta.highHalf, using: &rng)
        )
    }

    public static func betaCDF(_ x: SIMD2<Double>, alpha: SIMD2<Double>, beta: SIMD2<Double>) -> SIMD2<Double> {
        DistributionRecipes.betaCDF(x, alpha: alpha, beta: beta, using: SIMDDistributionBackend<SIMD2<Double>>.self)
    }

    @inline(__always)
    public static func betaCDF(_ x: SIMD4<Double>, alpha: SIMD4<Double>, beta: SIMD4<Double>) -> SIMD4<Double> {
        DistributionRecipes.betaCDF(x, alpha: alpha, beta: beta, using: SIMDDistributionBackend<SIMD4<Double>>.self)
    }

    @inline(__always)
    public static func betaCDF(_ x: SIMD8<Double>, alpha: SIMD8<Double>, beta: SIMD8<Double>) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: Self.betaCDF(x.lowHalf, alpha: alpha.lowHalf, beta: beta.lowHalf),
            highHalf: Self.betaCDF(x.highHalf, alpha: alpha.highHalf, beta: beta.highHalf)
        )
    }

    // MARK: Gamma

    public static func gamma(
        shape: SIMD2<Double>, scale: SIMD2<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        var b = SIMDDistributionBackend<SIMD2<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.gammaSample(shape: shape, scale: scale, using: &b)
    }

    @inline(__always)
    public static func gamma(
        shape: SIMD4<Double>, scale: SIMD4<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        var b = SIMDDistributionBackend<SIMD4<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.gammaSample(shape: shape, scale: scale, using: &b)
    }

    @inline(__always)
    public static func gamma(
        shape: SIMD8<Double>, scale: SIMD8<Double>, using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: gamma(shape: shape.lowHalf, scale: scale.lowHalf, using: &rng),
            highHalf: gamma(shape: shape.highHalf, scale: scale.highHalf, using: &rng)
        )
    }

    public static func gammaCDF(_ x: SIMD2<Double>, shape: SIMD2<Double>, scale: SIMD2<Double>) -> SIMD2<Double> {
        DistributionRecipes.gammaCDF(x, shape: shape, scale: scale, using: SIMDDistributionBackend<SIMD2<Double>>.self)
    }

    @inline(__always)
    public static func gammaCDF(_ x: SIMD4<Double>, shape: SIMD4<Double>, scale: SIMD4<Double>) -> SIMD4<Double> {
        DistributionRecipes.gammaCDF(x, shape: shape, scale: scale, using: SIMDDistributionBackend<SIMD4<Double>>.self)
    }

    @inline(__always)
    public static func gammaCDF(_ x: SIMD8<Double>, shape: SIMD8<Double>, scale: SIMD8<Double>) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: gammaCDF(x.lowHalf, shape: shape.lowHalf, scale: scale.lowHalf),
            highHalf: gammaCDF(x.highHalf, shape: shape.highHalf, scale: scale.highHalf)
        )
    }

    public static func gammaInvCDF(u: SIMD2<Double>, shape: SIMD2<Double>, scale: SIMD2<Double>) -> SIMD2<Double> {
        guardUnit(
            u,
            DistributionRecipes.gammaInvCDF(
                u: u, shape: shape, scale: scale, using: SIMDDistributionBackend<SIMD2<Double>>.self))
    }

    @inline(__always)
    public static func gammaInvCDF(u: SIMD4<Double>, shape: SIMD4<Double>, scale: SIMD4<Double>) -> SIMD4<Double> {
        guardUnit(
            u,
            DistributionRecipes.gammaInvCDF(
                u: u, shape: shape, scale: scale, using: SIMDDistributionBackend<SIMD4<Double>>.self))
    }

    @inline(__always)
    public static func gammaInvCDF(u: SIMD8<Double>, shape: SIMD8<Double>, scale: SIMD8<Double>) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: gammaInvCDF(u: u.lowHalf, shape: shape.lowHalf, scale: scale.lowHalf),
            highHalf: gammaInvCDF(u: u.highHalf, shape: shape.highHalf, scale: scale.highHalf)
        )
    }

    // MARK: Exponential

    public static func exponential(rate: SIMD2<Double>, using rng: inout DualXoshiro256StarStar) -> SIMD2<Double> {
        var b = SIMDDistributionBackend<SIMD2<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.exponentialSample(rate: rate, using: &b)
    }

    @inline(__always)
    public static func exponential(rate: SIMD4<Double>, using rng: inout DualXoshiro256StarStar) -> SIMD4<Double> {
        var b = SIMDDistributionBackend<SIMD4<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.exponentialSample(rate: rate, using: &b)
    }

    @inline(__always)
    public static func exponential(rate: SIMD8<Double>, using rng: inout DualXoshiro256StarStar) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: exponential(rate: rate.lowHalf, using: &rng),
            highHalf: exponential(rate: rate.highHalf, using: &rng)
        )
    }

    public static func exponentialCDF(_ x: SIMD2<Double>, rate: SIMD2<Double>) -> SIMD2<Double> {
        DistributionRecipes.exponentialCDF(x, rate: rate, using: SIMDDistributionBackend<SIMD2<Double>>.self)
    }

    @inline(__always)
    public static func exponentialCDF(_ x: SIMD4<Double>, rate: SIMD4<Double>) -> SIMD4<Double> {
        DistributionRecipes.exponentialCDF(x, rate: rate, using: SIMDDistributionBackend<SIMD4<Double>>.self)
    }

    @inline(__always)
    public static func exponentialCDF(_ x: SIMD8<Double>, rate: SIMD8<Double>) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: exponentialCDF(x.lowHalf, rate: rate.lowHalf),
            highHalf: exponentialCDF(x.highHalf, rate: rate.highHalf)
        )
    }

    public static func exponentialInvCDF(u: SIMD2<Double>, rate: SIMD2<Double>) -> SIMD2<Double> {
        guardUnit(
            u,
            DistributionRecipes.exponentialInvCDF(u: u, rate: rate, using: SIMDDistributionBackend<SIMD2<Double>>.self))
    }

    @inline(__always)
    public static func exponentialInvCDF(u: SIMD4<Double>, rate: SIMD4<Double>) -> SIMD4<Double> {
        guardUnit(
            u,
            DistributionRecipes.exponentialInvCDF(u: u, rate: rate, using: SIMDDistributionBackend<SIMD4<Double>>.self))
    }

    @inline(__always)
    public static func exponentialInvCDF(u: SIMD8<Double>, rate: SIMD8<Double>) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: exponentialInvCDF(u: u.lowHalf, rate: rate.lowHalf),
            highHalf: exponentialInvCDF(u: u.highHalf, rate: rate.highHalf)
        )
    }

    // MARK: Dirichlet

    public static func dirichlet(
        alphas: [SIMD2<Double>], using rng: inout DualXoshiro256StarStar
    ) -> [SIMD2<Double>] {
        var b = SIMDDistributionBackend<SIMD2<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.dirichletSample(alphas: alphas, using: &b)
    }

    public static func dirichlet(
        alphas: [SIMD4<Double>], using rng: inout DualXoshiro256StarStar
    ) -> [SIMD4<Double>] {
        var b = SIMDDistributionBackend<SIMD4<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.dirichletSample(alphas: alphas, using: &b)
    }

    public static func dirichlet(
        alphas: [SIMD8<Double>], using rng: inout DualXoshiro256StarStar
    ) -> [SIMD8<Double>] {
        var b = SIMDDistributionBackend<SIMD8<Double>>(rng: rng)
        defer { rng = b.rng }
        return DistributionRecipes.dirichletSample(alphas: alphas, using: &b)
    }
}
