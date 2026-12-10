// MARK: - Continuous & Multivariate Distribution Recipes (Transparent Tagless-Final)

/// Single-source-of-truth transparent formulas for every distribution in `DistributionID`.
public enum DistributionRecipes {}

extension DistributionRecipes {
    @inline(__always) @inlinable
    static func clampOpenUnit<B: DistributionBackend>(_ u: B.Value, using _: B.Type) -> B.Value {
        B.clamp(u, min: B.constant(1.0e-15), max: B.constant(1.0 - 1.0e-15))
    }

    @inline(__always) @inlinable
    static func clampClosedUnit<B: DistributionBackend>(_ u: B.Value, using _: B.Type) -> B.Value {
        B.clamp(u, min: B.constant(0.0), max: B.constant(1.0))
    }

    @inline(__always) @inlinable
    static func isFinitePositive<B: DistributionBackend>(_ x: B.Value, using _: B.Type) -> B.Mask {
        B.and(B.greaterThan(x, B.constant(0.0)), B.isFinite(x))
    }

    @inline(__always) @inlinable
    static func isFiniteNonNegative<B: DistributionBackend>(_ x: B.Value, using _: B.Type) -> B.Mask {
        B.and(B.greaterThanOrEqual(x, B.constant(0.0)), B.isFinite(x))
    }

    // MARK: - Uniform(min, max)

    @inline(__always) @inlinable
    public static func uniformSample<B: DistributionBackend>(
        min: B.Value,
        max: B.Value,
        using backend: inout B
    ) -> B.Value {
        uniformFromUniform(min: min, max: max, drawUniform: { backend.drawUniform01() }, using: B.self)
    }

    @inline(__always) @inlinable
    static func uniformFromUniform<B: DistributionBackend>(
        min: B.Value,
        max: B.Value,
        drawUniform: () -> B.Value,
        using _: B.Type
    ) -> B.Value {
        let minConst = B.constantValue(of: min)
        let maxConst = B.constantValue(of: max)
        if let lo = minConst { precondition(lo.isFinite, "Uniform requires finite min") }
        if let hi = maxConst { precondition(hi.isFinite, "Uniform requires finite max") }
        if let lo = minConst, let hi = maxConst {
            precondition(lo <= hi, "Uniform requires min <= max")
            if lo == hi { return min }
            let u = drawUniform()
            return B.add(min, B.mul(u, B.sub(max, min)))
        }
        let u = drawUniform()
        let valid = B.and(B.and(B.isFinite(min), B.isFinite(max)), B.lessThanOrEqual(min, max))
        return B.select(valid, then: B.add(min, B.mul(u, B.sub(max, min))), else: B.constant(.nan))
    }

    @inline(__always) @inlinable
    public static func uniformCDF<B: DistributionBackend>(
        _ x: B.Value,
        min: B.Value,
        max: B.Value,
        using _: B.Type
    ) -> B.Value {
        let valid = B.and(B.and(B.isFinite(min), B.isFinite(max)), B.lessThanOrEqual(min, max))
        let nonDegenerate = B.greaterThan(max, min)
        let safeSpan = B.select(nonDegenerate, then: B.sub(max, min), else: B.constant(1.0))
        let ratio = clampClosedUnit(B.div(B.sub(x, min), safeSpan), using: B.self)
        let degen = B.select(B.lessThan(x, min), then: B.constant(0.0), else: B.constant(1.0))
        let raw = B.select(nonDegenerate, then: ratio, else: degen)
        return B.select(B.and(valid, B.not(B.not(B.equal(x, x)))), then: raw, else: B.constant(.nan))
    }

    @inline(__always) @inlinable
    public static func uniformInvCDF<B: DistributionBackend>(
        u: B.Value,
        min: B.Value,
        max: B.Value,
        using _: B.Type
    ) -> B.Value {
        let safeU = clampClosedUnit(u, using: B.self)
        return uniformFromUniform(min: min, max: max, drawUniform: { safeU }, using: B.self)
    }

    // MARK: - Normal(mean, std)

    @inline(__always) @inlinable
    public static func normalSample<B: DistributionBackend>(
        mean: B.Value,
        std: B.Value,
        using backend: inout B
    ) -> B.Value {
        normalFromStandardNormal(
            mean: mean, std: std, drawNormal: { backend.drawStandardNormal() }, using: B.self)
    }

    @inline(__always) @inlinable
    public static func normalFromStandardNormal<B: DistributionBackend>(
        mean: B.Value,
        std: B.Value,
        drawNormal: () -> B.Value,
        using _: B.Type
    ) -> B.Value {
        if let meanVal = B.constantValue(of: mean) {
            precondition(meanVal.isFinite, "Normal requires finite mean")
        }
        if let stdVal = B.constantValue(of: std) {
            precondition(stdVal.isFinite && stdVal >= 0.0, "Normal requires finite std >= 0")
            if stdVal == 0.0 { return mean }
            let z = drawNormal()
            return B.add(mean, B.mul(z, std))
        }
        let z = drawNormal()
        let valid = B.and(B.isFinite(mean), isFiniteNonNegative(std, using: B.self))
        return B.select(valid, then: B.add(mean, B.mul(z, std)), else: B.constant(.nan))
    }

    /// Evaluates the standard normal CDF `Phi(x) = 0.5 * erfc(-x / sqrt(2))`.
    @inline(__always) @inlinable
    public static func standardNormalCDF<B: DistributionBackend>(
        _ x: B.Value,
        using _: B.Type
    ) -> B.Value {
        B.normalCDF(x)
    }

    @inline(__always) @inlinable
    public static func normalCDF<B: DistributionBackend>(
        _ x: B.Value,
        mean: B.Value,
        std: B.Value,
        using _: B.Type
    ) -> B.Value {
        let valid = B.and(B.isFinite(mean), isFiniteNonNegative(std, using: B.self))
        let nonZero = B.greaterThan(std, B.constant(0.0))
        let safeStd = B.select(nonZero, then: std, else: B.constant(1.0))
        let cont = standardNormalCDF(B.div(B.sub(x, mean), safeStd), using: B.self)
        let degen = B.select(B.lessThan(x, mean), then: B.constant(0.0), else: B.constant(1.0))
        let raw = B.select(nonZero, then: cont, else: degen)
        return B.select(B.and(valid, B.equal(x, x)), then: raw, else: B.constant(.nan))
    }

    @inline(__always) @inlinable
    public static func normalInvCDF<B: DistributionBackend>(
        u: B.Value,
        mean: B.Value,
        std: B.Value,
        using _: B.Type
    ) -> B.Value {
        let safeU = clampOpenUnit(u, using: B.self)
        return normalFromStandardNormal(
            mean: mean, std: std, drawNormal: { B.standardNormalInvCDF(safeU) }, using: B.self)
    }

    // MARK: - Triangular(min, mode, max)

    @inline(__always) @inlinable
    public static func triangularSample<B: DistributionBackend>(
        min: B.Value,
        mode: B.Value,
        max: B.Value,
        using backend: inout B
    ) -> B.Value {
        triangularFromUniform(
            min: min, mode: mode, max: max, drawUniform: { backend.drawUniform01() }, using: B.self)
    }

    @inline(__always) @inlinable
    static func triangularFromUniform<B: DistributionBackend>(
        min: B.Value,
        mode: B.Value,
        max: B.Value,
        drawUniform: () -> B.Value,
        using _: B.Type
    ) -> B.Value {
        let minConst = B.constantValue(of: min)
        let modeConst = B.constantValue(of: mode)
        let maxConst = B.constantValue(of: max)
        if let lo = minConst { precondition(lo.isFinite, "Triangular requires finite min") }
        if let md = modeConst { precondition(md.isFinite, "Triangular requires finite mode") }
        if let hi = maxConst { precondition(hi.isFinite, "Triangular requires finite max") }
        if let lo = minConst, let md = modeConst, let hi = maxConst {
            precondition(lo <= md && md <= hi, "Triangular requires min <= mode <= max")
            if lo == hi { return min }
            let range = B.sub(max, min)
            let leftSpan = B.sub(mode, min)
            let rightSpan = B.sub(max, mode)
            let f = B.div(leftSpan, range)
            let u = drawUniform()
            let isLeft = B.lessThan(u, f)
            let span = B.select(isLeft, then: leftSpan, else: rightSpan)
            let prob = B.select(isLeft, then: u, else: B.sub(B.constant(1.0), u))
            let offset = B.sqrt(B.max(B.mul(prob, B.mul(range, span)), B.constant(0.0)))
            return B.select(isLeft, then: B.add(min, offset), else: B.sub(max, offset))
        }

        let finiteParams = B.and(B.isFinite(min), B.and(B.isFinite(mode), B.isFinite(max)))
        let valid = B.and(finiteParams, B.and(B.lessThanOrEqual(min, mode), B.lessThanOrEqual(mode, max)))
        let nonDegenerate = B.greaterThan(max, min)
        let safeCond = B.and(valid, nonDegenerate)
        let safeRange = B.select(safeCond, then: B.sub(max, min), else: B.constant(1.0))
        let leftSpan = B.sub(mode, min)
        let rightSpan = B.sub(max, mode)
        let f = B.select(safeCond, then: B.div(leftSpan, safeRange), else: B.constant(0.5))

        let u = drawUniform()
        let isLeft = B.lessThan(u, f)
        let span = B.select(safeCond, then: B.select(isLeft, then: leftSpan, else: rightSpan), else: B.constant(1.0))
        let prob = B.select(isLeft, then: u, else: B.sub(B.constant(1.0), u))
        let offset = B.sqrt(B.max(B.mul(prob, B.mul(safeRange, span)), B.constant(0.0)))
        let sampled = B.select(isLeft, then: B.add(min, offset), else: B.sub(max, offset))
        return B.select(valid, then: B.select(nonDegenerate, then: sampled, else: min), else: B.constant(.nan))
    }

    @inline(__always) @inlinable
    public static func triangularCDF<B: DistributionBackend>(
        _ x: B.Value,
        min: B.Value,
        mode: B.Value,
        max: B.Value,
        using _: B.Type
    ) -> B.Value {
        let finiteParams = B.and(B.isFinite(min), B.and(B.isFinite(mode), B.isFinite(max)))
        let valid = B.and(
            B.and(finiteParams, B.equal(x, x)),
            B.and(B.lessThanOrEqual(min, mode), B.lessThanOrEqual(mode, max))
        )
        let nonDegenerate = B.greaterThan(max, min)
        let safeRange = B.select(nonDegenerate, then: B.sub(max, min), else: B.constant(1.0))
        let safeLeftSpan = B.max(B.sub(mode, min), B.constant(1.0e-300))
        let safeRightSpan = B.max(B.sub(max, mode), B.constant(1.0e-300))
        let dxMin = B.sub(x, min)
        let dxMax = B.sub(max, x)
        let leftVal = B.div(B.mul(dxMin, dxMin), B.mul(safeRange, safeLeftSpan))
        let rightVal = B.sub(B.constant(1.0), B.div(B.mul(dxMax, dxMax), B.mul(safeRange, safeRightSpan)))
        let mid = B.select(B.lessThan(x, mode), then: leftVal, else: rightVal)
        let inRange = B.select(B.greaterThanOrEqual(x, max), then: B.constant(1.0), else: mid)
        let cont = B.select(B.lessThanOrEqual(x, min), then: B.constant(0.0), else: inRange)
        let degen = B.select(B.lessThan(x, min), then: B.constant(0.0), else: B.constant(1.0))
        return B.select(valid, then: B.select(nonDegenerate, then: cont, else: degen), else: B.constant(.nan))
    }

    @inline(__always) @inlinable
    public static func triangularInvCDF<B: DistributionBackend>(
        u: B.Value,
        min: B.Value,
        mode: B.Value,
        max: B.Value,
        using _: B.Type
    ) -> B.Value {
        let safeU = clampClosedUnit(u, using: B.self)
        return triangularFromUniform(min: min, mode: mode, max: max, drawUniform: { safeU }, using: B.self)
    }

    // MARK: - PERT(min, mode, max)

    @inline(__always) @inlinable
    public static func pertSample<B: DistributionBackend>(
        min: B.Value,
        mode: B.Value,
        max: B.Value,
        using backend: inout B
    ) -> B.Value {
        let minConst = B.constantValue(of: min)
        let modeConst = B.constantValue(of: mode)
        let maxConst = B.constantValue(of: max)
        if let lo = minConst { precondition(lo.isFinite, "Pert requires finite min") }
        if let md = modeConst { precondition(md.isFinite, "Pert requires finite mode") }
        if let hi = maxConst { precondition(hi.isFinite, "Pert requires finite max") }
        if let lo = minConst, let md = modeConst, let hi = maxConst {
            precondition(lo <= md && md <= hi, "Pert requires min <= mode <= max")
            if lo == hi { return min }
            let scale = B.sub(max, min)
            let alpha = B.add(B.constant(1.0), B.mul(B.constant(4.0), B.div(B.sub(mode, min), scale)))
            let beta = B.add(B.constant(1.0), B.mul(B.constant(4.0), B.div(B.sub(max, mode), scale)))
            let g1 = backend.drawStandardGamma(shape: alpha)
            let g2 = backend.drawStandardGamma(shape: beta)
            return B.add(min, B.mul(B.div(g1, B.add(g1, g2)), scale))
        }

        let finiteParams = B.and(B.isFinite(min), B.and(B.isFinite(mode), B.isFinite(max)))
        let valid = B.and(finiteParams, B.and(B.lessThanOrEqual(min, mode), B.lessThanOrEqual(mode, max)))
        let nonDegenerate = B.greaterThan(max, min)
        let safeCond = B.and(valid, nonDegenerate)
        let safeScale = B.select(safeCond, then: B.sub(max, min), else: B.constant(1.0))
        let alpha = B.select(
            safeCond,
            then: B.add(B.constant(1.0), B.mul(B.constant(4.0), B.div(B.sub(mode, min), safeScale))),
            else: B.constant(1.0)
        )
        let beta = B.select(
            safeCond,
            then: B.add(B.constant(1.0), B.mul(B.constant(4.0), B.div(B.sub(max, mode), safeScale))),
            else: B.constant(1.0)
        )
        let g1 = backend.drawStandardGamma(shape: alpha)
        let g2 = backend.drawStandardGamma(shape: beta)
        let sampled = B.add(min, B.mul(B.div(g1, B.add(g1, g2)), B.sub(max, min)))
        return B.select(valid, then: B.select(nonDegenerate, then: sampled, else: min), else: B.constant(.nan))
    }

    @inline(__always) @inlinable
    public static func pertCDF<B: DistributionBackend>(
        _ x: B.Value,
        min: B.Value,
        mode: B.Value,
        max: B.Value,
        using _: B.Type
    ) -> B.Value {
        let finiteParams = B.and(B.isFinite(min), B.and(B.isFinite(mode), B.isFinite(max)))
        let valid = B.and(
            B.and(finiteParams, B.equal(x, x)),
            B.and(B.lessThanOrEqual(min, mode), B.lessThanOrEqual(mode, max))
        )
        let nonDegenerate = B.greaterThan(max, min)
        let safeScale = B.select(nonDegenerate, then: B.sub(max, min), else: B.constant(1.0))
        let alpha = B.add(B.constant(1.0), B.mul(B.constant(4.0), B.div(B.sub(mode, min), safeScale)))
        let beta = B.add(B.constant(1.0), B.mul(B.constant(4.0), B.div(B.sub(max, mode), safeScale)))
        let scaledX = clampClosedUnit(B.div(B.sub(x, min), safeScale), using: B.self)
        let cont = B.regularizedIncompleteBeta(x: scaledX, alpha: alpha, beta: beta)
        let degen = B.select(B.lessThan(x, min), then: B.constant(0.0), else: B.constant(1.0))
        return B.select(valid, then: B.select(nonDegenerate, then: cont, else: degen), else: B.constant(.nan))
    }

    @inline(__always) @inlinable
    public static func pertInvCDF<B: DistributionBackend>(
        u: B.Value,
        min: B.Value,
        mode: B.Value,
        max: B.Value,
        using _: B.Type
    ) -> B.Value {
        let safeU = clampClosedUnit(u, using: B.self)
        let minConst = B.constantValue(of: min)
        let modeConst = B.constantValue(of: mode)
        let maxConst = B.constantValue(of: max)
        if let lo = minConst { precondition(lo.isFinite, "Pert requires finite min") }
        if let md = modeConst { precondition(md.isFinite, "Pert requires finite mode") }
        if let hi = maxConst { precondition(hi.isFinite, "Pert requires finite max") }
        if let lo = minConst, let md = modeConst, let hi = maxConst {
            precondition(lo <= md && md <= hi, "Pert requires min <= mode <= max")
            if lo == hi { return min }
            let scale = B.sub(max, min)
            let alpha = B.add(B.constant(1.0), B.mul(B.constant(4.0), B.div(B.sub(mode, min), scale)))
            let beta = B.add(B.constant(1.0), B.mul(B.constant(4.0), B.div(B.sub(max, mode), scale)))
            return B.add(min, B.mul(B.betaInvCDF(u: safeU, alpha: alpha, beta: beta), scale))
        }
        let finiteParams = B.and(B.isFinite(min), B.and(B.isFinite(mode), B.isFinite(max)))
        let valid = B.and(finiteParams, B.and(B.lessThanOrEqual(min, mode), B.lessThanOrEqual(mode, max)))
        let nonDegenerate = B.greaterThan(max, min)
        let safeCond = B.and(valid, nonDegenerate)
        let safeScale = B.select(safeCond, then: B.sub(max, min), else: B.constant(1.0))
        let alpha = B.select(
            safeCond,
            then: B.add(B.constant(1.0), B.mul(B.constant(4.0), B.div(B.sub(mode, min), safeScale))),
            else: B.constant(1.0)
        )
        let beta = B.select(
            safeCond,
            then: B.add(B.constant(1.0), B.mul(B.constant(4.0), B.div(B.sub(max, mode), safeScale))),
            else: B.constant(1.0)
        )
        let b = B.betaInvCDF(u: safeU, alpha: alpha, beta: beta)
        let sampled = B.add(min, B.mul(b, B.sub(max, min)))
        return B.select(valid, then: B.select(nonDegenerate, then: sampled, else: min), else: B.constant(.nan))
    }

    // MARK: - LogNormal(mu, sigma)

    @inline(__always) @inlinable
    public static func logNormalSample<B: DistributionBackend>(
        mu: B.Value,
        sigma: B.Value,
        using backend: inout B
    ) -> B.Value {
        logNormalFromStandardNormal(
            mu: mu, sigma: sigma, drawNormal: { backend.drawStandardNormal() }, using: B.self)
    }

    @inline(__always) @inlinable
    public static func logNormalFromStandardNormal<B: DistributionBackend>(
        mu: B.Value,
        sigma: B.Value,
        drawNormal: () -> B.Value,
        using _: B.Type
    ) -> B.Value {
        if let muVal = B.constantValue(of: mu) {
            precondition(muVal.isFinite, "LogNormal requires finite mu")
        }
        if let sigmaVal = B.constantValue(of: sigma) {
            precondition(sigmaVal.isFinite && sigmaVal >= 0.0, "LogNormal requires finite sigma >= 0")
            if sigmaVal == 0.0 { return B.exp(mu) }
            let z = drawNormal()
            return B.exp(B.add(mu, B.mul(z, sigma)))
        }
        let z = drawNormal()
        let valid = B.and(B.isFinite(mu), isFiniteNonNegative(sigma, using: B.self))
        return B.select(valid, then: B.exp(B.add(mu, B.mul(z, sigma))), else: B.constant(.nan))
    }

    @inline(__always) @inlinable
    public static func logNormalCDF<B: DistributionBackend>(
        _ x: B.Value,
        mu: B.Value,
        sigma: B.Value,
        using _: B.Type
    ) -> B.Value {
        let valid = B.and(B.and(B.isFinite(mu), isFiniteNonNegative(sigma, using: B.self)), B.equal(x, x))
        let posX = B.greaterThan(x, B.constant(0.0))
        let safeX = B.select(posX, then: x, else: B.constant(1.0))
        let nonZero = B.greaterThan(sigma, B.constant(0.0))
        let safeSigma = B.select(nonZero, then: sigma, else: B.constant(1.0))
        let cont = standardNormalCDF(B.div(B.sub(B.log(safeX), mu), safeSigma), using: B.self)
        let degen = B.select(B.lessThan(safeX, B.exp(mu)), then: B.constant(0.0), else: B.constant(1.0))
        let posRes = B.select(nonZero, then: cont, else: degen)
        return B.select(valid, then: B.select(posX, then: posRes, else: B.constant(0.0)), else: B.constant(.nan))
    }

    @inline(__always) @inlinable
    public static func logNormalInvCDF<B: DistributionBackend>(
        u: B.Value,
        mu: B.Value,
        sigma: B.Value,
        using _: B.Type
    ) -> B.Value {
        let safeU = clampOpenUnit(u, using: B.self)
        return logNormalFromStandardNormal(
            mu: mu, sigma: sigma, drawNormal: { B.standardNormalInvCDF(safeU) }, using: B.self)
    }

    // MARK: - StudentT(df, loc, scale)

    @inline(__always) @inlinable
    public static func studentTSample<B: DistributionBackend>(
        df: B.Value,
        loc: B.Value,
        scale: B.Value,
        using backend: inout B
    ) -> B.Value {
        let dfConst = B.constantValue(of: df)
        let locConst = B.constantValue(of: loc)
        let scaleConst = B.constantValue(of: scale)
        if let dfVal = dfConst { precondition(dfVal.isFinite && dfVal > 0.0, "StudentT requires finite df > 0") }
        if let locVal = locConst { precondition(locVal.isFinite, "StudentT requires finite loc") }
        if let scaleVal = scaleConst {
            precondition(scaleVal.isFinite && scaleVal >= 0.0, "StudentT requires finite scale >= 0")
            if scaleVal == 0.0 {
                if dfConst != nil { return loc }
                return B.select(isFinitePositive(df, using: B.self), then: loc, else: B.constant(.nan))
            }
        }
        let validDF = isFinitePositive(df, using: B.self)
        let safeDF = dfConst != nil ? df : B.select(validDF, then: df, else: B.constant(1.0))
        let z = backend.drawStandardNormal()
        let g = backend.drawStandardGamma(shape: B.mul(safeDF, B.constant(0.5)))
        let t = B.div(z, B.sqrt(B.div(B.mul(B.constant(2.0), g), safeDF)))
        let raw = B.add(loc, B.mul(scale, t))
        if dfConst != nil, locConst != nil, scaleConst != nil { return raw }
        let valid = B.and(
            validDF,
            B.and(B.isFinite(loc), isFiniteNonNegative(scale, using: B.self))
        )
        return B.select(valid, then: raw, else: B.constant(.nan))
    }

    @inline(__always) @inlinable
    public static func studentTCDF<B: DistributionBackend>(
        _ x: B.Value,
        df: B.Value,
        loc: B.Value,
        scale: B.Value,
        using _: B.Type
    ) -> B.Value {
        let valid = B.and(
            B.and(isFinitePositive(df, using: B.self), B.equal(x, x)),
            B.and(B.isFinite(loc), isFiniteNonNegative(scale, using: B.self))
        )
        let nonZero = B.greaterThan(scale, B.constant(0.0))
        let safeScale = B.select(nonZero, then: scale, else: B.constant(1.0))
        let safeDF = B.select(isFinitePositive(df, using: B.self), then: df, else: B.constant(1.0))
        let cont = B.studentTCDF(B.div(B.sub(x, loc), safeScale), df: safeDF)
        let degen = B.select(B.lessThan(x, loc), then: B.constant(0.0), else: B.constant(1.0))
        return B.select(valid, then: B.select(nonZero, then: cont, else: degen), else: B.constant(.nan))
    }

    @inline(__always) @inlinable
    public static func studentTInvCDF<B: DistributionBackend>(
        u: B.Value,
        df: B.Value,
        loc: B.Value,
        scale: B.Value,
        using _: B.Type
    ) -> B.Value {
        let dfConst = B.constantValue(of: df)
        let locConst = B.constantValue(of: loc)
        let scaleConst = B.constantValue(of: scale)
        if let dfVal = dfConst { precondition(dfVal.isFinite && dfVal > 0.0, "StudentT requires finite df > 0") }
        if let locVal = locConst { precondition(locVal.isFinite, "StudentT requires finite loc") }
        if let scaleVal = scaleConst {
            precondition(scaleVal.isFinite && scaleVal >= 0.0, "StudentT requires finite scale >= 0")
            if scaleVal == 0.0 {
                if dfConst != nil, locConst != nil { return loc }
                let valid = B.and(isFinitePositive(df, using: B.self), B.isFinite(loc))
                return B.select(valid, then: loc, else: B.constant(.nan))
            }
        }
        let safeU = clampOpenUnit(u, using: B.self)
        let validDF = isFinitePositive(df, using: B.self)
        let safeDF = dfConst != nil ? df : B.select(validDF, then: df, else: B.constant(1.0))
        let halfDF = B.mul(safeDF, B.constant(0.5))
        let d = B.sub(safeU, B.constant(0.5))
        let absD = B.max(d, B.neg(d))
        let q = B.mul(B.constant(2.0), absD)
        let twoTail = B.mul(B.constant(2.0), B.min(safeU, B.sub(B.constant(1.0), safeU)))
        let useZ = B.greaterThan(twoTail, B.exp(B.mul(B.constant(-0.6931471805599453), halfDF)))
        let uArg = B.select(useZ, then: q, else: twoTail)
        let aArg = B.select(useZ, then: B.constant(0.5), else: halfDF)
        let bArg = B.select(useZ, then: halfDF, else: B.constant(0.5))
        let r = B.betaInvCDF(u: uArg, alpha: aArg, beta: bArg)
        let ratio = B.select(
            useZ,
            then: B.div(r, B.sub(B.constant(1.0), r)),
            else: B.div(B.sub(B.constant(1.0), r), r)
        )
        let mag = B.sqrt(B.max(B.mul(safeDF, ratio), B.constant(0.0)))
        let t = B.select(B.greaterThanOrEqual(safeU, B.constant(0.5)), then: mag, else: B.neg(mag))
        let raw = B.add(loc, B.mul(scale, t))
        if dfConst != nil, locConst != nil, scaleConst != nil { return raw }
        let valid = B.and(
            validDF,
            B.and(B.isFinite(loc), isFiniteNonNegative(scale, using: B.self))
        )
        return B.select(valid, then: raw, else: B.constant(.nan))
    }

    // MARK: - Beta(alpha, beta)

    @inline(__always) @inlinable
    public static func betaSample<B: DistributionBackend>(
        alpha: B.Value,
        beta: B.Value,
        using backend: inout B
    ) -> B.Value {
        let alphaConst = B.constantValue(of: alpha)
        let betaConst = B.constantValue(of: beta)
        if let aVal = alphaConst { precondition(aVal.isFinite && aVal > 0.0, "Beta requires finite alpha > 0") }
        if let bVal = betaConst { precondition(bVal.isFinite && bVal > 0.0, "Beta requires finite beta > 0") }
        let valid = B.and(isFinitePositive(alpha, using: B.self), isFinitePositive(beta, using: B.self))
        let safeAlpha = alphaConst != nil ? alpha : B.select(valid, then: alpha, else: B.constant(1.0))
        let safeBeta = betaConst != nil ? beta : B.select(valid, then: beta, else: B.constant(1.0))
        let g1 = backend.drawStandardGamma(shape: safeAlpha)
        let g2 = backend.drawStandardGamma(shape: safeBeta)
        let sampled = B.div(g1, B.add(g1, g2))
        if alphaConst != nil, betaConst != nil { return sampled }
        return B.select(valid, then: sampled, else: B.constant(.nan))
    }

    @inline(__always) @inlinable
    public static func betaCDF<B: DistributionBackend>(
        _ x: B.Value,
        alpha: B.Value,
        beta: B.Value,
        using _: B.Type
    ) -> B.Value {
        B.regularizedIncompleteBeta(x: x, alpha: alpha, beta: beta)
    }

    @inline(__always) @inlinable
    public static func betaInvCDF<B: DistributionBackend>(
        u: B.Value,
        alpha: B.Value,
        beta: B.Value,
        using _: B.Type
    ) -> B.Value {
        let safeU = clampClosedUnit(u, using: B.self)
        let alphaConst = B.constantValue(of: alpha)
        let betaConst = B.constantValue(of: beta)
        if let aVal = alphaConst { precondition(aVal.isFinite && aVal > 0.0, "Beta requires finite alpha > 0") }
        if let bVal = betaConst { precondition(bVal.isFinite && bVal > 0.0, "Beta requires finite beta > 0") }
        let valid = B.and(isFinitePositive(alpha, using: B.self), isFinitePositive(beta, using: B.self))
        let safeAlpha = alphaConst != nil ? alpha : B.select(valid, then: alpha, else: B.constant(1.0))
        let safeBeta = betaConst != nil ? beta : B.select(valid, then: beta, else: B.constant(1.0))
        let sampled = B.betaInvCDF(u: safeU, alpha: safeAlpha, beta: safeBeta)
        if alphaConst != nil, betaConst != nil { return sampled }
        return B.select(valid, then: sampled, else: B.constant(.nan))
    }

    // MARK: - Gamma(shape, scale)

    @inline(__always) @inlinable
    public static func gammaSample<B: DistributionBackend>(
        shape: B.Value,
        scale: B.Value,
        using backend: inout B
    ) -> B.Value {
        let shapeConst = B.constantValue(of: shape)
        let scaleConst = B.constantValue(of: scale)
        if let sVal = shapeConst { precondition(sVal.isFinite && sVal > 0.0, "Gamma requires finite shape > 0") }
        if let scVal = scaleConst { precondition(scVal.isFinite && scVal > 0.0, "Gamma requires finite scale > 0") }
        let valid = B.and(isFinitePositive(shape, using: B.self), isFinitePositive(scale, using: B.self))
        let safeShape = shapeConst != nil ? shape : B.select(valid, then: shape, else: B.constant(1.0))
        let g = backend.drawStandardGamma(shape: safeShape)
        let sampled = B.mul(g, scale)
        if shapeConst != nil, scaleConst != nil { return sampled }
        return B.select(valid, then: sampled, else: B.constant(.nan))
    }

    @inline(__always) @inlinable
    public static func gammaCDF<B: DistributionBackend>(
        _ x: B.Value,
        shape: B.Value,
        scale: B.Value,
        using _: B.Type
    ) -> B.Value {
        let valid = B.and(
            B.and(isFinitePositive(shape, using: B.self), isFinitePositive(scale, using: B.self)),
            B.equal(x, x)
        )
        let safeShape = B.select(valid, then: shape, else: B.constant(1.0))
        let safeScale = B.select(valid, then: scale, else: B.constant(1.0))
        let cdfVal = B.regularizedLowerGamma(x: B.div(x, safeScale), shape: safeShape)
        return B.select(valid, then: cdfVal, else: B.constant(.nan))
    }

    @inline(__always) @inlinable
    public static func gammaInvCDF<B: DistributionBackend>(
        u: B.Value,
        shape: B.Value,
        scale: B.Value,
        using _: B.Type
    ) -> B.Value {
        let safeU = clampOpenUnit(u, using: B.self)
        let shapeConst = B.constantValue(of: shape)
        let scaleConst = B.constantValue(of: scale)
        if let sVal = shapeConst { precondition(sVal.isFinite && sVal > 0.0, "Gamma requires finite shape > 0") }
        if let scVal = scaleConst { precondition(scVal.isFinite && scVal > 0.0, "Gamma requires finite scale > 0") }
        let valid = B.and(isFinitePositive(shape, using: B.self), isFinitePositive(scale, using: B.self))
        let safeShape = shapeConst != nil ? shape : B.select(valid, then: shape, else: B.constant(1.0))
        let g = B.gammaInvCDF(u: safeU, shape: safeShape)
        let sampled = B.mul(g, scale)
        if shapeConst != nil, scaleConst != nil { return sampled }
        return B.select(valid, then: sampled, else: B.constant(.nan))
    }

    // MARK: - Exponential(rate)

    @inline(__always) @inlinable
    public static func exponentialSample<B: DistributionBackend>(
        rate: B.Value,
        using backend: inout B
    ) -> B.Value {
        exponentialFromUniform(rate: rate, drawUniform: { backend.drawUniform01() }, using: B.self)
    }

    @inline(__always) @inlinable
    static func exponentialFromUniform<B: DistributionBackend>(
        rate: B.Value,
        drawUniform: () -> B.Value,
        using _: B.Type
    ) -> B.Value {
        let rateConst = B.constantValue(of: rate)
        if let rVal = rateConst { precondition(rVal.isFinite && rVal > 0.0, "Exponential requires finite rate > 0") }
        let u = clampOpenUnit(drawUniform(), using: B.self)
        let sampled = B.div(B.neg(B.log1p(B.neg(u))), rate)
        if rateConst != nil { return sampled }
        return B.select(isFinitePositive(rate, using: B.self), then: sampled, else: B.constant(.nan))
    }

    @inline(__always) @inlinable
    public static func exponentialCDF<B: DistributionBackend>(
        _ x: B.Value,
        rate: B.Value,
        using _: B.Type
    ) -> B.Value {
        let valid = B.and(isFinitePositive(rate, using: B.self), B.equal(x, x))
        let posX = B.greaterThan(x, B.constant(0.0))
        let safeX = B.select(posX, then: x, else: B.constant(0.0))
        let cdfVal = B.neg(B.expm1(B.neg(B.mul(rate, safeX))))
        return B.select(valid, then: B.select(posX, then: cdfVal, else: B.constant(0.0)), else: B.constant(.nan))
    }

    @inline(__always) @inlinable
    public static func exponentialInvCDF<B: DistributionBackend>(
        u: B.Value,
        rate: B.Value,
        using _: B.Type
    ) -> B.Value {
        let safeU = clampOpenUnit(u, using: B.self)
        return exponentialFromUniform(rate: rate, drawUniform: { safeU }, using: B.self)
    }

    // MARK: - Dirichlet(alphas)

    @inline(__always) @inlinable
    public static func dirichletSample<B: DistributionBackend>(
        alphas: [B.Value],
        using backend: inout B
    ) -> [B.Value] {
        precondition(!alphas.isEmpty, "Dirichlet requires at least one concentration parameter")
        var allConstant = true
        for alpha in alphas {
            if let val = B.constantValue(of: alpha) {
                precondition(val.isFinite && val > 0.0, "Dirichlet requires all alphas finite and > 0")
            } else {
                allConstant = false
            }
        }
        if alphas.count == 1 {
            if allConstant { return [B.constant(1.0)] }
            return [B.select(isFinitePositive(alphas[0], using: B.self), then: B.constant(1.0), else: B.constant(.nan))]
        }

        var validCond = isFinitePositive(alphas[0], using: B.self)
        for alpha in alphas.dropFirst() {
            validCond = B.and(validCond, isFinitePositive(alpha, using: B.self))
        }
        var gammas: [B.Value] = []
        gammas.reserveCapacity(alphas.count)
        for alpha in alphas {
            let safeAlpha =
                B.constantValue(of: alpha) != nil
                ? alpha : B.select(validCond, then: alpha, else: B.constant(1.0))
            gammas.append(backend.drawStandardGamma(shape: safeAlpha))
        }
        var total = gammas[0]
        for i in 1..<gammas.count {
            total = B.add(total, gammas[i])
        }
        let invTotal = B.div(B.constant(1.0), total)
        for i in gammas.indices {
            let ratio = B.mul(gammas[i], invTotal)
            gammas[i] = allConstant ? ratio : B.select(validCond, then: ratio, else: B.constant(.nan))
        }
        return gammas
    }
}
