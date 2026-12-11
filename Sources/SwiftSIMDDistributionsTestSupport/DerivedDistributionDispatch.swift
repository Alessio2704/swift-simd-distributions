public import SwiftSIMDDistributions

// MARK: - Derived Distribution Dynamic Dispatch

extension DistributionID {
    public func evaluateDerived(
        isInvCDF: Bool,
        vector: DerivedStatGoldenVector,
        width: EvaluationWidth
    ) -> Double {
        switch (isInvCDF, width) {
        case (false, .scalar):
            evaluateDerivedCDF(vector)

        case (false, .simd(.lanes2)):
            evaluateDerivedCDF2([vector, vector])[0]

        case (false, .simd(.lanes4)):
            evaluateDerivedCDF4(Array(repeating: vector, count: 4))[0]

        case (false, .simd(.lanes8)):
            evaluateDerivedCDF8(Array(repeating: vector, count: 8))[0]

        case (true, .scalar):
            evaluateDerivedInvCDF(vector)

        case (true, .simd(.lanes2)):
            evaluateDerivedInvCDF2([vector, vector])[0]

        case (true, .simd(.lanes4)):
            evaluateDerivedInvCDF4(Array(repeating: vector, count: 4))[0]

        case (true, .simd(.lanes8)):
            evaluateDerivedInvCDF8(Array(repeating: vector, count: 8))[0]
        }
    }

    public func evaluateDerivedCDF(_ vector: DerivedStatGoldenVector) -> Double {
        let a = vector.args
        switch self {
        case .uniform: return SIMDDistributions.uniformCDF(a[0], min: a[1], max: a[2])

        case .normal: return SIMDDistributions.normalCDF(a[0], mean: a[1], std: a[2])

        case .triangular: return SIMDDistributions.triangularCDF(a[0], min: a[1], mode: a[2], max: a[3])

        case .pert: return SIMDDistributions.pertCDF(a[0], min: a[1], mode: a[2], max: a[3])

        case .logNormal: return SIMDDistributions.logNormalCDF(a[0], mu: a[1], sigma: a[2])

        case .studentT: return SIMDDistributions.studentTCDF(a[0], df: a[1], loc: a[2], scale: a[3])

        case .beta: return SIMDDistributions.betaCDF(a[0], alpha: a[1], beta: a[2])

        case .gamma: return SIMDDistributions.gammaCDF(a[0], shape: a[1], scale: a[2])

        case .exponential: return SIMDDistributions.exponentialCDF(a[0], rate: a[1])

        case .bernoulli: return SIMDDistributions.bernoulliCDF(a[0], probability: a[1])

        case .categorical:
            return SIMDDistributions.categoricalCDF(a[0], weights: vector.weights, values: vector.values)

        case .discreteUniform: return SIMDDistributions.discreteUniformCDF(a[0], min: a[1], max: a[2])

        case .geometric: return SIMDDistributions.geometricCDF(a[0], probability: a[1])

        case .poisson: return SIMDDistributions.poissonCDF(a[0], rate: a[1])

        case .negativeBinomial:
            return SIMDDistributions.negativeBinomialCDF(a[0], successes: a[1], probability: a[2])

        case .binomial: return SIMDDistributions.binomialCDF(a[0], trials: a[1], probability: a[2])

        case .dirichlet: preconditionFailure("dirichlet has no scalar CDF/InvCDF")
        }
    }

    public func evaluateDerivedCDF2(_ vectors: [DerivedStatGoldenVector]) -> SIMD2<Double> {
        switch self {
        case .uniform: return SIMDDistributions.uniformCDF(v2(vectors, 0), min: v2(vectors, 1), max: v2(vectors, 2))

        case .normal: return SIMDDistributions.normalCDF(v2(vectors, 0), mean: v2(vectors, 1), std: v2(vectors, 2))

        case .triangular:
            return SIMDDistributions.triangularCDF(
                v2(vectors, 0), min: v2(vectors, 1), mode: v2(vectors, 2), max: v2(vectors, 3))

        case .pert:
            return SIMDDistributions.pertCDF(
                v2(vectors, 0), min: v2(vectors, 1), mode: v2(vectors, 2), max: v2(vectors, 3))

        case .logNormal:
            return SIMDDistributions.logNormalCDF(v2(vectors, 0), mu: v2(vectors, 1), sigma: v2(vectors, 2))

        case .studentT:
            return SIMDDistributions.studentTCDF(
                v2(vectors, 0), df: v2(vectors, 1), loc: v2(vectors, 2), scale: v2(vectors, 3))

        case .beta: return SIMDDistributions.betaCDF(v2(vectors, 0), alpha: v2(vectors, 1), beta: v2(vectors, 2))

        case .gamma: return SIMDDistributions.gammaCDF(v2(vectors, 0), shape: v2(vectors, 1), scale: v2(vectors, 2))

        case .exponential: return SIMDDistributions.exponentialCDF(v2(vectors, 0), rate: v2(vectors, 1))

        case .bernoulli: return SIMDDistributions.bernoulliCDF(v2(vectors, 0), probability: v2(vectors, 1))

        case .categorical:
            return SIMDDistributions.categoricalCDF(
                v2(vectors, 0), weights: w2(vectors), values: val2(vectors))

        case .discreteUniform:
            return SIMDDistributions.discreteUniformCDF(v2(vectors, 0), min: v2(vectors, 1), max: v2(vectors, 2))

        case .geometric: return SIMDDistributions.geometricCDF(v2(vectors, 0), probability: v2(vectors, 1))

        case .poisson: return SIMDDistributions.poissonCDF(v2(vectors, 0), rate: v2(vectors, 1))

        case .negativeBinomial:
            return SIMDDistributions.negativeBinomialCDF(
                v2(vectors, 0), successes: v2(vectors, 1), probability: v2(vectors, 2))

        case .binomial:
            return SIMDDistributions.binomialCDF(v2(vectors, 0), trials: v2(vectors, 1), probability: v2(vectors, 2))

        case .dirichlet: preconditionFailure("dirichlet has no scalar CDF/InvCDF")
        }
    }

    public func evaluateDerivedCDF4(_ vectors: [DerivedStatGoldenVector]) -> SIMD4<Double> {
        switch self {
        case .uniform: return SIMDDistributions.uniformCDF(v4(vectors, 0), min: v4(vectors, 1), max: v4(vectors, 2))

        case .normal: return SIMDDistributions.normalCDF(v4(vectors, 0), mean: v4(vectors, 1), std: v4(vectors, 2))

        case .triangular:
            return SIMDDistributions.triangularCDF(
                v4(vectors, 0), min: v4(vectors, 1), mode: v4(vectors, 2), max: v4(vectors, 3))

        case .pert:
            return SIMDDistributions.pertCDF(
                v4(vectors, 0), min: v4(vectors, 1), mode: v4(vectors, 2), max: v4(vectors, 3))

        case .logNormal:
            return SIMDDistributions.logNormalCDF(v4(vectors, 0), mu: v4(vectors, 1), sigma: v4(vectors, 2))

        case .studentT:
            return SIMDDistributions.studentTCDF(
                v4(vectors, 0), df: v4(vectors, 1), loc: v4(vectors, 2), scale: v4(vectors, 3))

        case .beta: return SIMDDistributions.betaCDF(v4(vectors, 0), alpha: v4(vectors, 1), beta: v4(vectors, 2))

        case .gamma: return SIMDDistributions.gammaCDF(v4(vectors, 0), shape: v4(vectors, 1), scale: v4(vectors, 2))

        case .exponential: return SIMDDistributions.exponentialCDF(v4(vectors, 0), rate: v4(vectors, 1))

        case .bernoulli: return SIMDDistributions.bernoulliCDF(v4(vectors, 0), probability: v4(vectors, 1))

        case .categorical:
            return SIMDDistributions.categoricalCDF(
                v4(vectors, 0), weights: w4(vectors), values: val4(vectors))

        case .discreteUniform:
            return SIMDDistributions.discreteUniformCDF(v4(vectors, 0), min: v4(vectors, 1), max: v4(vectors, 2))

        case .geometric: return SIMDDistributions.geometricCDF(v4(vectors, 0), probability: v4(vectors, 1))

        case .poisson: return SIMDDistributions.poissonCDF(v4(vectors, 0), rate: v4(vectors, 1))

        case .negativeBinomial:
            return SIMDDistributions.negativeBinomialCDF(
                v4(vectors, 0), successes: v4(vectors, 1), probability: v4(vectors, 2))

        case .binomial:
            return SIMDDistributions.binomialCDF(v4(vectors, 0), trials: v4(vectors, 1), probability: v4(vectors, 2))

        case .dirichlet: preconditionFailure("dirichlet has no scalar CDF/InvCDF")
        }
    }

    public func evaluateDerivedCDF8(_ vectors: [DerivedStatGoldenVector]) -> SIMD8<Double> {
        switch self {
        case .uniform: return SIMDDistributions.uniformCDF(v8(vectors, 0), min: v8(vectors, 1), max: v8(vectors, 2))

        case .normal: return SIMDDistributions.normalCDF(v8(vectors, 0), mean: v8(vectors, 1), std: v8(vectors, 2))

        case .triangular:
            return SIMDDistributions.triangularCDF(
                v8(vectors, 0), min: v8(vectors, 1), mode: v8(vectors, 2), max: v8(vectors, 3))

        case .pert:
            return SIMDDistributions.pertCDF(
                v8(vectors, 0), min: v8(vectors, 1), mode: v8(vectors, 2), max: v8(vectors, 3))

        case .logNormal:
            return SIMDDistributions.logNormalCDF(v8(vectors, 0), mu: v8(vectors, 1), sigma: v8(vectors, 2))

        case .studentT:
            return SIMDDistributions.studentTCDF(
                v8(vectors, 0), df: v8(vectors, 1), loc: v8(vectors, 2), scale: v8(vectors, 3))

        case .beta: return SIMDDistributions.betaCDF(v8(vectors, 0), alpha: v8(vectors, 1), beta: v8(vectors, 2))

        case .gamma: return SIMDDistributions.gammaCDF(v8(vectors, 0), shape: v8(vectors, 1), scale: v8(vectors, 2))

        case .exponential: return SIMDDistributions.exponentialCDF(v8(vectors, 0), rate: v8(vectors, 1))

        case .bernoulli: return SIMDDistributions.bernoulliCDF(v8(vectors, 0), probability: v8(vectors, 1))

        case .categorical:
            return SIMDDistributions.categoricalCDF(
                v8(vectors, 0), weights: w8(vectors), values: val8(vectors))

        case .discreteUniform:
            return SIMDDistributions.discreteUniformCDF(v8(vectors, 0), min: v8(vectors, 1), max: v8(vectors, 2))

        case .geometric: return SIMDDistributions.geometricCDF(v8(vectors, 0), probability: v8(vectors, 1))

        case .poisson: return SIMDDistributions.poissonCDF(v8(vectors, 0), rate: v8(vectors, 1))

        case .negativeBinomial:
            return SIMDDistributions.negativeBinomialCDF(
                v8(vectors, 0), successes: v8(vectors, 1), probability: v8(vectors, 2))

        case .binomial:
            return SIMDDistributions.binomialCDF(v8(vectors, 0), trials: v8(vectors, 1), probability: v8(vectors, 2))

        case .dirichlet: preconditionFailure("dirichlet has no scalar CDF/InvCDF")
        }
    }

    public func evaluateDerivedInvCDF(_ vector: DerivedStatGoldenVector) -> Double {
        let a = vector.args
        switch self {
        case .uniform: return SIMDDistributions.uniformInvCDF(u: a[0], min: a[1], max: a[2])

        case .normal: return SIMDDistributions.normalInvCDF(u: a[0], mean: a[1], std: a[2])

        case .triangular: return SIMDDistributions.triangularInvCDF(u: a[0], min: a[1], mode: a[2], max: a[3])

        case .pert: return SIMDDistributions.pertInvCDF(u: a[0], min: a[1], mode: a[2], max: a[3])

        case .logNormal: return SIMDDistributions.logNormalInvCDF(u: a[0], mu: a[1], sigma: a[2])

        case .studentT: return SIMDDistributions.studentTInvCDF(u: a[0], df: a[1], loc: a[2], scale: a[3])

        case .beta: return SIMDDistributions.betaInvCDF(u: a[0], alpha: a[1], beta: a[2])

        case .gamma: return SIMDDistributions.gammaInvCDF(u: a[0], shape: a[1], scale: a[2])

        case .exponential: return SIMDDistributions.exponentialInvCDF(u: a[0], rate: a[1])

        case .bernoulli: return SIMDDistributions.bernoulliInvCDF(u: a[0], probability: a[1])

        case .categorical:
            return SIMDDistributions.categoricalInvCDF(u: a[0], weights: vector.weights, values: vector.values)

        case .discreteUniform: return SIMDDistributions.discreteUniformInvCDF(u: a[0], min: a[1], max: a[2])

        case .geometric: return SIMDDistributions.geometricInvCDF(u: a[0], probability: a[1])

        case .poisson: return SIMDDistributions.poissonInvCDF(u: a[0], rate: a[1])

        case .negativeBinomial:
            return SIMDDistributions.negBinomialInvCDF(u: a[0], successes: a[1], probability: a[2])

        case .binomial: return SIMDDistributions.binomialInvCDF(u: a[0], trials: a[1], probability: a[2])

        case .dirichlet: preconditionFailure("dirichlet has no scalar CDF/InvCDF")
        }
    }

    public func evaluateDerivedInvCDF2(_ vectors: [DerivedStatGoldenVector]) -> SIMD2<Double> {
        switch self {
        case .uniform:
            return SIMDDistributions.uniformInvCDF(u: v2(vectors, 0), min: v2(vectors, 1), max: v2(vectors, 2))

        case .normal:
            return SIMDDistributions.normalInvCDF(u: v2(vectors, 0), mean: v2(vectors, 1), std: v2(vectors, 2))

        case .triangular:
            return SIMDDistributions.triangularInvCDF(
                u: v2(vectors, 0), min: v2(vectors, 1), mode: v2(vectors, 2), max: v2(vectors, 3))

        case .pert:
            return SIMDDistributions.pertInvCDF(
                u: v2(vectors, 0), min: v2(vectors, 1), mode: v2(vectors, 2), max: v2(vectors, 3))

        case .logNormal:
            return SIMDDistributions.logNormalInvCDF(u: v2(vectors, 0), mu: v2(vectors, 1), sigma: v2(vectors, 2))

        case .studentT:
            return SIMDDistributions.studentTInvCDF(
                u: v2(vectors, 0), df: v2(vectors, 1), loc: v2(vectors, 2), scale: v2(vectors, 3))

        case .beta: return SIMDDistributions.betaInvCDF(u: v2(vectors, 0), alpha: v2(vectors, 1), beta: v2(vectors, 2))

        case .gamma:
            return SIMDDistributions.gammaInvCDF(u: v2(vectors, 0), shape: v2(vectors, 1), scale: v2(vectors, 2))

        case .exponential: return SIMDDistributions.exponentialInvCDF(u: v2(vectors, 0), rate: v2(vectors, 1))

        case .bernoulli: return SIMDDistributions.bernoulliInvCDF(u: v2(vectors, 0), probability: v2(vectors, 1))

        case .categorical:
            return SIMDDistributions.categoricalInvCDF(
                u: v2(vectors, 0), weights: w2(vectors), values: val2(vectors))

        case .discreteUniform:
            return SIMDDistributions.discreteUniformInvCDF(u: v2(vectors, 0), min: v2(vectors, 1), max: v2(vectors, 2))

        case .geometric: return SIMDDistributions.geometricInvCDF(u: v2(vectors, 0), probability: v2(vectors, 1))

        case .poisson: return SIMDDistributions.poissonInvCDF(u: v2(vectors, 0), rate: v2(vectors, 1))

        case .negativeBinomial:
            return SIMDDistributions.negBinomialInvCDF(
                u: v2(vectors, 0), successes: v2(vectors, 1), probability: v2(vectors, 2))

        case .binomial:
            return SIMDDistributions.binomialInvCDF(
                u: v2(vectors, 0), trials: v2(vectors, 1), probability: v2(vectors, 2))

        case .dirichlet: preconditionFailure("dirichlet has no scalar CDF/InvCDF")
        }
    }

    public func evaluateDerivedInvCDF4(_ vectors: [DerivedStatGoldenVector]) -> SIMD4<Double> {
        switch self {
        case .uniform:
            return SIMDDistributions.uniformInvCDF(u: v4(vectors, 0), min: v4(vectors, 1), max: v4(vectors, 2))

        case .normal:
            return SIMDDistributions.normalInvCDF(u: v4(vectors, 0), mean: v4(vectors, 1), std: v4(vectors, 2))

        case .triangular:
            return SIMDDistributions.triangularInvCDF(
                u: v4(vectors, 0), min: v4(vectors, 1), mode: v4(vectors, 2), max: v4(vectors, 3))

        case .pert:
            return SIMDDistributions.pertInvCDF(
                u: v4(vectors, 0), min: v4(vectors, 1), mode: v4(vectors, 2), max: v4(vectors, 3))

        case .logNormal:
            return SIMDDistributions.logNormalInvCDF(u: v4(vectors, 0), mu: v4(vectors, 1), sigma: v4(vectors, 2))

        case .studentT:
            return SIMDDistributions.studentTInvCDF(
                u: v4(vectors, 0), df: v4(vectors, 1), loc: v4(vectors, 2), scale: v4(vectors, 3))

        case .beta: return SIMDDistributions.betaInvCDF(u: v4(vectors, 0), alpha: v4(vectors, 1), beta: v4(vectors, 2))

        case .gamma:
            return SIMDDistributions.gammaInvCDF(u: v4(vectors, 0), shape: v4(vectors, 1), scale: v4(vectors, 2))

        case .exponential: return SIMDDistributions.exponentialInvCDF(u: v4(vectors, 0), rate: v4(vectors, 1))

        case .bernoulli: return SIMDDistributions.bernoulliInvCDF(u: v4(vectors, 0), probability: v4(vectors, 1))

        case .categorical:
            return SIMDDistributions.categoricalInvCDF(
                u: v4(vectors, 0), weights: w4(vectors), values: val4(vectors))

        case .discreteUniform:
            return SIMDDistributions.discreteUniformInvCDF(u: v4(vectors, 0), min: v4(vectors, 1), max: v4(vectors, 2))

        case .geometric: return SIMDDistributions.geometricInvCDF(u: v4(vectors, 0), probability: v4(vectors, 1))

        case .poisson: return SIMDDistributions.poissonInvCDF(u: v4(vectors, 0), rate: v4(vectors, 1))

        case .negativeBinomial:
            return SIMDDistributions.negBinomialInvCDF(
                u: v4(vectors, 0), successes: v4(vectors, 1), probability: v4(vectors, 2))

        case .binomial:
            return SIMDDistributions.binomialInvCDF(
                u: v4(vectors, 0), trials: v4(vectors, 1), probability: v4(vectors, 2))

        case .dirichlet: preconditionFailure("dirichlet has no scalar CDF/InvCDF")
        }
    }

    public func evaluateDerivedInvCDF8(_ vectors: [DerivedStatGoldenVector]) -> SIMD8<Double> {
        switch self {
        case .uniform:
            return SIMDDistributions.uniformInvCDF(u: v8(vectors, 0), min: v8(vectors, 1), max: v8(vectors, 2))

        case .normal:
            return SIMDDistributions.normalInvCDF(u: v8(vectors, 0), mean: v8(vectors, 1), std: v8(vectors, 2))

        case .triangular:
            return SIMDDistributions.triangularInvCDF(
                u: v8(vectors, 0), min: v8(vectors, 1), mode: v8(vectors, 2), max: v8(vectors, 3))

        case .pert:
            return SIMDDistributions.pertInvCDF(
                u: v8(vectors, 0), min: v8(vectors, 1), mode: v8(vectors, 2), max: v8(vectors, 3))

        case .logNormal:
            return SIMDDistributions.logNormalInvCDF(u: v8(vectors, 0), mu: v8(vectors, 1), sigma: v8(vectors, 2))

        case .studentT:
            return SIMDDistributions.studentTInvCDF(
                u: v8(vectors, 0), df: v8(vectors, 1), loc: v8(vectors, 2), scale: v8(vectors, 3))

        case .beta: return SIMDDistributions.betaInvCDF(u: v8(vectors, 0), alpha: v8(vectors, 1), beta: v8(vectors, 2))

        case .gamma:
            return SIMDDistributions.gammaInvCDF(u: v8(vectors, 0), shape: v8(vectors, 1), scale: v8(vectors, 2))

        case .exponential: return SIMDDistributions.exponentialInvCDF(u: v8(vectors, 0), rate: v8(vectors, 1))

        case .bernoulli: return SIMDDistributions.bernoulliInvCDF(u: v8(vectors, 0), probability: v8(vectors, 1))

        case .categorical:
            return SIMDDistributions.categoricalInvCDF(
                u: v8(vectors, 0), weights: w8(vectors), values: val8(vectors))

        case .discreteUniform:
            return SIMDDistributions.discreteUniformInvCDF(u: v8(vectors, 0), min: v8(vectors, 1), max: v8(vectors, 2))

        case .geometric: return SIMDDistributions.geometricInvCDF(u: v8(vectors, 0), probability: v8(vectors, 1))

        case .poisson: return SIMDDistributions.poissonInvCDF(u: v8(vectors, 0), rate: v8(vectors, 1))

        case .negativeBinomial:
            return SIMDDistributions.negBinomialInvCDF(
                u: v8(vectors, 0), successes: v8(vectors, 1), probability: v8(vectors, 2))

        case .binomial:
            return SIMDDistributions.binomialInvCDF(
                u: v8(vectors, 0), trials: v8(vectors, 1), probability: v8(vectors, 2))

        case .dirichlet: preconditionFailure("dirichlet has no scalar CDF/InvCDF")
        }
    }

    private func v2(_ vectors: [DerivedStatGoldenVector], _ idx: Int) -> SIMD2<Double> {
        SIMD2(Double(bitPattern: vectors[0].argBits[idx]), Double(bitPattern: vectors[1].argBits[idx]))
    }

    private func v4(_ vectors: [DerivedStatGoldenVector], _ idx: Int) -> SIMD4<Double> {
        SIMD4((0..<4).map { Double(bitPattern: vectors[$0].argBits[idx]) })
    }

    private func v8(_ vectors: [DerivedStatGoldenVector], _ idx: Int) -> SIMD8<Double> {
        SIMD8((0..<8).map { Double(bitPattern: vectors[$0].argBits[idx]) })
    }

    private func w2(_ vectors: [DerivedStatGoldenVector]) -> [SIMD2<Double>] {
        (0..<vectors[0].weightBits.count).map { i in
            SIMD2(Double(bitPattern: vectors[0].weightBits[i]), Double(bitPattern: vectors[1].weightBits[i]))
        }
    }

    private func w4(_ vectors: [DerivedStatGoldenVector]) -> [SIMD4<Double>] {
        (0..<vectors[0].weightBits.count).map { i in
            SIMD4((0..<4).map { Double(bitPattern: vectors[$0].weightBits[i]) })
        }
    }

    private func w8(_ vectors: [DerivedStatGoldenVector]) -> [SIMD8<Double>] {
        (0..<vectors[0].weightBits.count).map { i in
            SIMD8((0..<8).map { Double(bitPattern: vectors[$0].weightBits[i]) })
        }
    }

    private func val2(_ vectors: [DerivedStatGoldenVector]) -> [SIMD2<Double>] {
        (0..<vectors[0].valueBits.count).map { i in
            SIMD2(Double(bitPattern: vectors[0].valueBits[i]), Double(bitPattern: vectors[1].valueBits[i]))
        }
    }

    private func val4(_ vectors: [DerivedStatGoldenVector]) -> [SIMD4<Double>] {
        (0..<vectors[0].valueBits.count).map { i in
            SIMD4((0..<4).map { Double(bitPattern: vectors[$0].valueBits[i]) })
        }
    }

    private func val8(_ vectors: [DerivedStatGoldenVector]) -> [SIMD8<Double>] {
        (0..<vectors[0].valueBits.count).map { i in
            SIMD8((0..<8).map { Double(bitPattern: vectors[$0].valueBits[i]) })
        }
    }
}
