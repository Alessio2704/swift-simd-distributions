import Foundation
import SwiftSIMDDistributions
import SwiftSIMDDistributionsTestSupport
import Testing

@Suite("Architecture, Catalog & Purity Guard Tests")
struct ArchitectureGuardTests {
    @Test("Sources and Tests forbid default: and copulaKind==; Sources forbid RealModule/Foundation/SIMD16")
    func verifySourceHygiene() throws {
        let root = Self.repositoryRoot()
        let sourceFiles = try Self.collectSwiftFiles(in: root.appendingPathComponent("Sources/SwiftSIMDDistributions"))
        let testFiles = try Self.collectSwiftFiles(in: root.appendingPathComponent("Tests/SwiftSIMDDistributionsTests"))
        #expect(!sourceFiles.isEmpty && !testFiles.isEmpty)

        let hasSwitchDefault: (String) -> Bool = { text in
            text.split(separator: "\n", omittingEmptySubsequences: false).contains { line in
                line.trimmingCharacters(in: .whitespaces).hasPrefix("default:")
            }
        }

        for file in sourceFiles {
            let content = try String(contentsOf: file, encoding: .utf8)
            let name = file.lastPathComponent
            #expect(!content.contains("import RealModule"), "\(name) must not import RealModule")
            #expect(!content.contains("import Foundation"), "\(name) must not import Foundation")
            #expect(!content.contains("SIMD16"), "\(name) must not reference SIMD16")
            #expect(!hasSwitchDefault(content), "\(name) must not use `default:` in exhaustive switches")
        }

        for file in testFiles where file.lastPathComponent != "ArchitectureGuardTests.swift" {
            let content = try String(contentsOf: file, encoding: .utf8)
            let name = file.lastPathComponent
            #expect(!hasSwitchDefault(content), "\(name) must not use `default:` in exhaustive switches")
            #expect(!content.contains("copulaKind == "), "\(name) must switch exhaustively on CopulaKind")
        }
    }

    @Test("Every public SIMDDistributions API is registered in Catalog.swift and exposes all SIMDVectorWidth widths")
    func verifyBidirectionalPublicAPISymmetry() throws {
        let root = Self.repositoryRoot()
        let sourceFiles = try Self.collectSwiftFiles(in: root.appendingPathComponent("Sources/SwiftSIMDDistributions"))
        let (paramWidths, returnTypes) = try Self.scanSIMDDistributionsAPIs(in: sourceFiles)

        let expectedParam = Self.expectedParameterizedNames()
        let expectedReturn = Self.expectedReturnSuffixedWidths()
        let allKnownNames = expectedParam.union(Set(expectedReturn.keys))

        for name in Set(paramWidths.keys).union(Set(returnTypes.keys)).sorted() {
            #expect(allKnownNames.contains(name), "Unregistered public SIMDDistributions API '\(name)'")
        }

        let requiredWidths = Set(EvaluationWidth.allCases.map(\.swiftTypeName))
        for name in expectedParam.sorted() {
            let widths = paramWidths[name] ?? []
            #expect(widths == requiredWidths, "Public API '\(name)' expected \(requiredWidths.sorted()), got \(widths)")
        }
        for (name, expectedReturnWidth) in expectedReturn.sorted(by: { $0.key < $1.key }) {
            let returns = returnTypes[name] ?? []
            #expect(
                returns.contains(expectedReturnWidth), "Public API '\(name)' missing return '\(expectedReturnWidth)'")
        }
    }

    @Test("Every DistributionID, DistributionCategory, and SIMDVectorWidth is wired into Catalog & TestCatalog")
    func verifyCatalogCompleteness() throws {
        let root = Self.repositoryRoot()
        let sourceFiles = try Self.collectSwiftFiles(in: root.appendingPathComponent("Sources/SwiftSIMDDistributions"))
        let expectedWidths = Set(SIMDVectorWidth.allCases.map(\.swiftTypeName))
        #expect(SIMDVectorWidth.allCases.map(\.laneCount) == [2, 4, 8])
        #expect(expectedWidths == ["SIMD2<Double>", "SIMD4<Double>", "SIMD8<Double>"])
        #expect(EvaluationWidth.allCases.map(\.laneCount) == [1, 2, 4, 8])
        #expect(
            Set(EvaluationWidth.allCases.map(\.swiftTypeName)) == [
                "Double", "SIMD2<Double>", "SIMD4<Double>", "SIMD8<Double>"
            ])
        #expect(try Self.scanSIMDFloat64LaneConformances(in: sourceFiles) == expectedWidths)
        for (type, expectedWidth): (any SIMDFloat64Lane.Type, SIMDVectorWidth) in [
            (SIMD2<Double>.self, .lanes2),
            (SIMD4<Double>.self, .lanes4),
            (SIMD8<Double>.self, .lanes8)
        ] {
            let (width, lanes) = Self.laneMetadata(type)
            #expect(width == expectedWidth && lanes == width.laneCount)
        }

        for category in DistributionCategory.allCases {
            #expect(
                DistributionID.allCases.contains { $0.category == category },
                "Category '\(category)' has zero DistributionIDs")
        }

        for id in DistributionID.allCases {
            #expect(!id.requiredPrimitives.isEmpty, "\(id) must declare at least one StochasticPrimitive")
            if id.isScalarCorrelatable {
                #expect(DistributionOracleCatalog.spec(for: id).id == id)
                #expect(
                    DistributionOracleCatalog.scalarDistribution(
                        id: id, using: SIMDDistributionBackend<SIMD8<Double>>.self
                    ).id == id)
                #expect(
                    DistributionOracleCatalog.invalidScalarDistribution(
                        id: id, using: SIMDDistributionBackend<SIMD8<Double>>.self
                    ).id == id)
            }
        }
    }

    @Test("CopulaLinearAlgebra and CopulaSpec enforce PSD, symmetry, bounds, and valid df")
    func verifyCopulaMatrixValidation() async {
        let valid2x2 = [[1.0, 0.5], [0.5, 1.0]]
        let chol = CopulaLinearAlgebra.cholesky(rawRows: valid2x2, kind: .spearman)
        #expect(chol.count == 2 && chol[0][0] == 1.0)

        await #expect(processExitsWith: .failure) {
            let nonPSD = [[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]]
            _ = CopulaLinearAlgebra.cholesky(rawRows: nonPSD, kind: .gaussian)
        }
        await #expect(processExitsWith: .failure) {
            _ = CopulaLinearAlgebra.cholesky(rawRows: [[1.0, 0.5], [0.2, 1.0]], kind: .gaussian)
        }
        await #expect(processExitsWith: .failure) {
            _ = CopulaLinearAlgebra.cholesky(rawRows: [[1.0, 1.2], [1.2, 1.0]], kind: .gaussian)
        }
        await #expect(processExitsWith: .failure) {
            _ = CopulaLinearAlgebra.cholesky(rawRows: [[0.9, 0.0], [0.0, 1.0]], kind: .gaussian)
        }
        await #expect(processExitsWith: .failure) {
            CopulaSpec.studentT(df: 0.0).validate()
        }
    }
}

// MARK: - Catalog & Source Scanning Helpers

extension ArchitectureGuardTests {
    private static func expectedParameterizedNames() -> Set<String> {
        var names: Set<String> = []
        for id in DistributionID.allCases {
            names.insert(id.rawValue)
            if id.isScalarCorrelatable {
                names.insert("\(id.rawValue)CDF")
                names.insert(id == .negativeBinomial ? "negBinomialInvCDF" : "\(id.rawValue)InvCDF")
            }
        }
        for fn in SpecialFunctionID.allCases { names.insert(fn.rawValue) }
        return names
    }

    private static func expectedReturnSuffixedWidths() -> [String: String] {
        var expected: [String: String] = [:]
        for prim in StochasticPrimitive.allCases where prim != .uniform01 {
            expected[prim.rawValue] = "Double"
            for width in SIMDVectorWidth.allCases {
                expected["\(prim.rawValue)\(width.laneCount)"] = width.swiftTypeName
            }
        }
        expected["correlatedUniforms"] = "Double"
        for width in SIMDVectorWidth.allCases {
            expected["correlatedUniforms\(width.laneCount)"] = width.swiftTypeName
        }
        return expected
    }

    private static func scanSIMDDistributionsAPIs(
        in files: [URL]
    ) throws -> (paramWidths: [String: Set<String>], returnTypes: [String: Set<String>]) {
        var paramWidths: [String: Set<String>] = [:]
        var returnTypes: [String: Set<String>] = [:]
        let sigRegex = try NSRegularExpression(
            pattern: #"public static func (\w+)\(([\s\S]*?)\)\s*->\s*([^\n{]+)"#, options: [])
        let widthRegex = try NSRegularExpression(pattern: #"SIMD\d+<Double>"#, options: [])
        let scalarRegex = try NSRegularExpression(pattern: #"\bDouble\b"#, options: [])

        for file in files {
            let text = try String(contentsOf: file, encoding: .utf8)
            for block in simdDistributionsExtensionBlocks(in: text) {
                let nsBlock = block as NSString
                let matches = sigRegex.matches(
                    in: block, options: [], range: NSRange(location: 0, length: nsBlock.length))
                for m in matches {
                    let name = nsBlock.substring(with: m.range(at: 1))
                    let params = nsBlock.substring(with: m.range(at: 2))
                    let ret = nsBlock.substring(with: m.range(at: 3)).trimmingCharacters(in: .whitespaces)
                    let nsParams = params as NSString
                    for wm in widthRegex.matches(
                        in: params, options: [], range: NSRange(location: 0, length: nsParams.length))
                    {
                        paramWidths[name, default: []].insert(nsParams.substring(with: wm.range))
                    }
                    let strippedParams = widthRegex.stringByReplacingMatches(
                        in: params, options: [], range: NSRange(location: 0, length: nsParams.length), withTemplate: "")
                    if scalarRegex.firstMatch(
                        in: strippedParams, options: [],
                        range: NSRange(location: 0, length: (strippedParams as NSString).length)) != nil
                    {
                        paramWidths[name, default: []].insert("Double")
                    }
                    let nsRet = ret as NSString
                    for wm in widthRegex.matches(
                        in: ret, options: [], range: NSRange(location: 0, length: nsRet.length))
                    {
                        returnTypes[name, default: []].insert(nsRet.substring(with: wm.range))
                    }
                    let strippedRet = widthRegex.stringByReplacingMatches(
                        in: ret, options: [], range: NSRange(location: 0, length: nsRet.length), withTemplate: "")
                    if scalarRegex.firstMatch(
                        in: strippedRet, options: [],
                        range: NSRange(location: 0, length: (strippedRet as NSString).length)) != nil
                    {
                        returnTypes[name, default: []].insert("Double")
                    }
                }
            }
        }
        return (paramWidths, returnTypes)
    }

    private static func simdDistributionsExtensionBlocks(in text: String) -> [String] {
        var blocks: [String] = []
        var active = false
        var current: [String] = []
        for line in text.split(separator: "\n", omittingEmptySubsequences: false).map(String.init) {
            if line.hasPrefix("extension SIMDDistributions") {
                if active { blocks.append(current.joined(separator: "\n")) }
                active = true
                current = [line]
                continue
            }
            if active,
                line.hasPrefix("public ") || line.hasPrefix("enum ") || line.hasPrefix("struct ")
                    || line.hasPrefix("extension ")
            {
                blocks.append(current.joined(separator: "\n"))
                active = false
                current = []
                continue
            }
            if active { current.append(line) }
        }
        if active { blocks.append(current.joined(separator: "\n")) }
        return blocks
    }

    private static func repositoryRoot(testFilePath: StaticString = #filePath) -> URL {
        URL(fileURLWithPath: "\(testFilePath)")
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    private static func laneMetadata<V: SIMDFloat64Lane>(_ _: V.Type) -> (SIMDVectorWidth, Int) {
        (V.vectorWidth, V.scalarCount)
    }

    private static func scanSIMDFloat64LaneConformances(in files: [URL]) throws -> Set<String> {
        let regex = try NSRegularExpression(pattern: #"extension\s+([^:\s]+)\s*:\s*SIMDFloat64Lane"#, options: [])
        var types: Set<String> = []
        for file in files {
            let content = try String(contentsOf: file, encoding: .utf8)
            let ns = content as NSString
            for match in regex.matches(in: content, range: NSRange(location: 0, length: ns.length)) {
                types.insert(ns.substring(with: match.range(at: 1)))
            }
        }
        return types
    }

    private static func collectSwiftFiles(in dir: URL) throws -> [URL] {
        let entries = try FileManager.default.contentsOfDirectory(
            at: dir, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])
        return entries.filter { $0.pathExtension == "swift" }.sorted { $0.path < $1.path }
    }
}
