// swift-tools-version: 6.0
import PackageDescription

let swiftSettings: [SwiftSetting] = [
    .swiftLanguageMode(.v6),
    .enableUpcomingFeature("ExistentialAny"),
    .enableUpcomingFeature("InternalImportsByDefault"),
    .enableUpcomingFeature("MemberImportVisibility")
]

#if os(macOS)
    let boostIncludeFlags = ["-isystem", "/opt/homebrew/include", "-isystem", "/usr/local/include"]
#else
    let boostIncludeFlags: [String] = []
#endif

let package = Package(
    name: "dist-bench",
    platforms: [
        .macOS(.v15)
    ],
    dependencies: [
        .package(path: "../..")
    ],
    targets: [
        .systemLibrary(
            name: "CGSL",
            pkgConfig: "gsl",
            providers: [
                .brew(["gsl"]),
                .apt(["libgsl-dev"]),
                .yum(["gsl-devel"])
            ]
        ),
        .target(
            name: "CDistBenchBridge",
            dependencies: ["CGSL"],
            cxxSettings: [
                .unsafeFlags(["-O3"] + boostIncludeFlags)
            ],
            linkerSettings: [.linkedLibrary("m", .when(platforms: [.linux]))]
        ),
        .target(
            name: "DistBenchCore",
            dependencies: [
                "CDistBenchBridge",
                .product(name: "SwiftSIMDDistributions", package: "swift-simd-distributions"),
                .product(name: "_SwiftSIMDDistributionsTestSupport", package: "swift-simd-distributions")
            ],
            swiftSettings: swiftSettings
        ),
        .executableTarget(
            name: "DistBench",
            dependencies: [
                "DistBenchCore",
                .product(name: "SwiftSIMDDistributions", package: "swift-simd-distributions"),
                .product(name: "_SwiftSIMDDistributionsTestSupport", package: "swift-simd-distributions")
            ],
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "DistBenchTests",
            dependencies: [
                "DistBenchCore",
                .product(name: "SwiftSIMDDistributions", package: "swift-simd-distributions"),
                .product(name: "_SwiftSIMDDistributionsTestSupport", package: "swift-simd-distributions")
            ],
            swiftSettings: swiftSettings
        )
    ],
    cxxLanguageStandard: .cxx17
)
