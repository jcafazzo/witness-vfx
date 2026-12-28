import Foundation

/// Slate, A-camera and calibration settings that persist between launches.
struct RigSettings: Codable, Equatable {
    var scene = 1
    var cameraLetter = "A"
    var take = 1
    var nextClip = 1
    var tagSizeMM = 160.0
    var acamFocalMM = 24.0
    var acamSensorWidthMM = 36.0
    var acamWidth = 3840
    var acamHeight = 2160
    var acamFps = 24.0
    var rigOffset = RigOffset.pending

    var slate: String { String(format: "%03d_%@_%02d", scene, cameraLetter, take) }

    var acamIntrinsics: CameraIntrinsics {
        .fromLens(focalMM: max(1, acamFocalMM), sensorWidthMM: max(1, acamSensorWidthMM),
                  width: max(1, acamWidth), height: max(1, acamHeight))
    }

    private static let key = "witness.rig-settings.v1"

    static func load() -> RigSettings {
        guard let data = UserDefaults.standard.data(forKey: key) else { return RigSettings() }
        return (try? JSONDecoder().decode(RigSettings.self, from: data)) ?? RigSettings()
    }

    func save() { UserDefaults.standard.set(try? JSONEncoder().encode(self), forKey: Self.key) }

    /// Reads the `rig_offset` solved by `witness_cli.py calibrate` out of a take's manifest.json.
    mutating func importOffset(from url: URL) throws {
        struct Wrapper: Decodable { var rig_offset: RigOffset }
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        let offset = try JSONDecoder().decode(Wrapper.self, from: Data(contentsOf: url)).rig_offset
        guard offset.transform.count == 16, offset.transform.allSatisfy(\.isFinite) else {
            throw TakeError.message("T_acam_from_iphone must have 16 numbers")
        }
        guard offset.calibrationMethod != "pending" else {
            throw TakeError.message("That take has not been calibrated yet")
        }
        rigOffset = offset
    }
}
