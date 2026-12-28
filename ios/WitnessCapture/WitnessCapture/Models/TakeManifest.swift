import Foundation

/// Mirrors schema/witness-take.v1.json. Keys the schema does not define (`tag_size_m`,
/// `provenance`) are additive: the schema allows them and `tag_size_m` is read by calibrate.py.
struct TakeManifest: Codable {
    var schemaVersion = "1.0"
    var takeID: String
    var slate: String
    var createdAt: String
    var device: DeviceInfo
    var capture: CaptureStats
    var durationSec: Double
    var frameCount: Int
    var intrinsics: IntrinsicsSet
    var rigOffset: RigOffset
    var audio: AudioConfig
    var scenes: [SceneConfig] = []
    var files: TakeFiles
    var tagSizeM: Double?
    var provenance: CaptureProvenance?

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version", takeID = "take_id", slate, createdAt = "created_at"
        case device, capture, durationSec = "duration_sec", frameCount = "frame_count"
        case intrinsics, rigOffset = "rig_offset", audio, scenes, files
        case tagSizeM = "tag_size_m", provenance
    }
}

struct DeviceInfo: Codable {
    var model: String
    var iosVersion: String
    var sensors: [String]

    enum CodingKeys: String, CodingKey { case model, iosVersion = "ios_version", sensors }
}

/// The manifest's `capture` object. Values iOS cannot report (e.g. temperature in °C) stay nil and are omitted.
struct CaptureStats: Codable {
    var resolution: String
    var fps: Double
    var acamFps: Double?
    var codec: String
    var colorSpace: String
    var timecodeStart: String
    var bitrateMbps: Double?
    var droppedFrames: Int?
    var lensMM: Double?
    var apertureF: Double?
    var shutterDenom: Int?
    var focusM: Double?
    var iso: Int?
    var wbK: Int?
    var zoom: String?
    var tempC: Double?
    var diskFreeGB: Double?
    var batteryPct: Int?

    enum CodingKeys: String, CodingKey {
        case resolution, fps, acamFps = "acam_fps", codec, colorSpace = "color_space"
        case timecodeStart = "timecode_start", bitrateMbps = "bitrate_mbps", droppedFrames = "dropped_frames"
        case lensMM = "lens_mm", apertureF = "aperture_f", shutterDenom = "shutter_denom", focusM = "focus_m"
        case iso, wbK = "wb_k", zoom, tempC = "temp_c", diskFreeGB = "disk_free_gb", batteryPct = "battery_pct"
    }
}

struct IntrinsicsSet: Codable {
    var front: CameraIntrinsics
    var rear: CameraIntrinsics
    var acam: CameraIntrinsics
}

struct CameraIntrinsics: Codable, Equatable {
    var fx: Double
    var fy: Double
    var cx: Double
    var cy: Double
    var width: Int
    var height: Int
    var sensorWidthMM: Double?
    var focalLengthMM: Double?

    enum CodingKeys: String, CodingKey {
        case fx, fy, cx, cy, width, height, sensorWidthMM = "sensor_width_mm", focalLengthMM = "focal_length_mm"
    }

    /// Pinhole estimate from a horizontal field of view.
    static func fromFieldOfView(degrees: Double, width: Int, height: Int) -> CameraIntrinsics {
        let focal = Double(width) / 2 / tan(degrees * .pi / 360)
        return CameraIntrinsics(fx: focal, fy: focal, cx: Double(width) / 2, cy: Double(height) / 2,
                                width: width, height: height)
    }

    static func fromLens(focalMM: Double, sensorWidthMM: Double, width: Int, height: Int) -> CameraIntrinsics {
        let focal = Double(width) * focalMM / sensorWidthMM
        return CameraIntrinsics(fx: focal, fy: focal, cx: Double(width) / 2, cy: Double(height) / 2,
                                width: width, height: height, sensorWidthMM: sensorWidthMM, focalLengthMM: focalMM)
    }

    func scaled(toWidth newWidth: Int, height newHeight: Int) -> CameraIntrinsics {
        let sx = Double(newWidth) / Double(width), sy = Double(newHeight) / Double(height)
        return CameraIntrinsics(fx: fx * sx, fy: fy * sy, cx: cx * sx, cy: cy * sy, width: newWidth, height: newHeight)
    }

    func rotated180() -> CameraIntrinsics {
        var copy = self
        copy.cx = Double(width) - 1 - cx
        copy.cy = Double(height) - 1 - cy
        return copy
    }
}

struct RigOffset: Codable, Equatable {
    /// Row-major 4x4, matching numpy's `flatten()` in calibrate.py.
    var transform: [Double]
    var calibrationMethod: String
    var reprojectionErrorPx: Double?

    enum CodingKeys: String, CodingKey {
        case transform = "T_acam_from_iphone", calibrationMethod = "calibration_method"
        case reprojectionErrorPx = "reprojection_error_px"
    }

    static let pending = RigOffset(transform: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
                                   calibrationMethod: "pending")
}

struct AudioConfig: Codable {
    var sampleRateHz = 48_000
    var bitDepth = 24
    var channels = ["front", "back", "left", "right"]
    var file = "audio_4ch.wav"

    enum CodingKeys: String, CodingKey {
        case sampleRateHz = "sample_rate_hz", bitDepth = "bit_depth", channels, file
    }
}

struct SceneConfig: Codable {
    var id: String
    var label: String
}

struct TakeFiles: Codable {
    var poseIMU = "pose_imu.jsonl"
    var truedepthDir = "truedepth_frames"
    var lidarDir = "lidar_frames"
    var frontRGB = "front_rgb.mp4"
    var rearRGB = "rear_rgb.mp4"
    /// Reserved name: the A-camera clip is copied into the bundle after the shoot.
    var acamRaw = "acam_raw.mp4"
    var audio4ch = "audio_4ch.wav"

    enum CodingKeys: String, CodingKey {
        case poseIMU = "pose_imu", truedepthDir = "truedepth_dir", lidarDir = "lidar_dir"
        case frontRGB = "front_rgb", rearRGB = "rear_rgb", acamRaw = "acam_raw", audio4ch = "audio_4ch"
    }
}

/// States what was measured, estimated, or not recorded, so nothing downstream mistakes a placeholder for data.
struct CaptureProvenance: Codable {
    var captureMode: String
    var truedepthKind: String
    var rearDepthSource: String
    var frontIntrinsicsSource: String
    var acamIntrinsicsSource: String
    var audioChannelSources: [String]
    var audioPaddedSamples: Int
    var frontFramesDropped: Int
    var depthFramesDropped: Int
    var missingFiles: [String]
    var thermalState: String
    var conventions: [String: String]
    var notes: [String]

    enum CodingKeys: String, CodingKey {
        case captureMode = "capture_mode", truedepthKind = "truedepth_kind", rearDepthSource = "rear_depth_source"
        case frontIntrinsicsSource = "front_intrinsics_source", acamIntrinsicsSource = "acam_intrinsics_source"
        case audioChannelSources = "audio_channel_sources", audioPaddedSamples = "audio_padded_samples"
        case frontFramesDropped = "front_frames_dropped", depthFramesDropped = "depth_frames_dropped", missingFiles = "missing_files"
        case thermalState = "thermal_state", conventions, notes
    }
}

/// One line of pose_imu.jsonl. Field names follow the rows written by pipeline/witness_cli.py.
struct PoseIMUSample: Codable {
    struct Euler: Codable { var roll: Double; var pitch: Double; var yaw: Double }

    struct Attitude: Codable {
        /// Raw CoreMotion attitude: device axes to a Z-up reference frame.
        var quat: [Double]
        var rollRad: Double
        var pitchRad: Double
        var yawRad: Double
        enum CodingKeys: String, CodingKey {
            case quat, rollRad = "roll_rad", pitchRad = "pitch_rad", yawRad = "yaw_rad"
        }
    }

    struct AudioLevels: Codable {
        var front: Double, back: Double, left: Double, right: Double
        var azimuthDeg: Double
        var energy: Double
        enum CodingKeys: String, CodingKey { case front, back, left, right, azimuthDeg = "azimuth_deg", energy }
    }

    struct CaptureBars: Codable {
        var shutter = 0.0, iso = 0.0, wb = 0.0, front = 0.0, rear = 0.0
    }

    var frame: Int
    var t: Double
    var tc: String
    /// Rear camera position in the Y-up ARKit world (metres). Absent when there is no world tracking.
    var pos: [Double]?
    /// Camera-to-world rotation, w-x-y-z.
    var quat: [Double]
    var eulerDeg: Euler
    var gyroRadS: [Double]
    /// Specific force in g: +1 g along world-up at rest.
    var accelG: [Double]
    var accelMagG: Double
    var distTravelledM: Double?
    var magUT: [Double]?
    var magCalibrated: Bool?
    var attitude: Attitude
    var tracking: String
    var audioDB: AudioLevels?
    var captureBars: CaptureBars

    enum CodingKeys: String, CodingKey {
        case frame, t, tc, pos, quat, eulerDeg = "euler_deg", gyroRadS = "gyro_rad_s", accelG = "accel_g"
        case accelMagG = "accel_mag_g", distTravelledM = "dist_travelled_m", magUT = "mag_ut"
        case magCalibrated = "mag_calibrated", attitude, tracking, audioDB = "audio_db", captureBars = "capture_bars"
    }
}

/// Non-drop-frame SMPTE timecode.
enum Timecode {
    static func string(frames: Int, fps: Int) -> String {
        let total = max(0, frames) % (24 * 3600 * fps), seconds = total / fps
        return String(format: "%02d:%02d:%02d:%02d", seconds / 3600, seconds / 60 % 60, seconds % 60, total % fps)
    }

    static func timeOfDayFrames(_ date: Date = Date(), fps: Int) -> Int {
        Int(date.timeIntervalSince(Calendar.current.startOfDay(for: date)) * Double(fps))
    }
}
