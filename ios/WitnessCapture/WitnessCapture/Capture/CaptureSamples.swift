import CoreVideo
import Foundation
import simd

/// All `time` values are seconds on the host clock (mach uptime), which ARKit, CoreMotion,
/// AVFoundation and AVAudioTime share.

enum CaptureMode: String, CaseIterable, Identifiable {
    case arkit = "arkit_world_face"
    case multiCam = "avcapture_multicam"
    var id: String { rawValue }
    var label: String { self == .arkit ? "ARKit 6DoF" : "Multi-Cam" }
}

struct CameraPose {
    var time: TimeInterval
    var position: SIMD3<Double>
    var rotation: simd_quatd
    var tracking: String
    var distance = 0.0

    init(time: TimeInterval, transform: simd_float4x4, tracking: String) {
        self.time = time
        position = SIMD3(Double(transform.columns.3.x), Double(transform.columns.3.y), Double(transform.columns.3.z))
        let rotation = simd_quatf(transform)
        self.rotation = simd_quatd(ix: Double(rotation.imag.x), iy: Double(rotation.imag.y),
                                   iz: Double(rotation.imag.z), r: Double(rotation.real)).normalized
        self.tracking = tracking
    }
}

struct RearFrame {
    var pixelBuffer: CVPixelBuffer
    var time: TimeInterval
    var intrinsics: CameraIntrinsics
    var pose: CameraPose?
    var depth: DepthMap?
    var bars: PoseIMUSample.CaptureBars
}

struct FrontFrame {
    var pixelBuffer: CVPixelBuffer?
    var time: TimeInterval
    var intrinsics: CameraIntrinsics?
    var depth: DepthMap?
    var face: FaceSample?
}

struct FaceSample {
    var vertices: [SIMD3<Float>]
    var transform: simd_float4x4
    var blendShapes: [String: Double]
    /// Triangle indices and UVs are constant for a take; only read once.
    var triangleIndices: [Int16]
    var textureCoordinates: [SIMD2<Float>]
}

struct MeshChunk {
    var vertices: [SIMD3<Float>]
    var indices: [UInt32]
}

struct IMUSample {
    var time: TimeInterval
    /// Device-to-reference rotation in CoreMotion's Z-up reference frame.
    var attitude: simd_quatd
    var roll: Double, pitch: Double, yaw: Double
    /// Device axes: +x right, +y towards the top edge, +z out of the screen.
    var gyro: SIMD3<Double>
    var specificForce: SIMD3<Double>
    var magnetic: SIMD3<Double>?
    var magneticIsCalibrated: Bool

    /// Rotates device axes into ARKit camera axes (+x along the long edge away from the front camera, +z out of the screen).
    static func cameraAxes(_ v: SIMD3<Double>) -> SIMD3<Double> { SIMD3(-v.y, v.x, v.z) }

    /// Camera orientation in a Y-up world, derived from CoreMotion alone (yaw origin is arbitrary).
    var cameraRotation: simd_quatd {
        let yUpFromZUp = simd_quatd(angle: -.pi / 2, axis: SIMD3(1, 0, 0))
        let deviceFromCamera = simd_quatd(angle: -.pi / 2, axis: SIMD3(0, 0, 1))
        return (yUpFromZUp * attitude * deviceFromCamera).normalized
    }
}

/// Depth in whole millimetres; 0 means no measurement.
struct DepthMap {
    static let scaleM = 0.001
    var width: Int
    var height: Int
    var millimetres: [UInt16]
    /// ARKit confidence (0 low, 1 medium, 2 high), same size as the depth map.
    var confidence: [UInt8]?
    var validFraction: Double

    /// `depth` must be DepthFloat32 (metres).
    init?(depth: CVPixelBuffer, confidence confidenceBuffer: CVPixelBuffer? = nil, rotate180: Bool = false) {
        guard CVPixelBufferGetPixelFormatType(depth) == kCVPixelFormatType_DepthFloat32,
              CVPixelBufferLockBaseAddress(depth, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(depth, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(depth) else { return nil }
        let width = CVPixelBufferGetWidth(depth), height = CVPixelBufferGetHeight(depth)
        let stride = CVPixelBufferGetBytesPerRow(depth)
        var output = [UInt16](repeating: 0, count: width * height), valid = 0
        output.withUnsafeMutableBufferPointer { target in
            for y in 0..<height {
                let row = (base + y * stride).assumingMemoryBound(to: Float32.self)
                for x in 0..<width {
                    let mm = row[x] * 1000
                    guard mm.isFinite, mm >= 0.5, mm < 65535 else { continue }
                    let index = y * width + x
                    target[rotate180 ? width * height - 1 - index : index] = UInt16(mm.rounded())
                    valid += 1
                }
            }
        }
        self.width = width
        self.height = height
        millimetres = output
        validFraction = Double(valid) / Double(max(1, width * height))
        confidence = confidenceBuffer.flatMap { Self.bytes($0, width: width, height: height) }
    }

    private static func bytes(_ buffer: CVPixelBuffer, width: Int, height: Int) -> [UInt8]? {
        guard CVPixelBufferGetWidth(buffer) == width, CVPixelBufferGetHeight(buffer) == height,
              CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { return nil }
        let stride = CVPixelBufferGetBytesPerRow(buffer)
        var output = [UInt8]()
        output.reserveCapacity(width * height)
        for y in 0..<height {
            output.append(contentsOf: UnsafeRawBufferPointer(start: base + y * stride, count: width))
        }
        return output
    }
}
