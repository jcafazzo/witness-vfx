import CoreMotion
import Foundation
import simd

/// 100 Hz fused device motion. CoreMotion delivers on its own queue.
final class MotionLogger {
    static let rate = 100.0
    var onSample: ((IMUSample) -> Void)?
    private let motion = CMMotionManager()
    private let queue: OperationQueue = {
        let queue = OperationQueue()
        queue.name = "witness.motion"
        queue.maxConcurrentOperationCount = 1
        queue.qualityOfService = .userInteractive
        return queue
    }()

    var isAvailable: Bool { motion.isDeviceMotionAvailable }

    func start() {
        guard motion.isDeviceMotionAvailable, !motion.isDeviceMotionActive else { return }
        motion.deviceMotionUpdateInterval = 1 / Self.rate
        if motion.isMagnetometerAvailable {
            motion.magnetometerUpdateInterval = 1 / Self.rate
            motion.startMagnetometerUpdates()
        }
        let frame: CMAttitudeReferenceFrame =
            CMMotionManager.availableAttitudeReferenceFrames().contains(.xArbitraryCorrectedZVertical)
            ? .xArbitraryCorrectedZVertical : .xArbitraryZVertical
        motion.startDeviceMotionUpdates(using: frame, to: queue) { [weak self] data, _ in
            guard let self, let data else { return }
            self.onSample?(self.sample(from: data))
        }
    }

    func stop() {
        motion.stopDeviceMotionUpdates()
        motion.stopMagnetometerUpdates()
    }

    private func sample(from data: CMDeviceMotion) -> IMUSample {
        let q = data.attitude.quaternion
        let calibrated = data.magneticField.accuracy != .uncalibrated
        var field: SIMD3<Double>?
        if calibrated {
            let value = data.magneticField.field
            field = SIMD3(value.x, value.y, value.z)
        } else if let raw = motion.magnetometerData?.magneticField {
            field = SIMD3(raw.x, raw.y, raw.z)
        }
        // CoreMotion reports -1 g along up at rest, the negative of specific force.
        let force = -SIMD3(data.gravity.x + data.userAcceleration.x,
                           data.gravity.y + data.userAcceleration.y,
                           data.gravity.z + data.userAcceleration.z)
        return IMUSample(time: data.timestamp,
                         attitude: simd_quatd(ix: q.x, iy: q.y, iz: q.z, r: q.w),
                         roll: data.attitude.roll, pitch: data.attitude.pitch, yaw: data.attitude.yaw,
                         gyro: SIMD3(data.rotationRate.x, data.rotationRate.y, data.rotationRate.z),
                         specificForce: force, magnetic: field, magneticIsCalibrated: calibrated)
    }
}
