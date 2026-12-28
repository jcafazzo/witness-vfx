import Foundation
import simd

/// Writes one `.witness` directory. Every method may be called from any thread; work is serialised internally.
///
/// Time zero is the first rear video frame. Motion and audio that arrive before it is known are held,
/// then trimmed to it, so every file in the bundle starts at the same instant. manifest.json is written
/// last: a bundle without one was interrupted.
final class TakeBundleWriter: @unchecked Sendable {
    struct Config {
        var takeID: String
        var slate: String
        var mode: CaptureMode
        var fps: Int
        var timecodeStartFrame: Int
        var createdAt = Date()
    }

    /// Everything the writer cannot observe for itself.
    struct Metadata {
        var device: DeviceInfo
        /// `resolution`, `codec`, `color_space`, bitrate and drops are filled in by the writer.
        var capture: CaptureStats
        var frontIntrinsicsFallback: CameraIntrinsics
        var acamIntrinsics: CameraIntrinsics
        var rigOffset: RigOffset
        var tagSizeM: Double
        var rearDepthSource: String
        var audioChannelSources: [String]
        var thermalState: String
        var notes: [String]
        var mesh: [MeshChunk]
    }

    private struct DepthIndexRow: Encodable {
        var frame: Int
        var t: Double
        var depth: String?
        var confidence: String?
        var face: String?
        var width: Int?
        var height: Int?
        var depth_scale_m: Double?
        var intrinsics: CameraIntrinsics?
        /// Row-major. Camera pose for LiDAR rows, face pose for face rows.
        var T_world_from_camera: [Double]?
        var T_world_from_face: [Double]?
        var blend_shapes: [String: Double]?
    }

    private struct FaceTopology: Encodable {
        var vertex_count: Int
        var vertex_format = "float32 little-endian xyz, metres, face-anchor space"
        var triangle_indices: [Int16]
        var texture_coordinates: [[Float]]
    }

    let url: URL
    private let config: Config
    private let files = TakeFiles()
    private let queue = DispatchQueue(label: "witness.take-writer", qos: .userInitiated)
    private let lidarQueue = DispatchQueue(label: "witness.lidar-png", qos: .userInitiated)
    private let trueDepthQueue = DispatchQueue(label: "witness.truedepth-png", qos: .userInitiated)
    private let rearVideo: VideoStreamWriter
    private let frontVideo: VideoStreamWriter
    private let poseLog: JSONLinesWriter
    private let lidarIndex: JSONLinesWriter
    private let trueDepthIndex: JSONLinesWriter
    private let audio: WAV24Writer

    private var acceptsVideo = true
    private var startTime: TimeInterval?
    private var lastRearTime: TimeInterval = 0
    private var lastFrontTime: TimeInterval?
    private var frontIndex = 0
    private var droppedFrames = 0
    private var droppedFront = 0
    private var droppedDepth = 0
    private var rearIntrinsics: CameraIntrinsics?
    private var frontIntrinsics: CameraIntrinsics?
    private var bars = PoseIMUSample.CaptureBars()
    private var wroteTopology = false
    private var firstError: Error?

    private var pendingIMU: [IMUSample] = []
    private var poses: [CameraPose] = []
    private var levels: [(time: TimeInterval, db: PoseIMUSample.AudioLevels)] = []

    private var pendingAudio: [(channels: [[Float]], time: TimeInterval)] = []
    private var audioStarted = false
    private var audioPadding = 0

    private let backlogLock = NSLock()
    private var backlog = 0

    init(config: Config, in parent: URL) throws {
        self.config = config
        url = parent.appendingPathComponent("\(config.takeID).witness", isDirectory: true)
        let manager = FileManager.default
        guard !manager.fileExists(atPath: url.path) else { throw TakeError.message("\(config.takeID) already exists") }
        for folder in [url, url.appendingPathComponent(files.truedepthDir), url.appendingPathComponent(files.lidarDir)] {
            try manager.createDirectory(at: folder, withIntermediateDirectories: true)
        }
        let fps = Double(config.fps)
        rearVideo = VideoStreamWriter(url: url.appendingPathComponent(files.rearRGB), fps: fps)
        frontVideo = VideoStreamWriter(url: url.appendingPathComponent(files.frontRGB), fps: fps)
        poseLog = try JSONLinesWriter(url: url.appendingPathComponent(files.poseIMU))
        lidarIndex = try JSONLinesWriter(url: url.appendingPathComponent("\(files.lidarDir)/index.jsonl"))
        trueDepthIndex = try JSONLinesWriter(url: url.appendingPathComponent("\(files.truedepthDir)/index.jsonl"))
        audio = try WAV24Writer(url: url.appendingPathComponent(files.audio4ch), channels: 4, sampleRate: 48_000)
    }

    // MARK: Ingest

    func append(_ frame: RearFrame) { queue.async { self.write(frame) } }
    func append(_ frame: FrontFrame) { queue.async { self.write(frame) } }

    func append(_ sample: IMUSample) {
        queue.async {
            if let start = self.startTime, sample.time < start { return }
            self.pendingIMU.append(sample)
            self.flushIMU(final: false)
        }
    }

    /// Four planar 48 kHz channels in front, back, left, right order; `time` is the first sample's host time.
    func appendAudio(_ channels: [[Float]], time: TimeInterval) {
        queue.async {
            if self.startTime == nil {
                self.pendingAudio.append((channels, time))
                if self.pendingAudio.count > 200 { self.pendingAudio.removeFirst() }
            } else {
                self.write(audio: channels, time: time)
            }
        }
    }

    /// Stops accepting frames while late audio and motion samples drain in.
    func stopVideo() { queue.async { self.acceptsVideo = false } }

    // MARK: Video and depth

    private func write(_ frame: RearFrame) {
        guard acceptsVideo else { return }
        if startTime == nil { begin(at: frame.time) }
        guard let start = startTime else { return }
        if rearVideo.frameCount > 0 {
            let missed = Int(((frame.time - lastRearTime) * Double(config.fps)).rounded()) - 1
            droppedFrames += max(0, missed)
        }
        guard rearVideo.append(frame.pixelBuffer, at: frame.time - start) else {
            record(rearVideo.error)
            return // Counted by the gap check when the next frame lands.
        }
        lastRearTime = frame.time
        let index = rearVideo.frameCount - 1
        rearIntrinsics = frame.intrinsics
        bars = frame.bars

        if var pose = frame.pose {
            if let previous = poses.last {
                pose.distance = previous.distance + simd_distance(previous.position, pose.position)
            }
            poses.append(pose)
        }
        flushIMU(final: false)

        var row = DepthIndexRow(frame: index, t: frame.time - start)
        row.T_world_from_camera = frame.pose.map(Self.rowMajor)
        if let depth = frame.depth, let name = store(depth, folder: files.lidarDir, index: index, on: lidarQueue) {
            row.depth = name
            row.confidence = depth.confidence == nil ? nil : String(format: "conf_%06d.u8", index)
            row.width = depth.width
            row.height = depth.height
            row.depth_scale_m = DepthMap.scaleM
            row.intrinsics = frame.intrinsics.scaled(toWidth: depth.width, height: depth.height)
        }
        attempt { try lidarIndex.append(row) }
    }

    private func write(_ frame: FrontFrame) {
        guard acceptsVideo, let start = startTime, frame.time >= start else { return }
        if let last = lastFrontTime, frame.time <= last { return }
        lastFrontTime = frame.time
        var index = frontIndex
        if let pixels = frame.pixelBuffer {
            guard frontVideo.append(pixels, at: frame.time - start) else {
                droppedFront += 1
                record(frontVideo.error)
                return
            }
            index = frontVideo.frameCount - 1
        } else {
            // Face-only rows share the rear camera's frame numbering.
            index = max(0, rearVideo.frameCount - 1)
        }
        frontIndex = index + 1
        if let intrinsics = frame.intrinsics { frontIntrinsics = intrinsics }

        var row = DepthIndexRow(frame: index, t: frame.time - start)
        if let depth = frame.depth, let name = store(depth, folder: files.truedepthDir, index: index, on: trueDepthQueue) {
            row.depth = name
            row.width = depth.width
            row.height = depth.height
            row.depth_scale_m = DepthMap.scaleM
            row.intrinsics = frame.intrinsics?.scaled(toWidth: depth.width, height: depth.height)
        }
        if let face = frame.face {
            let name = String(format: "face_%06d.f32", index)
            let folder = url.appendingPathComponent(files.truedepthDir)
            var packed = [Float]()
            packed.reserveCapacity(face.vertices.count * 3)
            for vertex in face.vertices { packed.append(contentsOf: [vertex.x, vertex.y, vertex.z]) }
            attempt {
                try packed.withUnsafeBufferPointer { try Data(buffer: $0).write(to: folder.appendingPathComponent(name)) }
                if !wroteTopology {
                    let topology = FaceTopology(vertex_count: face.vertices.count, triangle_indices: face.triangleIndices,
                                                texture_coordinates: face.textureCoordinates.map { [$0.x, $0.y] })
                    try JSONEncoder().encode(topology).write(to: folder.appendingPathComponent("face_topology.json"))
                    wroteTopology = true
                }
            }
            row.face = name
            row.T_world_from_face = Self.rowMajor(face.transform)
            row.blend_shapes = face.blendShapes
        }
        attempt { try trueDepthIndex.append(row) }
    }

    /// PNG encoding runs off the ingest queue. Returns nil (and counts a drop) if encoding has fallen behind.
    private func store(_ depth: DepthMap, folder: String, index: Int, on encoder: DispatchQueue) -> String? {
        let accepted = backlogLock.withLock { () -> Bool in
            guard backlog < 24 else { return false }
            backlog += 1
            return true
        }
        guard accepted else {
            droppedDepth += 1
            return nil
        }
        let name = String(format: "depth_%06d.png", index)
        let directory = url.appendingPathComponent(folder)
        encoder.async {
            do {
                try DepthPNG.write(depth, to: directory.appendingPathComponent(name))
                if let confidence = depth.confidence {
                    try Data(confidence).write(to: directory.appendingPathComponent(String(format: "conf_%06d.u8", index)))
                }
            } catch {
                self.queue.async { self.record(error) }
            }
            self.backlogLock.withLock { self.backlog -= 1 }
        }
        return name
    }

    private func begin(at time: TimeInterval) {
        startTime = time
        pendingIMU.removeAll { $0.time < time }
        let held = pendingAudio
        pendingAudio = []
        for buffer in held { write(audio: buffer.channels, time: buffer.time) }
    }

    // MARK: Audio

    private func write(audio channels: [[Float]], time: TimeInterval) {
        guard let start = startTime, let count = channels.map(\.count).min(), count > 0 else { return }
        let expected = Int(((time - start) * 48_000).rounded())
        var skip = 0
        if !audioStarted {
            skip = max(0, -expected)
            if skip >= count { return }
        }
        // Fill the lead-in, and any interruption longer than 100 ms, so later audio stays in sync.
        let gap = expected + skip - audio.frames
        if gap > (audioStarted ? 4_800 : 0) {
            attempt { try audio.appendSilence(gap) }
            audioPadding += gap
        }
        audioStarted = true
        attempt { try audio.append(channels, from: skip) }

        var offset = skip
        while offset < count {
            let end = min(count, offset + 1_600)
            let db = channels.map { AudioLevel.decibels($0[offset..<end]) }
            levels.append((time + Double(offset) / 48_000, AudioLevel.summary(db)))
            offset = end
        }
    }

    // MARK: Pose and IMU

    /// Rows wait until the camera pose on each side of them and their audio level are known.
    private func flushIMU(final: Bool) {
        guard let start = startTime, let newest = pendingIMU.last?.time else { return }
        let end = lastRearTime + 1 / Double(config.fps)
        var ready = newest - 0.25
        if !acceptsVideo { ready = min(ready, end) }
        if config.mode == .arkit { ready = min(ready, poses.last?.time ?? -.infinity) }
        var consumed = 0
        for sample in pendingIMU {
            guard final || sample.time <= ready else { break }
            consumed += 1
            if final, sample.time > end { continue }
            attempt { try poseLog.append(row(for: sample, start: start)) }
        }
        pendingIMU.removeFirst(consumed)
    }

    private func row(for sample: IMUSample, start: TimeInterval) -> PoseIMUSample {
        while poses.count > 2, poses[1].time <= sample.time { poses.removeFirst() }
        while levels.count > 1, levels[1].time <= sample.time { levels.removeFirst() }

        var position: SIMD3<Double>?, distance: Double?
        var rotation = sample.cameraRotation
        var tracking = "imu_only"
        if let before = poses.first {
            let after = poses.count > 1 ? poses[1] : before
            let span = after.time - before.time
            let blend = span > 0 ? min(1, max(0, (sample.time - before.time) / span)) : 0
            position = simd_mix(before.position, after.position, SIMD3(repeating: blend))
            rotation = simd_slerp(before.rotation, after.rotation, blend)
            distance = before.distance + (after.distance - before.distance) * blend
            tracking = sample.time > after.time + 0.1 ? "held" : after.tracking
        }

        let t = sample.time - start
        let frame = Int(t * Double(config.fps) + 1e-6)
        let force = IMUSample.cameraAxes(sample.specificForce)
        return PoseIMUSample(
            frame: frame, t: t,
            tc: Timecode.string(frames: config.timecodeStartFrame + frame, fps: config.fps),
            pos: position.map(Self.array), quat: Self.wxyz(rotation), eulerDeg: Self.euler(rotation),
            gyroRadS: Self.array(IMUSample.cameraAxes(sample.gyro)),
            accelG: Self.array(force), accelMagG: simd_length(force), distTravelledM: distance,
            magUT: sample.magnetic.map { Self.array(IMUSample.cameraAxes($0)) },
            magCalibrated: sample.magnetic == nil ? nil : sample.magneticIsCalibrated,
            attitude: .init(quat: Self.wxyz(sample.attitude), rollRad: sample.roll, pitchRad: sample.pitch, yawRad: sample.yaw),
            tracking: tracking,
            audioDB: levels.first.flatMap { $0.time <= sample.time ? $0.db : nil },
            captureBars: bars)
    }

    // MARK: Finish

    func finish(_ metadata: Metadata) async throws -> URL {
        // Drain ingest, then the encoders, then close files.
        await barrier(queue)
        await barrier(lidarQueue)
        await barrier(trueDepthQueue)
        await barrier(queue)
        await rearVideo.finish()
        await frontVideo.finish()
        return try await withCheckedThrowingContinuation { continuation in
            queue.async { continuation.resume(with: Result { try self.close(metadata) }) }
        }
    }

    private func barrier(_ target: DispatchQueue) async {
        await withCheckedContinuation { continuation in target.async { continuation.resume() } }
    }

    private func close(_ metadata: Metadata) throws -> URL {
        guard let start = startTime, rearVideo.frameCount > 0, let rear = rearIntrinsics else {
            // Only this take's own, empty directory.
            try? FileManager.default.removeItem(at: url)
            throw firstError ?? TakeError.message("No rear camera frames arrived, so no take was saved")
        }
        let duration = lastRearTime - start + 1 / Double(config.fps)
        flushIMU(final: true)
        attempt { try poseLog.close() }
        attempt { try lidarIndex.close() }
        attempt { try trueDepthIndex.close() }

        let length = Int((duration * 48_000).rounded())
        if audio.frames < length {
            audioPadding += length - audio.frames
            attempt { try audio.appendSilence(length - audio.frames) }
        }
        attempt { try audio.close(trimmedTo: length) }
        if !metadata.mesh.isEmpty {
            attempt { try writeMesh(metadata.mesh, to: url.appendingPathComponent("\(files.lidarDir)/scene_mesh.obj")) }
        }
        record(rearVideo.error)
        record(frontVideo.error)

        var stats = metadata.capture
        stats.resolution = "\(rearVideo.width)x\(rearVideo.height)"
        stats.codec = "HEVC"
        stats.colorSpace = rearVideo.colorSpace
        stats.timecodeStart = Timecode.string(frames: config.timecodeStartFrame, fps: config.fps)
        stats.droppedFrames = droppedFrames
        if let bytes = try? rearVideo.url.resourceValues(forKeys: [.fileSizeKey]).fileSize {
            stats.bitrateMbps = Double(bytes) * 8 / duration / 1_000_000
        }

        let hasFront = frontVideo.frameCount > 0
        var notes = metadata.notes
        if !hasFront, config.mode == .arkit {
            notes.append("ARKit exposes no front camera image or depth map during world tracking; truedepth_dir holds the tracked face mesh instead.")
        }
        if let firstError { notes.append("Write error during take: \(firstError.localizedDescription)") }

        let provenance = CaptureProvenance(
            captureMode: config.mode.rawValue,
            truedepthKind: config.mode == .arkit ? "arkit_face_mesh" : "depth_png_uint16_mm",
            rearDepthSource: metadata.rearDepthSource,
            frontIntrinsicsSource: frontIntrinsics == nil ? "nominal_field_of_view" : "measured",
            acamIntrinsicsSource: "nominal_lens_settings",
            audioChannelSources: metadata.audioChannelSources,
            audioPaddedSamples: audioPadding,
            frontFramesDropped: droppedFront,
            depthFramesDropped: droppedDepth,
            missingFiles: (hasFront ? [] : [files.frontRGB]) + [files.acamRaw],
            thermalState: metadata.thermalState,
            conventions: [
                "world": "right-handed, Y up, metres",
                "camera_axes": "ARKit: +x right, +y up, +z towards the viewer, landscape-right",
                "quat": "w,x,y,z camera-to-world",
                "imu_axes": "gyro_rad_s, accel_g and mag_ut are in camera axes",
                "matrices": "row-major 4x4",
                "time": "t=0 is the first rear video frame; audio sample 0 is t=0",
                "pose_frame": "frame is floor(t*fps); video frame numbers are in the index.jsonl files",
            ],
            notes: notes)

        let manifest = TakeManifest(
            takeID: config.takeID, slate: config.slate, createdAt: ISO8601DateFormatter().string(from: config.createdAt),
            device: metadata.device, capture: stats, durationSec: duration, frameCount: rearVideo.frameCount,
            intrinsics: IntrinsicsSet(front: frontIntrinsics ?? metadata.frontIntrinsicsFallback, rear: rear,
                                      acam: metadata.acamIntrinsics),
            rigOffset: metadata.rigOffset, audio: AudioConfig(), files: files,
            tagSizeM: metadata.tagSizeM, provenance: provenance)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        try encoder.encode(manifest).write(to: url.appendingPathComponent("manifest.json"), options: .atomic)
        return url
    }

    private func writeMesh(_ chunks: [MeshChunk], to target: URL) throws {
        FileManager.default.createFile(atPath: target.path, contents: nil)
        let handle = try FileHandle(forWritingTo: target)
        defer { try? handle.close() }
        try handle.write(contentsOf: Data("# Witness LiDAR scene mesh: ARKit world, Y up, metres\n".utf8))
        var base = 1
        for (index, chunk) in chunks.enumerated() {
            var text = "o anchor_\(index)\n"
            for v in chunk.vertices { text += "v \(v.x) \(v.y) \(v.z)\n" }
            for i in stride(from: 0, to: chunk.indices.count - 2, by: 3) {
                text += "f \(Int(chunk.indices[i]) + base) \(Int(chunk.indices[i + 1]) + base) \(Int(chunk.indices[i + 2]) + base)\n"
            }
            base += chunk.vertices.count
            try handle.write(contentsOf: Data(text.utf8))
        }
    }

    // MARK: Helpers

    private func attempt(_ work: () throws -> Void) {
        do { try work() } catch { record(error) }
    }

    private func record(_ error: Error?) { firstError = firstError ?? error }

    private static func array(_ v: SIMD3<Double>) -> [Double] { [v.x, v.y, v.z] }
    private static func wxyz(_ q: simd_quatd) -> [Double] { [q.real, q.imag.x, q.imag.y, q.imag.z] }

    /// Same convention as the pipeline: fixed-axis XYZ with pitch about x, yaw about y, roll about z.
    private static func euler(_ q: simd_quatd) -> PoseIMUSample.Euler {
        let m = simd_double3x3(q), degrees = 180 / Double.pi
        return .init(roll: atan2(m[0][1], m[0][0]) * degrees,
                     pitch: atan2(m[1][2], m[2][2]) * degrees,
                     yaw: asin(max(-1, min(1, -m[0][2]))) * degrees)
    }

    private static func rowMajor(_ m: simd_float4x4) -> [Double] {
        (0..<4).flatMap { row in (0..<4).map { Double(m[$0][row]) } }
    }

    private static func rowMajor(_ pose: CameraPose) -> [Double] {
        let r = simd_double3x3(pose.rotation), p = pose.position
        return (0..<3).flatMap { [r[0][$0], r[1][$0], r[2][$0], p[$0]] } + [0, 0, 0, 1]
    }
}

enum AudioLevel {
    static let floor = -120.0

    static func decibels(_ samples: ArraySlice<Float>) -> Double {
        guard !samples.isEmpty else { return floor }
        let power = samples.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(samples.count)
        return power.isFinite ? 10 * log10(power + 1e-12) : floor
    }

    /// Azimuth is an energy-difference estimate: 0° front, +90° right.
    static func summary(_ db: [Double]) -> PoseIMUSample.AudioLevels {
        let amplitude = db.map { $0 <= floor + 1 ? 0 : pow(10, $0 / 20) }
        let side = amplitude[3] - amplitude[2]
        let azimuth: Double
        if amplitude[1] > 0 {
            azimuth = atan2(side, amplitude[0] - amplitude[1]) * 180 / .pi
        } else {
            // No rear channel: stereo pan only.
            let total = amplitude[2] + amplitude[3]
            azimuth = total > 0 ? 90 * side / total : 0
        }
        let live = db.filter { $0 > floor + 1 }
        let mean = live.isEmpty ? floor : live.reduce(0, +) / Double(live.count)
        return .init(front: db[0], back: db[1], left: db[2], right: db[3],
                     azimuthDeg: azimuth, energy: max(0, min(1, 1 + mean / 60)))
    }
}
