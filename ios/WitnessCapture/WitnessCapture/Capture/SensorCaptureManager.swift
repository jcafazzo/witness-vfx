import ARKit
import AVFoundation
import Combine
import UIKit

/// Owns every sensor and routes samples to the active take.
///
/// Published state changes on the main thread. Camera, motion and audio callbacks arrive on their own
/// queues and touch only `live`, which is lock-protected.
final class SensorCaptureManager: NSObject, ObservableObject, ARSessionDelegate {
    static let fps = 30

    enum Readiness { case ready, degraded, offline }

    struct SensorState: Equatable {
        var readiness: Readiness = .offline
        var detail = "offline"
    }

    struct SystemStatus: Equatable {
        var thermal = ProcessInfo.ThermalState.nominal
        var batteryPct: Int?
        var diskFreeGB = 0.0
    }

    // MARK: Published

    @Published private(set) var mode = CaptureMode.arkit
    @Published private(set) var isRecording = false
    @Published private(set) var isFinishing = false
    @Published private(set) var recordingStart: Date?
    @Published private(set) var timecodeStartFrame = 0
    @Published private(set) var measuredFps = 0.0
    @Published private(set) var audioLevels = Array(repeating: AudioLevel.floor, count: 4)
    @Published private(set) var system = SystemStatus()
    @Published private(set) var trueDepth = SensorState()
    @Published private(set) var lidar = SensorState()
    @Published private(set) var imu = SensorState()
    @Published private(set) var audioState = SensorState()
    @Published private(set) var trackingLabel = "—"
    @Published private(set) var lastTake: URL?
    @Published private(set) var takes: [URL] = []
    @Published var message: String?
    @Published var settings = RigSettings.load() { didSet { settings.save() } }

    let arSession = ARSession()
    let multiCam = MultiCamFallbackSession()

    // MARK: Private

    private struct Live {
        var writer: TakeBundleWriter?
        var rearFrames = 0, imuSamples = 0
        var lastRear = -Double.infinity, lastFront = -Double.infinity
        var lastDepth = -Double.infinity, lastIMU = -Double.infinity
        var levels = Array(repeating: AudioLevel.floor, count: 4)
        var tracking = "—"
        var bars = PoseIMUSample.CaptureBars()
        var rearIntrinsics: CameraIntrinsics?
        var acceptsAR = false
    }

    private let lock = NSLock()
    private var live = Live()
    private let arQueue = DispatchQueue(label: "witness.arkit", qos: .userInteractive)
    private let motion = MotionLogger()
    private let audio = FourChannelAudioRecorder()
    private var timer: Timer?
    private var tickCount = 0
    private var rateWindow = (time: 0.0, frames: 0, imu: 0)
    private var imuRate = 0.0
    private var isActive = false
    private var backgroundTask = UIBackgroundTaskIdentifier.invalid

    private func withLive<T>(_ body: (inout Live) -> T) -> T { lock.withLock { body(&live) } }
    private var now: TimeInterval { ProcessInfo.processInfo.systemUptime }

    static var documents: URL { FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0] }

    override init() {
        super.init()
        arSession.delegate = self
        arSession.delegateQueue = arQueue
        UIDevice.current.isBatteryMonitoringEnabled = true

        motion.onSample = { [weak self] sample in
            guard let self else { return }
            let writer = self.withLive { live -> TakeBundleWriter? in
                live.imuSamples += 1
                live.lastIMU = sample.time
                return live.writer
            }
            writer?.append(sample)
        }
        audio.onAudio = { [weak self] channels, time in
            self?.withLive { $0.writer }?.appendAudio(channels, time: time)
        }
        audio.onLevels = { [weak self] levels in self?.withLive { $0.levels = levels } }
        audio.onStateChange = { [weak self] in DispatchQueue.main.async { self?.refreshAudioState() } }
        multiCam.onRearFrame = { [weak self] frame in self?.receive(rear: frame) }
        multiCam.onFrontFrame = { [weak self] frame in self?.receive(front: frame) }
        multiCam.onError = { [weak self] text in
            DispatchQueue.main.async {
                guard let self, self.isActive, self.mode == .multiCam else { return }
                self.message = text
            }
        }
        refreshTakes()
    }

    // MARK: Lifecycle

    func activate() {
        guard !isActive else { return }
        isActive = true
        UIApplication.shared.isIdleTimerDisabled = true
        motion.start()
        refreshSystem()
        timer = Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { [weak self] _ in self?.tick() }
        Task { @MainActor in
            let camera = await AVCaptureDevice.requestAccess(for: .video)
            let microphone = await AVAudioApplication.requestRecordPermission()
            guard self.isActive else { return }
            if camera { self.startCameras() } else { self.message = "Camera access is off. Turn it on in Settings › Witness." }
            if microphone { self.startAudio() } else { self.message = "Microphone access is off. Turn it on in Settings › Witness." }
        }
    }

    func suspend() {
        guard isActive else { return }
        isActive = false
        if isRecording { stopRecording() }
        timer?.invalidate()
        timer = nil
        // A take that is finishing still needs the last motion and audio samples; those sensors stop in `finished`.
        stopCameras()
        if !isFinishing { stopLightSensors() }
        UIApplication.shared.isIdleTimerDisabled = false
    }

    func setMode(_ newMode: CaptureMode) {
        guard newMode != mode, !isRecording, !isFinishing else { return }
        guard newMode != .multiCam || MultiCamFallbackSession.isSupported else {
            message = "This device cannot run the front and rear cameras together outside ARKit."
            return
        }
        stopCameras()
        mode = newMode
        startCameras()
    }

    private func startCameras() {
        withLive { live in
            live.acceptsAR = mode == .arkit
            live.tracking = mode == .arkit ? "initialising" : "imu_only"
            live.rearIntrinsics = nil
            live.bars = .init()
        }
        switch mode {
        case .arkit:
            guard ARWorldTrackingConfiguration.isSupported else {
                message = "ARKit world tracking is not available on this device."
                return
            }
            // ARKit and AVCapture cannot share the cameras, so wait until multi-cam has let go.
            multiCam.stop { [weak self] in
                DispatchQueue.main.async {
                    guard let self, self.isActive, self.mode == .arkit else { return }
                    self.arSession.run(Self.worldConfiguration(), options: [.resetTracking, .removeExistingAnchors])
                }
            }
        case .multiCam:
            arSession.pause()
            multiCam.start { [weak self] error in
                guard let error else { return }
                DispatchQueue.main.async { self?.message = error.localizedDescription }
            }
        }
    }

    private func stopCameras() {
        withLive { $0.acceptsAR = false }
        arSession.pause()
        multiCam.stop()
    }

    private func stopLightSensors() {
        motion.stop()
        audio.stop()
    }

    private func startAudio() {
        do { try audio.start() } catch { message = "Audio: \(error.localizedDescription)" }
        refreshAudioState()
    }

    // MARK: ARKit

    static func worldConfiguration() -> ARWorldTrackingConfiguration {
        let configuration = ARWorldTrackingConfiguration()
        configuration.worldAlignment = .gravity
        configuration.isAutoFocusEnabled = true
        if ARWorldTrackingConfiguration.supportsSceneReconstruction(.mesh) {
            configuration.sceneReconstruction = .mesh
        }
        for semantics in [ARConfiguration.FrameSemantics.sceneDepth, .smoothedSceneDepth]
        where ARWorldTrackingConfiguration.supportsFrameSemantics(configuration.frameSemantics.union(semantics)) {
            configuration.frameSemantics.insert(semantics)
        }
        if ARWorldTrackingConfiguration.supportsUserFaceTracking {
            configuration.userFaceTrackingEnabled = true
        }
        // 1920x1440 keeps the full 4:3 field of view that the LiDAR map covers.
        let formats = ARWorldTrackingConfiguration.supportedVideoFormats.filter {
            $0.framesPerSecond == fps && $0.imageResolution.width <= 1920
        }
        if let best = formats.max(by: {
            $0.imageResolution.width * $0.imageResolution.height < $1.imageResolution.width * $1.imageResolution.height
        }) {
            configuration.videoFormat = best
        }
        return configuration
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        guard withLive({ $0.acceptsAR }) else { return }
        let camera = frame.camera
        // Raw scene depth is written; the smoothed map lags motion and is only a stand-in.
        let sceneDepth = frame.sceneDepth ?? frame.smoothedSceneDepth
        let depth = sceneDepth.flatMap { DepthMap(depth: $0.depthMap, confidence: $0.confidenceMap) }
        let tracking = Self.describe(camera.trackingState)
        withLive { $0.tracking = tracking }
        let size = camera.imageResolution
        receive(rear: RearFrame(
            pixelBuffer: frame.capturedImage, time: frame.timestamp,
            intrinsics: CameraIntrinsics(matrix: camera.intrinsics, width: Int(size.width), height: Int(size.height)),
            pose: CameraPose(time: frame.timestamp, transform: camera.transform, tracking: tracking),
            depth: depth, bars: .init()))

        if let face = frame.anchors.lazy.compactMap({ $0 as? ARFaceAnchor }).first(where: \.isTracked) {
            let shapes = Dictionary(uniqueKeysWithValues: face.blendShapes.map { ($0.key.rawValue, $0.value.doubleValue) })
            receive(front: FrontFrame(
                pixelBuffer: nil, time: frame.timestamp, intrinsics: nil, depth: nil,
                face: FaceSample(vertices: face.geometry.vertices, transform: face.transform, blendShapes: shapes,
                                 triangleIndices: face.geometry.triangleIndices,
                                 textureCoordinates: face.geometry.textureCoordinates)))
        }
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        DispatchQueue.main.async { self.message = "ARKit: \(error.localizedDescription)" }
    }

    func sessionWasInterrupted(_ session: ARSession) {
        withLive { $0.tracking = "interrupted" }
    }

    private static func describe(_ state: ARCamera.TrackingState) -> String {
        switch state {
        case .normal: return "normal"
        case .notAvailable: return "not_available"
        case .limited(.initializing): return "limited_initialising"
        case .limited(.excessiveMotion): return "limited_motion"
        case .limited(.insufficientFeatures): return "limited_features"
        case .limited(.relocalizing): return "limited_relocalising"
        case .limited: return "limited"
        }
    }

    // MARK: Routing

    private func receive(rear frame: RearFrame) {
        var frame = frame
        let writer = withLive { live -> TakeBundleWriter? in
            live.rearFrames += 1
            live.lastRear = frame.time
            live.rearIntrinsics = frame.intrinsics
            live.bars.rear = frame.depth?.validFraction ?? 0
            if frame.depth != nil { live.lastDepth = frame.time }
            frame.bars = live.bars
            return live.writer
        }
        writer?.append(frame)
    }

    private func receive(front frame: FrontFrame) {
        let writer = withLive { live -> TakeBundleWriter? in
            live.lastFront = frame.time
            live.bars.front = frame.face != nil ? 1 : (frame.depth?.validFraction ?? 0)
            return live.writer
        }
        writer?.append(frame)
    }

    // MARK: Recording

    var canRecord: Bool { !isFinishing && (isRecording || now - withLive { $0.lastRear } < 1) }

    func toggleRecording() { isRecording ? stopRecording() : startRecording() }

    private func startRecording() {
        guard !isRecording, !isFinishing else { return }
        guard now - withLive({ $0.lastRear }) < 1 else {
            message = "No camera frames yet. Wait for the live view, then record."
            return
        }
        refreshSystem()
        guard system.diskFreeGB > 1 else {
            message = "Less than 1 GB free. Copy takes off the phone first."
            return
        }
        var clip = settings.nextClip
        func takeID() -> String { String(format: "C%04d", clip) }
        while FileManager.default.fileExists(atPath: Self.documents.appendingPathComponent("\(takeID()).witness").path) { clip += 1 }
        let start = Date()
        let startFrame = Timecode.timeOfDayFrames(start, fps: Self.fps)
        do {
            let writer = try TakeBundleWriter(config: .init(takeID: takeID(), slate: settings.slate, mode: mode, fps: Self.fps,
                                                            timecodeStartFrame: startFrame, createdAt: start),
                                              in: Self.documents)
            settings.nextClip = clip
            timecodeStartFrame = startFrame
            recordingStart = start
            isRecording = true
            withLive { $0.writer = writer }
            UIImpactFeedbackGenerator(style: .heavy).impactOccurred()
        } catch {
            message = error.localizedDescription
        }
    }

    private func stopRecording() {
        guard isRecording, let writer = withLive({ $0.writer }) else { return }
        writer.stopVideo()
        isRecording = false
        isFinishing = true
        recordingStart = nil
        UIImpactFeedbackGenerator(style: .medium).impactOccurred()
        backgroundTask = UIApplication.shared.beginBackgroundTask(withName: "Finish take") { [weak self] in self?.endBackgroundTask() }
        let metadata = makeMetadata()
        Task { @MainActor in
            // Microphone buffers arrive about 100 ms late.
            try? await Task.sleep(for: .milliseconds(300))
            self.withLive { $0.writer = nil }
            do {
                self.lastTake = try await writer.finish(metadata)
                self.settings.take += 1
                self.settings.nextClip += 1
            } catch {
                self.message = "Take not saved: \(error.localizedDescription)"
            }
            self.finished()
        }
    }

    private func finished() {
        isFinishing = false
        refreshTakes()
        if !isActive { stopLightSensors() }
        endBackgroundTask()
    }

    private func endBackgroundTask() {
        guard backgroundTask != .invalid else { return }
        UIApplication.shared.endBackgroundTask(backgroundTask)
        backgroundTask = .invalid
    }

    private func makeMetadata() -> TakeBundleWriter.Metadata {
        refreshSystem()
        let camera = mode == .arkit ? ARWorldTrackingConfiguration.configurableCaptureDeviceForPrimaryCamera : multiCam.rearDevice
        let rear = withLive { $0.rearIntrinsics }
        var stats = CaptureStats(resolution: "", fps: Double(Self.fps), codec: "", colorSpace: "", timecodeStart: "")
        stats.acamFps = settings.acamFps
        stats.lensMM = rear.map { (36 * $0.fx / Double($0.width) * 10).rounded() / 10 }
        stats.diskFreeGB = (system.diskFreeGB * 10).rounded() / 10
        stats.batteryPct = system.batteryPct
        if let camera {
            stats.apertureF = (Double(camera.lensAperture) * 100).rounded() / 100
            let exposure = camera.exposureDuration.seconds
            if exposure.isFinite, exposure > 0 { stats.shutterDenom = Int((1 / exposure).rounded()) }
            stats.iso = Int(camera.iso)
            stats.wbK = Self.kelvin(camera).map { Int($0) }
            stats.zoom = String(format: "%.1fx", camera.videoZoomFactor)
        }

        var sensors = ["IMU 100Hz", "Audio \(audio.inputChannels)ch"]
        if trueDepth.readiness != .offline { sensors.insert("TrueDepth", at: 0) }
        if lidar.readiness == .ready { sensors.insert("LiDAR", at: 0) }
        let hasLidar = mode == .arkit ? ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) : multiCam.rearHasDepth
        var notes: [String] = []
        if audio.inputChannels < 4 {
            notes.append("Audio input had \(audio.inputChannels) channel(s); see audio_channel_sources for which of the four are real.")
        }
        return .init(
            device: DeviceInfo(model: DeviceProfile.current.name, iosVersion: UIDevice.current.systemVersion, sensors: sensors),
            capture: stats, frontIntrinsicsFallback: Self.nominalFrontIntrinsics(), acamIntrinsics: settings.acamIntrinsics,
            rigOffset: settings.rigOffset, tagSizeM: settings.tagSizeMM / 1000,
            rearDepthSource: hasLidar ? (mode == .arkit ? "arkit_scene_depth" : "avcapture_lidar") : "none",
            audioChannelSources: audio.channelSources, thermalState: system.thermal.label, notes: notes,
            mesh: mode == .arkit ? Self.meshChunks(arSession.currentFrame?.anchors ?? []) : [])
    }

    private static func nominalFrontIntrinsics() -> CameraIntrinsics {
        let camera = AVCaptureDevice.default(.builtInTrueDepthCamera, for: .video, position: .front)
            ?? AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front)
        guard let format = camera?.activeFormat else { return .fromFieldOfView(degrees: 70, width: 1920, height: 1080) }
        let size = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
        return .fromFieldOfView(degrees: Double(format.videoFieldOfView), width: Int(size.width), height: Int(size.height))
    }

    private static func kelvin(_ camera: AVCaptureDevice) -> Float? {
        var gains = camera.deviceWhiteBalanceGains
        let limit = camera.maxWhiteBalanceGain
        // Out-of-range gains raise an exception in the conversion below.
        guard gains.redGain > 0, gains.greenGain > 0, gains.blueGain > 0 else { return nil }
        gains.redGain = min(limit, max(1, gains.redGain))
        gains.greenGain = min(limit, max(1, gains.greenGain))
        gains.blueGain = min(limit, max(1, gains.blueGain))
        return camera.temperatureAndTintValues(for: gains).temperature
    }

    private static func meshChunks(_ anchors: [ARAnchor]) -> [MeshChunk] {
        anchors.compactMap { $0 as? ARMeshAnchor }.map { anchor in
            let source = anchor.geometry.vertices, faces = anchor.geometry.faces
            var vertices: [SIMD3<Float>] = []
            vertices.reserveCapacity(source.count)
            for index in 0..<source.count {
                let pointer = source.buffer.contents().advanced(by: source.offset + source.stride * index)
                    .assumingMemoryBound(to: Float.self)
                let world = anchor.transform * SIMD4(pointer[0], pointer[1], pointer[2], 1)
                vertices.append(SIMD3(world.x, world.y, world.z))
            }
            let count = faces.count * faces.indexCountPerPrimitive
            let base = faces.buffer.contents()
            let indices: [UInt32] = (0..<count).map {
                faces.bytesPerIndex == 2
                    ? UInt32(base.load(fromByteOffset: $0 * 2, as: UInt16.self))
                    : base.load(fromByteOffset: $0 * 4, as: UInt32.self)
            }
            return MeshChunk(vertices: vertices, indices: indices)
        }
    }

    // MARK: HUD refresh

    private func tick() {
        tickCount += 1
        let snapshot = withLive { $0 }
        if audioLevels != snapshot.levels { audioLevels = snapshot.levels }
        if trackingLabel != snapshot.tracking { trackingLabel = snapshot.tracking }
        refreshExposureBars()
        guard tickCount % 10 == 0 else { return }

        let time = now, span = time - rateWindow.time
        if span > 0, span < 5 {
            measuredFps = Double(snapshot.rearFrames - rateWindow.frames) / span
            imuRate = Double(snapshot.imuSamples - rateWindow.imu) / span
        }
        rateWindow = (time, snapshot.rearFrames, snapshot.imuSamples)

        update(\.imu, time - snapshot.lastIMU > 0.5 ? .init()
            : .init(readiness: imuRate > 95 ? .ready : .degraded, detail: "\(Int(imuRate.rounded())) Hz"))
        update(\.lidar, time - snapshot.lastDepth > 0.5 ? .init(readiness: .offline, detail: "no depth")
            : .init(readiness: .ready, detail: "depth"))
        let frontLive = time - snapshot.lastFront < 0.5
        switch mode {
        case .arkit:
            update(\.trueDepth, !ARWorldTrackingConfiguration.supportsUserFaceTracking ? .init(readiness: .offline, detail: "unsupported")
                : frontLive ? .init(readiness: .ready, detail: "face mesh") : .init(readiness: .degraded, detail: "no face"))
        case .multiCam:
            update(\.trueDepth, !frontLive ? .init()
                : multiCam.frontHasDepth ? .init(readiness: .ready, detail: "depth+RGB") : .init(readiness: .degraded, detail: "RGB only"))
        }
        refreshAudioState()
        refreshSystem()
        if isRecording, system.diskFreeGB < 0.5 {
            stopRecording()
            message = "Recording stopped: storage is nearly full."
        }
    }

    private func update(_ path: ReferenceWritableKeyPath<SensorCaptureManager, SensorState>, _ value: SensorState) {
        if self[keyPath: path] != value { self[keyPath: path] = value }
    }

    /// Exposure, ISO and white balance as 0–1 bars for pose_imu.jsonl.
    private func refreshExposureBars() {
        guard let camera = mode == .arkit ? ARWorldTrackingConfiguration.configurableCaptureDeviceForPrimaryCamera : multiCam.rearDevice
        else { return }
        let shutter = camera.exposureDuration.seconds * Double(Self.fps)
        let low = log(Double(max(1, camera.activeFormat.minISO))), high = log(Double(max(2, camera.activeFormat.maxISO)))
        let iso = (log(Double(max(1, camera.iso))) - low) / max(0.001, high - low)
        let balance = Self.kelvin(camera).map { (Double($0) - 2500) / 7500 }
        func unit(_ value: Double) -> Double { value.isFinite ? max(0, min(1, value)) : 0 }
        withLive { live in
            live.bars.shutter = unit(shutter)
            live.bars.iso = unit(iso)
            live.bars.wb = unit(balance ?? 0)
        }
    }

    private func refreshAudioState() {
        let channels = audio.inputChannels
        update(\.audioState, !audio.isRunning ? .init()
            : channels >= 4 ? .init(readiness: .ready, detail: "4 inputs") : .init(readiness: .degraded, detail: "\(channels) of 4 inputs"))
    }

    private func refreshSystem() {
        let level = UIDevice.current.batteryLevel
        let free = try? Self.documents.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
            .volumeAvailableCapacityForImportantUsage
        let status = SystemStatus(thermal: ProcessInfo.processInfo.thermalState,
                                  batteryPct: level < 0 ? nil : Int((level * 100).rounded()),
                                  diskFreeGB: Double(free ?? 0) / 1_000_000_000)
        if status != system { system = status }
    }

    func refreshTakes() {
        let contents = (try? FileManager.default.contentsOfDirectory(at: Self.documents, includingPropertiesForKeys: nil)) ?? []
        takes = contents.filter { $0.pathExtension == "witness" }
            .sorted { $0.lastPathComponent > $1.lastPathComponent }
    }
}

extension ProcessInfo.ThermalState {
    var label: String {
        switch self {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }
}

/// Model name and screen density, needed to draw calibration tags at true size.
struct DeviceProfile {
    var name: String
    var pixelsPerInch: Double
    var densityIsKnown: Bool

    static let current: DeviceProfile = {
        var info = utsname()
        uname(&info)
        let machine = withUnsafeBytes(of: &info.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
        let known: [String: String] = [
            "iPhone13,3": "iPhone 12 Pro", "iPhone13,4": "iPhone 12 Pro Max",
            "iPhone14,2": "iPhone 13 Pro", "iPhone14,3": "iPhone 13 Pro Max",
            "iPhone15,2": "iPhone 14 Pro", "iPhone15,3": "iPhone 14 Pro Max",
            "iPhone16,1": "iPhone 15 Pro", "iPhone16,2": "iPhone 15 Pro Max",
            "iPhone17,1": "iPhone 16 Pro", "iPhone17,2": "iPhone 16 Pro Max",
        ]
        let density = machine == "iPhone13,4" || machine == "iPhone14,3" ? 458.0 : 460.0
        return DeviceProfile(name: known[machine] ?? machine, pixelsPerInch: density, densityIsKnown: known[machine] != nil)
    }()
}
