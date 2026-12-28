import AVFoundation
import simd

/// Front TrueDepth and rear LiDAR/wide streams from one AVCaptureMultiCamSession.
///
/// Each camera's colour and depth are paired by a data-output synchroniser. Both cameras are timestamped
/// on the host clock, so the two streams line up in the take. There is no world pose in this mode.
final class MultiCamFallbackSession: NSObject, AVCaptureDataOutputSynchronizerDelegate {
    static let fps = 30
    static var isSupported: Bool { AVCaptureMultiCamSession.isMultiCamSupported }

    var onRearFrame: ((RearFrame) -> Void)?
    var onFrontFrame: ((FrontFrame) -> Void)?
    var onError: ((String) -> Void)?

    let session = AVCaptureMultiCamSession()
    let rearPreview: AVCaptureVideoPreviewLayer
    let frontPreview: AVCaptureVideoPreviewLayer
    private(set) var rearDevice: AVCaptureDevice?
    private(set) var frontHasDepth = false
    private(set) var rearHasDepth = false

    private final class Stream {
        let video = AVCaptureVideoDataOutput()
        let depth = AVCaptureDepthDataOutput()
        var synchronizer: AVCaptureDataOutputSynchronizer?
        var rotated = false
        var hasDepth = false
    }

    private let sessionQueue = DispatchQueue(label: "witness.multicam.session")
    private let rearQueue = DispatchQueue(label: "witness.multicam.rear", qos: .userInteractive)
    private let frontQueue = DispatchQueue(label: "witness.multicam.front", qos: .userInteractive)
    private var rear: Stream?
    private var front: Stream?
    private var observers: [NSObjectProtocol] = []

    override init() {
        rearPreview = AVCaptureVideoPreviewLayer(sessionWithNoConnection: session)
        frontPreview = AVCaptureVideoPreviewLayer(sessionWithNoConnection: session)
        rearPreview.videoGravity = .resizeAspectFill
        frontPreview.videoGravity = .resizeAspectFill
        super.init()
        session.automaticallyConfiguresApplicationAudioSession = false
        let center = NotificationCenter.default
        observers.append(center.addObserver(forName: AVCaptureSession.runtimeErrorNotification, object: session, queue: nil) { [weak self] note in
            let error = note.userInfo?[AVCaptureSessionErrorKey] as? Error
            self?.onError?(error?.localizedDescription ?? "Camera session failed")
        })
        observers.append(center.addObserver(forName: AVCaptureSession.wasInterruptedNotification, object: session, queue: nil) { [weak self] _ in
            self?.onError?("Cameras interrupted by the system")
        })
    }

    deinit { observers.forEach(NotificationCenter.default.removeObserver) }

    func start(completion: @escaping (Error?) -> Void) {
        sessionQueue.async {
            do {
                if self.rear == nil { try self.configure() }
                self.session.startRunning()
                completion(self.session.isRunning ? nil : TakeError.message("Multi-cam session did not start"))
            } catch {
                completion(error)
            }
        }
    }

    func stop(completion: @escaping () -> Void = {}) {
        sessionQueue.async {
            if self.session.isRunning { self.session.stopRunning() }
            completion()
        }
    }

    // MARK: Configuration

    private func configure() throws {
        guard Self.isSupported else { throw TakeError.message("This device does not support multi-cam capture") }
        let discovery = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.builtInTrueDepthCamera, .builtInLiDARDepthCamera, .builtInWideAngleCamera],
            mediaType: .video, position: .unspecified)
        func device(_ type: AVCaptureDevice.DeviceType, _ position: AVCaptureDevice.Position) -> AVCaptureDevice? {
            discovery.devices.first { $0.deviceType == type && $0.position == position }
        }
        let fronts = [device(.builtInTrueDepthCamera, .front), device(.builtInWideAngleCamera, .front)].compactMap { $0 }
        let rears = [device(.builtInLiDARDepthCamera, .back), device(.builtInWideAngleCamera, .back)].compactMap { $0 }

        // Best sensors first, stepping resolution down until the hardware budget fits.
        var lastError: Error = TakeError.message("No front and rear cameras can run together")
        for front in fronts {
            for rear in rears where discovery.supportedMultiCamDeviceSets.contains(where: { $0.contains(front) && $0.contains(rear) }) {
                for maxWidth in [1920, 1280, 640] {
                    do {
                        try build(front: front, rear: rear, maxWidth: Int32(maxWidth))
                        guard session.hardwareCost <= 1 else {
                            throw TakeError.message("Multi-cam exceeds the camera hardware budget")
                        }
                        return
                    } catch {
                        lastError = error
                        tearDown()
                    }
                }
            }
        }
        throw lastError
    }

    private func tearDown() {
        session.beginConfiguration()
        session.connections.forEach(session.removeConnection)
        session.outputs.forEach(session.removeOutput)
        session.inputs.forEach(session.removeInput)
        session.commitConfiguration()
        rear = nil
        front = nil
        rearDevice = nil
        rearHasDepth = false
        frontHasDepth = false
    }

    private func build(front frontCamera: AVCaptureDevice, rear rearCamera: AVCaptureDevice, maxWidth: Int32) throws {
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        // The UI is locked to landscape-right, where the rear sensor is upright and the front one is upside down.
        rear = try addCamera(rearCamera, maxWidth: maxWidth, uprightAngle: 0, preview: rearPreview, queue: rearQueue)
        front = try addCamera(frontCamera, maxWidth: maxWidth, uprightAngle: 180, preview: frontPreview, queue: frontQueue)
        rearDevice = rearCamera
        rearHasDepth = rear?.hasDepth ?? false
        frontHasDepth = front?.hasDepth ?? false
    }

    private func addCamera(_ camera: AVCaptureDevice, maxWidth: Int32, uprightAngle: CGFloat,
                           preview: AVCaptureVideoPreviewLayer, queue: DispatchQueue) throws -> Stream {
        let wantsDepth = camera.deviceType != .builtInWideAngleCamera
        try selectFormat(for: camera, maxWidth: maxWidth, wantsDepth: wantsDepth)
        let input = try AVCaptureDeviceInput(device: camera)
        guard session.canAddInput(input) else { throw TakeError.message("Cannot add \(camera.localizedName)") }
        session.addInputWithNoConnections(input)
        guard let videoPort = input.ports(for: .video, sourceDeviceType: camera.deviceType, sourceDevicePosition: camera.position).first
        else { throw TakeError.message("\(camera.localizedName) has no video port") }

        let stream = Stream()
        stream.video.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange]
        guard session.canAddOutput(stream.video) else { throw TakeError.message("Cannot add \(camera.localizedName) video output") }
        session.addOutputWithNoConnections(stream.video)
        let videoConnection = AVCaptureConnection(inputPorts: [videoPort], output: stream.video)
        try connect(videoConnection)
        if videoConnection.isVideoMirroringSupported {
            videoConnection.automaticallyAdjustsVideoMirroring = false
            videoConnection.isVideoMirrored = false
        }
        if videoConnection.isVideoStabilizationSupported { videoConnection.preferredVideoStabilizationMode = .off }
        if videoConnection.isCameraIntrinsicMatrixDeliverySupported { videoConnection.isCameraIntrinsicMatrixDeliveryEnabled = true }
        if uprightAngle != 0, videoConnection.isVideoRotationAngleSupported(uprightAngle) {
            videoConnection.videoRotationAngle = uprightAngle
            stream.rotated = true
        }

        var outputs: [AVCaptureOutput] = [stream.video]
        if wantsDepth, camera.activeDepthDataFormat != nil,
           let depthPort = input.ports(for: .depthData, sourceDeviceType: camera.deviceType, sourceDevicePosition: camera.position).first,
           session.canAddOutput(stream.depth) {
            stream.depth.isFilteringEnabled = false
            session.addOutputWithNoConnections(stream.depth)
            try connect(AVCaptureConnection(inputPorts: [depthPort], output: stream.depth))
            outputs.append(stream.depth)
            stream.hasDepth = true
        }

        let previewConnection = AVCaptureConnection(inputPort: videoPort, videoPreviewLayer: preview)
        try connect(previewConnection)
        if previewConnection.isVideoRotationAngleSupported(uprightAngle) { previewConnection.videoRotationAngle = uprightAngle }

        let synchronizer = AVCaptureDataOutputSynchronizer(dataOutputs: outputs)
        synchronizer.setDelegate(self, queue: queue)
        stream.synchronizer = synchronizer
        return stream
    }

    private func connect(_ connection: AVCaptureConnection) throws {
        guard session.canAddConnection(connection) else { throw TakeError.message("Camera connection was refused") }
        session.addConnection(connection)
    }

    private func selectFormat(for camera: AVCaptureDevice, maxWidth: Int32, wantsDepth: Bool) throws {
        let rate = Double(Self.fps)
        func size(_ format: AVCaptureDevice.Format) -> CMVideoDimensions { CMVideoFormatDescriptionGetDimensions(format.formatDescription) }
        func depthFormat(_ format: AVCaptureDevice.Format) -> AVCaptureDevice.Format? {
            format.supportedDepthDataFormats
                .filter { [kCVPixelFormatType_DepthFloat32, kCVPixelFormatType_DepthFloat16].contains($0.formatDescription.mediaSubType.rawValue) }
                .max { size($0).width < size($1).width }
        }
        let candidates = camera.formats.filter { format in
            format.isMultiCamSupported && size(format).width <= maxWidth
                && format.formatDescription.mediaSubType.rawValue == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
                && format.videoSupportedFrameRateRanges.contains { $0.minFrameRate <= rate && rate <= $0.maxFrameRate }
                && (!wantsDepth || depthFormat(format) != nil)
        }
        func area(_ format: AVCaptureDevice.Format) -> Int { Int(size(format).width) * Int(size(format).height) }
        guard let best = candidates.max(by: { area($0) < area($1) }) else {
            throw TakeError.message("\(camera.localizedName) has no multi-cam format at \(Self.fps) fps")
        }
        try camera.lockForConfiguration()
        defer { camera.unlockForConfiguration() }
        camera.activeFormat = best
        if wantsDepth { camera.activeDepthDataFormat = depthFormat(best) }
        let duration = CMTime(value: 1, timescale: CMTimeScale(Self.fps))
        camera.activeVideoMinFrameDuration = duration
        camera.activeVideoMaxFrameDuration = duration
    }

    // MARK: Delivery

    func dataOutputSynchronizer(_ synchronizer: AVCaptureDataOutputSynchronizer,
                                didOutput collection: AVCaptureSynchronizedDataCollection) {
        let isRear = synchronizer === rear?.synchronizer
        guard let stream = isRear ? rear : front,
              let video = collection.synchronizedData(for: stream.video) as? AVCaptureSynchronizedSampleBufferData,
              !video.sampleBufferWasDropped, let pixels = CMSampleBufferGetImageBuffer(video.sampleBuffer) else { return }
        var stamp = CMSampleBufferGetPresentationTimeStamp(video.sampleBuffer)
        if let clock = session.synchronizationClock {
            stamp = CMSyncConvertTime(stamp, from: clock, to: CMClockGetHostTimeClock())
        }

        var depthData: AVDepthData?
        if stream.hasDepth, let synced = collection.synchronizedData(for: stream.depth) as? AVCaptureSynchronizedDepthData,
           !synced.depthDataWasDropped {
            depthData = synced.depthData.converting(toDepthDataType: kCVPixelFormatType_DepthFloat32)
        }
        let width = CVPixelBufferGetWidth(pixels), height = CVPixelBufferGetHeight(pixels)
        var intrinsics = Self.intrinsics(depthData?.cameraCalibrationData, sample: video.sampleBuffer, width: width, height: height)
        if stream.rotated { intrinsics = intrinsics?.rotated180() }
        let depth = depthData.flatMap { DepthMap(depth: $0.depthDataMap, rotate180: stream.rotated) }

        if isRear {
            let fallback = CameraIntrinsics.fromFieldOfView(degrees: Double(rearDevice?.activeFormat.videoFieldOfView ?? 70),
                                                            width: width, height: height)
            onRearFrame?(RearFrame(pixelBuffer: pixels, time: stamp.seconds, intrinsics: intrinsics ?? fallback,
                                   pose: nil, depth: depth, bars: .init()))
        } else {
            onFrontFrame?(FrontFrame(pixelBuffer: pixels, time: stamp.seconds, intrinsics: intrinsics, depth: depth, face: nil))
        }
    }

    private static func intrinsics(_ calibration: AVCameraCalibrationData?, sample: CMSampleBuffer,
                                   width: Int, height: Int) -> CameraIntrinsics? {
        if let calibration {
            let m = calibration.intrinsicMatrix, size = calibration.intrinsicMatrixReferenceDimensions
            return CameraIntrinsics(matrix: m, width: Int(size.width), height: Int(size.height)).scaled(toWidth: width, height: height)
        }
        guard let data = CMGetAttachment(sample, key: kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix, attachmentModeOut: nil) as? Data,
              data.count >= MemoryLayout<matrix_float3x3>.size else { return nil }
        let matrix = data.withUnsafeBytes { $0.loadUnaligned(as: matrix_float3x3.self) }
        return CameraIntrinsics(matrix: matrix, width: width, height: height)
    }
}

extension CameraIntrinsics {
    init(matrix m: simd_float3x3, width: Int, height: Int) {
        self.init(fx: Double(m[0][0]), fy: Double(m[1][1]), cx: Double(m[2][0]), cy: Double(m[2][1]), width: width, height: height)
    }
}
