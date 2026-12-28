import AVFoundation

/// Captures 48 kHz audio through AVAudioEngine as front / back / left / right.
///
/// A USB interface with four or more inputs maps straight through. The built-in microphones give
/// AVAudioEngine stereo at most, so left and right are real, front is their sum, and back is silent.
/// `channelSources` states which case applies and is saved with the take.
final class FourChannelAudioRecorder {
    /// Planar front, back, left, right samples and the host time of the first one.
    var onAudio: (([[Float]], TimeInterval) -> Void)?
    var onLevels: (([Double]) -> Void)?
    var onStateChange: (() -> Void)?

    private(set) var inputChannels = 0
    private(set) var inputName = "—"
    private(set) var channelSources = Array(repeating: "unavailable_silent", count: 4)
    private(set) var isRunning = false

    private let engine = AVAudioEngine()
    private let session = AVAudioSession.sharedInstance()
    private var converter: AVAudioConverter?
    private var observers: [NSObjectProtocol] = []
    private var wantsRunning = false

    init() {
        let center = NotificationCenter.default
        let restart: (Notification) -> Void = { [weak self] _ in self?.restart() }
        observers.append(center.addObserver(forName: .AVAudioEngineConfigurationChange, object: engine, queue: .main, using: restart))
        observers.append(center.addObserver(forName: AVAudioSession.interruptionNotification, object: nil, queue: .main) { [weak self] note in
            let raw = note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt
            if raw == AVAudioSession.InterruptionType.ended.rawValue {
                self?.restart()
            } else {
                self?.isRunning = false
                self?.onStateChange?()
            }
        })
    }

    deinit { observers.forEach(NotificationCenter.default.removeObserver) }

    func start() throws {
        wantsRunning = true
        guard !isRunning else { return }
        try configureSession()
        let input = engine.inputNode
        let format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else { throw TakeError.message("No microphone input") }
        inputChannels = Int(format.channelCount)
        inputName = session.currentRoute.inputs.first?.portName ?? "Microphone"
        channelSources = Self.sources(for: inputChannels)

        converter = nil
        if format.sampleRate != 48_000 || format.commonFormat != .pcmFormatFloat32 || format.isInterleaved {
            guard let target = Self.float48k(like: format), let made = AVAudioConverter(from: format, to: target) else {
                throw TakeError.message("Cannot convert \(Int(format.sampleRate)) Hz input to 48 kHz")
            }
            converter = made
        }
        input.removeTap(onBus: 0)
        input.installTap(onBus: 0, bufferSize: 2_048, format: format) { [weak self] buffer, time in
            self?.process(buffer, time: time)
        }
        engine.prepare()
        do {
            try engine.start()
        } catch {
            input.removeTap(onBus: 0)
            throw error
        }
        isRunning = true
        onStateChange?()
    }

    func stop() {
        wantsRunning = false
        halt()
        try? session.setActive(false, options: .notifyOthersOnDeactivation)
    }

    private func halt() {
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        isRunning = false
    }

    private func restart() {
        guard wantsRunning else { return }
        halt()
        try? start()
        onStateChange?()
    }

    private func configureSession() throws {
        try session.setCategory(.record, mode: .default)
        try session.setPreferredSampleRate(48_000)
        try session.setActive(true)
        let inputs = session.availableInputs ?? []
        if let external = inputs.first(where: { $0.portType == .usbAudio }) {
            try? session.setPreferredInput(external)
        } else if let builtIn = inputs.first(where: { $0.portType == .builtInMic }) {
            try? session.setPreferredInput(builtIn)
            let stereo = (builtIn.dataSources ?? []).filter { $0.supportedPolarPatterns?.contains(.stereo) == true }
            // The TrueDepth side faces the performer.
            if let source = stereo.first(where: { $0.orientation == .front }) ?? stereo.first {
                try? source.setPreferredPolarPattern(.stereo)
                try? builtIn.setPreferredDataSource(source)
                try? session.setPreferredInputOrientation(.landscapeRight)
            }
        }
        try? session.setPreferredInputNumberOfChannels(min(4, max(1, session.maximumInputNumberOfChannels)))
    }

    private func process(_ buffer: AVAudioPCMBuffer, time: AVAudioTime) {
        let hostTime = time.isHostTimeValid
            ? AVAudioTime.seconds(forHostTime: time.hostTime)
            : ProcessInfo.processInfo.systemUptime - Double(buffer.frameLength) / buffer.format.sampleRate
        guard let ready = convert(buffer), let data = ready.floatChannelData, ready.frameLength > 0 else { return }
        let count = Int(ready.frameLength)
        let raw = (0..<Int(ready.format.channelCount)).map { Array(UnsafeBufferPointer(start: data[$0], count: count)) }
        let mapped = Self.map(raw, count: count)
        onAudio?(mapped, hostTime)
        onLevels?(mapped.map { AudioLevel.decibels($0[...]) })
    }

    private func convert(_ buffer: AVAudioPCMBuffer) -> AVAudioPCMBuffer? {
        guard let converter else { return buffer }
        let ratio = 48_000 / buffer.format.sampleRate
        let capacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 64
        guard let output = AVAudioPCMBuffer(pcmFormat: converter.outputFormat, frameCapacity: capacity) else { return nil }
        var supplied = false
        var error: NSError?
        let status = converter.convert(to: output, error: &error) { _, state in
            if supplied {
                state.pointee = .noDataNow
                return nil
            }
            supplied = true
            state.pointee = .haveData
            return buffer
        }
        return status == .error ? nil : output
    }

    private static func float48k(like format: AVAudioFormat) -> AVAudioFormat? {
        if let layout = format.channelLayout {
            return AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 48_000, interleaved: false, channelLayout: layout)
        }
        return AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 48_000, channels: format.channelCount, interleaved: false)
    }

    private static func map(_ raw: [[Float]], count: Int) -> [[Float]] {
        let silence = [Float](repeating: 0, count: count)
        switch raw.count {
        case 4...: return Array(raw.prefix(4))
        case 2, 3: return [zip(raw[0], raw[1]).map { ($0 + $1) / 2 }, silence, raw[0], raw[1]]
        case 1: return [raw[0], silence, silence, silence]
        default: return Array(repeating: silence, count: 4)
        }
    }

    private static func sources(for channels: Int) -> [String] {
        switch channels {
        case 4...: return (1...4).map { "input_\($0)" }
        case 2, 3: return ["derived_sum_of_left_right", "unavailable_silent", "input_1", "input_2"]
        default: return ["input_1", "unavailable_silent", "unavailable_silent", "unavailable_silent"]
        }
    }
}
