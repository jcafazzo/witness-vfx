import AVFoundation
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers

/// Streams one camera to an HEVC .mp4 with real presentation times.
final class VideoStreamWriter {
    let url: URL
    private(set) var frameCount = 0
    private(set) var width = 0
    private(set) var height = 0
    private(set) var colorSpace = "BT.709"
    private(set) var error: Error?
    private let fps: Double
    private var writer: AVAssetWriter?
    private var input: AVAssetWriterInput?
    private var adaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var lastTime = CMTime.negativeInfinity

    init(url: URL, fps: Double) {
        self.url = url
        self.fps = fps
    }

    /// Returns false when the frame could not be written; the caller counts it as dropped.
    func append(_ pixelBuffer: CVPixelBuffer, at seconds: TimeInterval) -> Bool {
        if writer == nil, error == nil {
            do { try open(for: pixelBuffer) } catch { self.error = error }
        }
        guard let writer, let input, let adaptor, writer.status == .writing else {
            error = error ?? writer?.error
            return false
        }
        let time = CMTime(seconds: seconds, preferredTimescale: 90_000)
        // The encoder can need a few milliseconds, mostly on the first frames. The caller's queue absorbs the wait.
        var waited = 0
        while !input.isReadyForMoreMediaData, waited < 100 {
            usleep(1_000)
            waited += 1
        }
        guard time > lastTime, input.isReadyForMoreMediaData, adaptor.append(pixelBuffer, withPresentationTime: time) else {
            error = error ?? writer.error
            return false
        }
        lastTime = time
        frameCount += 1
        return true
    }

    func finish() async {
        guard let writer, writer.status == .writing else { return }
        input?.markAsFinished()
        writer.endSession(atSourceTime: lastTime + CMTime(seconds: 1 / fps, preferredTimescale: 90_000))
        await writer.finishWriting()
        if writer.status != .completed { error = error ?? writer.error }
    }

    private func open(for pixelBuffer: CVPixelBuffer) throws {
        width = CVPixelBufferGetWidth(pixelBuffer)
        height = CVPixelBufferGetHeight(pixelBuffer)
        if let primaries = CVBufferCopyAttachment(pixelBuffer, kCVImageBufferColorPrimariesKey, nil) as? String,
           primaries == kCVImageBufferColorPrimaries_P3_D65 as String {
            colorSpace = "P3-D65"
        }
        let writer = try AVAssetWriter(outputURL: url, fileType: .mp4)
        // About 0.5 bit per pixel keeps matting and tracking detail.
        let bitrate = Int(Double(width * height) * fps * 0.5)
        let settings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.hevc,
            AVVideoWidthKey: width,
            AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: [
                AVVideoAverageBitRateKey: bitrate,
                AVVideoExpectedSourceFrameRateKey: Int(fps),
                AVVideoMaxKeyFrameIntervalKey: Int(fps),
                AVVideoAllowFrameReorderingKey: false,
            ],
        ]
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        input.expectsMediaDataInRealTime = true
        guard writer.canAdd(input) else { throw TakeError.message("HEVC \(width)×\(height) encoding is unavailable") }
        writer.add(input)
        adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: nil)
        guard writer.startWriting() else { throw writer.error ?? TakeError.message("Video writer did not start") }
        writer.startSession(atSourceTime: .zero)
        self.writer = writer
        self.input = input
    }
}

/// Interleaved 24-bit PCM WAV. Sizes in the header are patched on close.
final class WAV24Writer {
    private let handle: FileHandle
    private let channels: Int
    private let sampleRate: Int
    private(set) var frames = 0

    init(url: URL, channels: Int, sampleRate: Int) throws {
        self.channels = channels
        self.sampleRate = sampleRate
        FileManager.default.createFile(atPath: url.path, contents: nil)
        handle = try FileHandle(forWritingTo: url)
        try handle.write(contentsOf: header())
    }

    /// `planar[channel][frame]`, starting at `offset`.
    func append(_ planar: [[Float]], from offset: Int = 0) throws {
        let count = planar.map(\.count).min() ?? 0
        guard planar.count == channels, offset < count else { return }
        var bytes = [UInt8](repeating: 0, count: (count - offset) * channels * 3)
        var cursor = 0
        for frame in offset..<count {
            for channel in 0..<channels {
                let sample = planar[channel][frame]
                let value = Int32((max(-1, min(1, sample.isFinite ? sample : 0)) * 8_388_607).rounded())
                bytes[cursor] = UInt8(truncatingIfNeeded: value)
                bytes[cursor + 1] = UInt8(truncatingIfNeeded: value >> 8)
                bytes[cursor + 2] = UInt8(truncatingIfNeeded: value >> 16)
                cursor += 3
            }
        }
        try handle.write(contentsOf: Data(bytes))
        frames += count - offset
    }

    func appendSilence(_ count: Int) throws {
        var remaining = count
        while remaining > 0 {
            let chunk = min(remaining, 48_000)
            try handle.write(contentsOf: Data(count: chunk * channels * 3))
            frames += chunk
            remaining -= chunk
        }
    }

    /// Trims to exactly `length` frames (or leaves as is when already shorter) and closes the file.
    func close(trimmedTo length: Int) throws {
        frames = min(frames, length)
        try handle.truncate(atOffset: UInt64(44 + frames * channels * 3))
        try handle.seek(toOffset: 0)
        try handle.write(contentsOf: header())
        try handle.close()
    }

    private func header() -> Data {
        let blockAlign = channels * 3, dataBytes = frames * blockAlign
        var data = Data()
        func tag(_ text: String) { data.append(contentsOf: text.utf8) }
        func u32(_ value: Int) { withUnsafeBytes(of: UInt32(clamping: value).littleEndian) { data.append(contentsOf: $0) } }
        func u16(_ value: Int) { withUnsafeBytes(of: UInt16(clamping: value).littleEndian) { data.append(contentsOf: $0) } }
        tag("RIFF"); u32(36 + dataBytes); tag("WAVE")
        tag("fmt "); u32(16); u16(1); u16(channels); u32(sampleRate); u32(sampleRate * blockAlign); u16(blockAlign); u16(24)
        tag("data"); u32(dataBytes)
        return data
    }
}

/// Appends Codable values as JSON Lines.
final class JSONLinesWriter {
    private let handle: FileHandle
    private let encoder: JSONEncoder = {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        return encoder
    }()

    init(url: URL) throws {
        FileManager.default.createFile(atPath: url.path, contents: nil)
        handle = try FileHandle(forWritingTo: url)
    }

    func append<Value: Encodable>(_ value: Value) throws {
        var data = try encoder.encode(value)
        data.append(0x0A)
        try handle.write(contentsOf: data)
    }

    func close() throws { try handle.close() }
}

enum DepthPNG {
    /// 16-bit greyscale PNG whose pixel values are millimetres.
    static func write(_ map: DepthMap, to url: URL) throws {
        let data = map.millimetres.withUnsafeBufferPointer { Data(buffer: $0) }
        guard let provider = CGDataProvider(data: data as CFData),
              let image = CGImage(width: map.width, height: map.height, bitsPerComponent: 16, bitsPerPixel: 16,
                                  bytesPerRow: map.width * 2, space: CGColorSpaceCreateDeviceGray(),
                                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue).union(.byteOrder16Little),
                                  provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent),
              let destination = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil)
        else { throw TakeError.message("Could not create depth PNG") }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else { throw TakeError.message("Could not write depth PNG") }
    }
}

enum TakeError: LocalizedError {
    case message(String)
    var errorDescription: String? { if case .message(let text) = self { return text } else { return nil } }
}
