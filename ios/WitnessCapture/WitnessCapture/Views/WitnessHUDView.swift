import SwiftUI

struct WitnessHUDView: View {
    @EnvironmentObject private var capture: SensorCaptureManager
    @State private var sheet: Sheet?

    private enum Sheet: String, Identifiable {
        case calibration, takes, slate
        var id: String { rawValue }
    }

    var body: some View {
        ZStack {
            Theme.background.ignoresSafeArea()
            preview.ignoresSafeArea()
            VStack(spacing: 8) {
                topBar
                Spacer(minLength: 0)
                HStack(alignment: .bottom, spacing: 12) {
                    AudioMeters(levels: capture.audioLevels)
                    Spacer(minLength: 0)
                    controls
                }
                badges
            }
            .padding(.vertical, 10)
            .padding(.horizontal, 6)
            if capture.isRecording {
                Rectangle().stroke(Theme.red, lineWidth: 3).ignoresSafeArea().allowsHitTesting(false)
            }
        }
        .foregroundStyle(.white)
        .sheet(item: $sheet) { item in
            Group {
                switch item {
                case .calibration: AprilTagCalibrationView()
                case .takes: TakesView()
                case .slate: SlateEditor()
                }
            }
            .environmentObject(capture)
            .preferredColorScheme(.dark)
        }
        .alert("Witness", isPresented: Binding(get: { capture.message != nil }, set: { if !$0 { capture.message = nil } })) {
            Button("OK", role: .cancel) {}
        } message: {
            Text(capture.message ?? "")
        }
    }

    @ViewBuilder private var preview: some View {
        switch capture.mode {
        case .arkit:
            ARPreview(session: capture.arSession)
        case .multiCam:
            CapturePreview(layer: capture.multiCam.rearPreview)
                .overlay(alignment: .trailing) {
                    CapturePreview(layer: capture.multiCam.frontPreview)
                        .frame(width: 176, height: 132)
                        .clipShape(RoundedRectangle(cornerRadius: 8))
                        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Theme.cyan.opacity(0.7), lineWidth: 1))
                        .padding(.trailing, 74)
                        .padding(.bottom, 90)
                }
        }
    }

    private var topBar: some View {
        HStack(spacing: 14) {
            Text("WITNESS").font(Theme.mono(13, .bold)).foregroundStyle(Theme.cyan)
            Button { sheet = .slate } label: { Stat(label: "SLATE", value: capture.settings.slate) }
                .buttonStyle(.plain)
                .disabled(capture.isRecording)
                .accessibilityHint("Edits scene, camera and take")
            Spacer(minLength: 0)
            TimecodeReadout()
            Spacer(minLength: 0)
            Stat(label: "FPS", value: String(format: "%.1f", capture.measuredFps),
                 color: abs(capture.measuredFps - Double(SensorCaptureManager.fps)) < 1.5 ? .white : Theme.amber)
            Stat(label: "THERMAL", value: capture.system.thermal.label.uppercased(), color: thermalColor)
            Stat(label: "BATT", value: capture.system.batteryPct.map { "\($0)%" } ?? "—",
                 color: (capture.system.batteryPct ?? 100) < 20 ? Theme.red : .white)
            Stat(label: "DISK", value: String(format: "%.0f GB", capture.system.diskFreeGB),
                 color: capture.system.diskFreeGB < 10 ? Theme.amber : .white)
        }
        .telemetryPanel()
    }

    private var thermalColor: Color {
        switch capture.system.thermal {
        case .nominal: return Theme.green
        case .fair: return .white
        case .serious: return Theme.amber
        default: return Theme.red
        }
    }

    private var controls: some View {
        HStack(alignment: .bottom, spacing: 12) {
            VStack(alignment: .trailing, spacing: 8) {
                Picker("Capture mode", selection: Binding(get: { capture.mode }, set: capture.setMode)) {
                    ForEach(CaptureMode.allCases) { Text($0.label).tag($0) }
                }
                .pickerStyle(.segmented)
                .frame(width: 210)
                .background(Theme.panel, in: Capsule())
                .disabled(capture.isRecording || capture.isFinishing)
                HStack(spacing: 8) {
                    tool("Calibrate", "qrcode") { sheet = .calibration }
                    tool("Takes \(capture.takes.count)", "folder") { sheet = .takes }
                }
                .disabled(capture.isRecording)
            }
            RecordButton(isRecording: capture.isRecording, isFinishing: capture.isFinishing) { capture.toggleRecording() }
        }
    }

    private func tool(_ title: String, _ symbol: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Label(title, systemImage: symbol)
                .font(Theme.mono(12, .semibold))
                .frame(minHeight: 30)
                .telemetryPanel()
        }
        .buttonStyle(.plain)
    }

    private var badges: some View {
        HStack(spacing: 8) {
            SensorBadge(name: "TrueDepth", state: capture.trueDepth)
            SensorBadge(name: "LiDAR", state: capture.lidar)
            SensorBadge(name: "IMU 100Hz", state: capture.imu)
            SensorBadge(name: "4ch Audio", state: capture.audioState)
            Spacer(minLength: 0)
            Stat(label: "TRACK", value: capture.trackingLabel.replacingOccurrences(of: "_", with: " "),
                 color: capture.trackingLabel == "normal" ? Theme.green : Theme.amber)
        }
        .telemetryPanel()
    }
}

/// Runs from time of day, and is the timecode written into the take.
private struct TimecodeReadout: View {
    @EnvironmentObject private var capture: SensorCaptureManager

    var body: some View {
        TimelineView(.periodic(from: .now, by: 1 / Double(SensorCaptureManager.fps))) { context in
            HStack(spacing: 8) {
                Circle().fill(capture.isRecording ? Theme.red : Color.white.opacity(0.25)).frame(width: 9, height: 9)
                Text(Timecode.string(frames: frame(at: context.date), fps: SensorCaptureManager.fps))
                    .font(Theme.mono(21, .semibold))
                    .foregroundStyle(capture.isRecording ? Theme.red : .white)
            }
        }
        .fixedSize()
    }

    private func frame(at date: Date) -> Int {
        guard let start = capture.recordingStart else { return Timecode.timeOfDayFrames(date, fps: SensorCaptureManager.fps) }
        return capture.timecodeStartFrame + max(0, Int(date.timeIntervalSince(start) * Double(SensorCaptureManager.fps)))
    }
}

private struct Stat: View {
    var label: String
    var value: String
    var color: Color = .white

    var body: some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(label).font(Theme.mono(9)).foregroundStyle(Theme.dim)
            Text(value).font(Theme.mono(13, .semibold)).foregroundStyle(color)
        }
        .lineLimit(1)
        .fixedSize()
        .accessibilityElement(children: .combine)
    }
}

private struct SensorBadge: View {
    var name: String
    var state: SensorCaptureManager.SensorState

    private var color: Color {
        switch state.readiness {
        case .ready: return Theme.green
        case .degraded: return Theme.amber
        case .offline: return Theme.red
        }
    }

    private var symbol: String {
        switch state.readiness {
        case .ready: return "checkmark.circle.fill"
        case .degraded: return "exclamationmark.triangle.fill"
        case .offline: return "xmark.circle.fill"
        }
    }

    var body: some View {
        HStack(spacing: 6) {
            Image(systemName: symbol).font(.system(size: 12)).foregroundStyle(color)
            VStack(alignment: .leading, spacing: 0) {
                Text(name).font(Theme.mono(11, .semibold))
                Text(state.detail).font(Theme.mono(9)).foregroundStyle(Theme.dim)
            }
        }
        .lineLimit(1)
        .fixedSize()
        .padding(.trailing, 8)
        .accessibilityElement(children: .combine)
    }
}

private struct AudioMeters: View {
    var levels: [Double]
    private let names = ["FRONT", "BACK", "L", "R"]

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            ForEach(names.indices, id: \.self) { index in
                let level = levels[index]
                HStack(spacing: 6) {
                    Text(names[index]).font(Theme.mono(10)).foregroundStyle(Theme.dim).frame(width: 36, alignment: .leading)
                    GeometryReader { geometry in
                        ZStack(alignment: .leading) {
                            Capsule().fill(Color.white.opacity(0.12))
                            Capsule().fill(level > -6 ? Theme.red : level > -18 ? Theme.amber : Theme.green)
                                .frame(width: geometry.size.width * max(0, min(1, 1 + level / 60)))
                        }
                    }
                    .frame(width: 130, height: 7)
                    Text(level <= AudioLevel.floor + 1 ? "—" : String(format: "%.0f dB", level))
                        .font(Theme.mono(10)).frame(width: 48, alignment: .trailing)
                }
                .accessibilityElement(children: .combine)
            }
        }
        .animation(.linear(duration: 0.1), value: levels)
        .telemetryPanel()
    }
}

private struct RecordButton: View {
    var isRecording: Bool
    var isFinishing: Bool
    var action: () -> Void

    var body: some View {
        Button(action: action) {
            ZStack {
                Circle().fill(Theme.panel)
                Circle().stroke(.white, lineWidth: 4).padding(3)
                if isFinishing {
                    ProgressView().tint(.white)
                } else {
                    RoundedRectangle(cornerRadius: isRecording ? 6 : 28)
                        .fill(Theme.red)
                        .frame(width: isRecording ? 30 : 56, height: isRecording ? 30 : 56)
                }
            }
            .frame(width: 76, height: 76)
            .animation(.easeOut(duration: 0.18), value: isRecording)
        }
        .buttonStyle(.plain)
        .disabled(isFinishing)
        .accessibilityLabel(isFinishing ? "Saving take" : isRecording ? "Stop recording" : "Record")
    }
}

private struct SlateEditor: View {
    @EnvironmentObject private var capture: SensorCaptureManager
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Form {
                Section(capture.settings.slate) {
                    Stepper("Scene \(capture.settings.scene)", value: $capture.settings.scene, in: 1...999)
                    Picker("Camera", selection: $capture.settings.cameraLetter) {
                        ForEach(["A", "B", "C", "D", "E", "F"], id: \.self) { Text($0) }
                    }
                    Stepper("Take \(capture.settings.take)", value: $capture.settings.take, in: 1...99)
                }
            }
            .navigationTitle("Slate")
            .toolbar { Button("Done") { dismiss() } }
            .onChange(of: capture.settings.scene) { capture.settings.take = 1 }
        }
    }
}

private struct TakesView: View {
    @EnvironmentObject private var capture: SensorCaptureManager
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List(capture.takes, id: \.self) { url in
                let complete = FileManager.default.fileExists(atPath: url.appendingPathComponent("manifest.json").path)
                HStack {
                    VStack(alignment: .leading) {
                        Text(url.lastPathComponent).font(Theme.mono(15, .semibold))
                        if !complete { Text("Interrupted: no manifest").font(.caption).foregroundStyle(Theme.amber) }
                    }
                    Spacer()
                    ShareLink(item: url) { Label("Share", systemImage: "square.and.arrow.up") }
                }
            }
            .overlay {
                if capture.takes.isEmpty {
                    ContentUnavailableView("No takes yet", systemImage: "film",
                                           description: Text("Takes also appear in Files › On My iPhone › Witness."))
                }
            }
            .navigationTitle("Takes")
            .toolbar { Button("Done") { dismiss() } }
            .onAppear { capture.refreshTakes() }
        }
    }
}
