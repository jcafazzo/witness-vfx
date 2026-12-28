import SwiftUI
import UniformTypeIdentifiers

/// AprilTag board plus the settings needed to solve T_acam_from_iphone, the A-Cam to iPhone rig offset.
struct AprilTagCalibrationView: View {
    private enum Layout: String, CaseIterable, Identifiable {
        case single = "Print one", multi = "Print grid", screen = "On screen"
        var id: String { rawValue }
        var board: AprilTagBoard {
            switch self {
            case .single: return .single
            case .multi: return .multi
            case .screen: return .screen
            }
        }
    }

    @EnvironmentObject private var capture: SensorCaptureManager
    @Environment(\.dismiss) private var dismiss
    @Environment(\.displayScale) private var displayScale
    @State private var layout = Layout.single
    @State private var exports: [URL] = []
    @State private var problem: String?
    @State private var importing = false

    var body: some View {
        NavigationStack {
            HStack(spacing: 0) {
                board
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .background(Color(white: 0.2))
                settings.frame(width: 350)
            }
            .navigationTitle("Rig calibration")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    if !exports.isEmpty { ShareLink(items: exports) { Label("Share board", systemImage: "square.and.arrow.up") } }
                }
                ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } }
            }
        }
        .task(id: layout) { export() }
        .fileImporter(isPresented: $importing, allowedContentTypes: [.json]) { result in
            do {
                try capture.settings.importOffset(from: result.get())
                problem = nil
            } catch {
                problem = error.localizedDescription
            }
        }
    }

    private var board: some View {
        GeometryReader { geometry in
            let board = layout.board
            let fit = min(geometry.size.width / board.widthMM, geometry.size.height / board.heightMM)
            let scale = layout == .screen ? trueScale : fit
            Canvas { context, _ in
                context.withCGContext { cg in
                    cg.setShouldAntialias(layout != .screen)
                    board.draw(in: cg, pointsPerMM: scale)
                }
            }
            .frame(width: board.widthMM * scale, height: board.heightMM * scale)
            .position(x: geometry.size.width / 2, y: geometry.size.height / 2)
            .accessibilityLabel("AprilTag board, \(board.name)")
        }
    }

    /// Points per millimetre on this display, rounded so each tag module covers whole pixels.
    private var trueScale: CGFloat {
        let pixelsPerMM = DeviceProfile.current.pixelsPerInch / 25.4
        let module = AprilTagBoard.screen.tagMM / 8
        return (module * pixelsPerMM).rounded() / module / nativeScale
    }

    /// Differs from displayScale when Display Zoom is on.
    private var nativeScale: CGFloat {
        let scene = UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }.first
        return scene?.screen.nativeScale ?? displayScale
    }

    private var settings: some View {
        Form {
            Section {
                Picker("Board", selection: $layout) { ForEach(Layout.allCases) { Text($0.rawValue).tag($0) } }
                    .pickerStyle(.segmented)
                number("Measured tag", $capture.settings.tagSizeMM, "mm")
                Button("Use this board's size (\(Int(layout.board.tagMM)) mm)") { capture.settings.tagSizeMM = layout.board.tagMM }
                if let problem { Text(problem).foregroundStyle(Theme.amber) }
            } footer: {
                Text(layout == .screen
                     ? "Check the bar with a ruler.\(DeviceProfile.current.densityIsKnown ? "" : " This model's screen density is unknown, so the size may be off.")"
                     : "Print at 100% scale. Measure the black border edge to edge and enter it here.")
            }
            Section("Solve the offset") {
                Text("1. Lock the iPhone and A-Cam on the rig, tape the board flat, and frame ID 0 in both the front iPhone camera and the A-Cam.")
                Text("2. Switch to Multi-Cam and record a short take. ARKit mode does not record front video.")
                Text("3. On the Mac, save matching stills in the take as calibration/front.png and calibration/acam.png, with A-Cam sound as calibration/acam.wav, then run witness_cli.py calibrate.")
                Button("Import offset from manifest.json") { importing = true }
            }
            Section("T_acam_from_iphone") {
                Text(offsetText).font(Theme.mono(11))
                LabeledContent("Method", value: capture.settings.rigOffset.calibrationMethod)
                if let error = capture.settings.rigOffset.reprojectionErrorPx {
                    LabeledContent("Reprojection", value: String(format: "%.2f px", error))
                }
                if capture.settings.rigOffset != .pending {
                    Button("Clear offset", role: .destructive) { capture.settings.rigOffset = .pending }
                }
            }
            Section {
                number("Focal length", $capture.settings.acamFocalMM, "mm")
                number("Sensor width", $capture.settings.acamSensorWidthMM, "mm")
                whole("Width", $capture.settings.acamWidth, "px")
                whole("Height", $capture.settings.acamHeight, "px")
                number("Frame rate", $capture.settings.acamFps, "fps")
            } header: {
                Text("A-Cam lens")
            } footer: {
                Text("Used for the A-Cam intrinsics saved with each take.")
            }
        }
        .font(.footnote)
    }

    private var offsetText: String {
        let values = capture.settings.rigOffset.transform
        return (0..<4).map { row in
            values[row * 4..<row * 4 + 4].map { String(format: "%8.4f", $0) }.joined(separator: " ")
        }.joined(separator: "\n")
    }

    private func number(_ title: String, _ value: Binding<Double>, _ unit: String) -> some View {
        LabeledContent(title) {
            HStack {
                TextField(title, value: value, format: .number).keyboardType(.decimalPad).multilineTextAlignment(.trailing)
                Text(unit)
            }
        }
    }

    private func whole(_ title: String, _ value: Binding<Int>, _ unit: String) -> some View {
        LabeledContent(title) {
            HStack {
                TextField(title, value: value, format: .number.grouping(.never)).keyboardType(.numberPad).multilineTextAlignment(.trailing)
                Text(unit)
            }
        }
    }

    private func export() {
        do {
            exports = try layout.board.export()
            problem = nil
        } catch {
            exports = []
            problem = error.localizedDescription
        }
    }
}
