import CoreGraphics
import Foundation
import UIKit

/// AprilTag 36h11 markers as vectors, using the same IDs and orientation as OpenCV's DICT_APRILTAG_36h11.
enum AprilTag36h11 {
    /// 6x6 payloads, row by row from the top left; "1" is white. IDs 0–11.
    static let payloads = [
        "001000011010000101000110101110101011",
        "100100101101000110001111111010011011",
        "011100001000100100000001010010111011",
        "000110010011100101111001111000100111",
        "010001000001010100111101001111010111",
        "001101011100110101011011100011001111",
        "101000010000101110100101011010100000",
        "001010111000011101001010011000001000",
        "101101010111111110111000110101000100",
        "010011100010000010110101101001100100",
        "011000011101100010010111111100101100",
        "101010110011010001101001111111111100",
    ]

    /// Draws the tag so `rect` is the outer edge of its black border, which is the size calibrate.py expects.
    static func draw(id: Int, in rect: CGRect, context: CGContext) {
        let module = rect.width / 8
        context.setFillColor(gray: 0, alpha: 1)
        context.fill(rect)
        let bits = Array(payloads[id])
        // One path with merged runs, so no hairlines show between neighbouring white modules.
        let path = CGMutablePath()
        for row in 0..<6 {
            var column = 0
            while column < 6 {
                guard bits[row * 6 + column] == "1" else { column += 1; continue }
                let first = column
                while column < 6, bits[row * 6 + column] == "1" { column += 1 }
                path.addRect(CGRect(x: rect.minX + CGFloat(first + 1) * module, y: rect.minY + CGFloat(row + 1) * module,
                                    width: CGFloat(column - first) * module, height: module))
            }
        }
        context.setFillColor(gray: 1, alpha: 1)
        context.addPath(path)
        context.fillPath()
    }
}

/// A board layout in millimetres, origin top left.
struct AprilTagBoard {
    struct Tag: Codable { var id: Int; var x_mm: Double; var y_mm: Double }

    var name: String
    var widthMM: Double
    var heightMM: Double
    var tagMM: Double
    var tags: [Tag]
    var scaleBarMM: Double

    /// One large ID 0: the target calibrate.py solves against. Fits both Letter and A4.
    static let single = grid(name: "Single 160 mm", columns: 1, rows: 1, tagMM: 160, gapMM: 0, pageWidth: 210, pageHeight: 279)
    /// Twelve smaller tags for multi-tag solvers.
    static let multi = grid(name: "Grid 3×4, 50 mm", columns: 3, rows: 4, tagMM: 50, gapMM: 10, pageWidth: 210, pageHeight: 279)
    /// ID 0 sized for the phone's own screen.
    static let screen = grid(name: "Screen 40 mm", columns: 1, rows: 1, tagMM: 40, gapMM: 0, pageWidth: 56, pageHeight: 62)

    private static func grid(name: String, columns: Int, rows: Int, tagMM: Double, gapMM: Double,
                             pageWidth: Double, pageHeight: Double) -> AprilTagBoard {
        let width = Double(columns) * tagMM + Double(columns - 1) * gapMM
        let left = (pageWidth - width) / 2, top = min(left, 14)
        let tags = (0..<rows * columns).map { index in
            Tag(id: index, x_mm: left + Double(index % columns) * (tagMM + gapMM), y_mm: top + Double(index / columns) * (tagMM + gapMM))
        }
        return AprilTagBoard(name: name, widthMM: pageWidth, heightMM: pageHeight, tagMM: tagMM, tags: tags,
                             scaleBarMM: tagMM > 45 ? 100 : 40)
    }

    func draw(in context: CGContext, pointsPerMM scale: CGFloat) {
        context.setFillColor(gray: 1, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: widthMM * scale, height: heightMM * scale))
        for tag in tags {
            AprilTag36h11.draw(id: tag.id, in: CGRect(x: tag.x_mm * scale, y: tag.y_mm * scale, width: tagMM * scale, height: tagMM * scale),
                               context: context)
        }
        drawScaleBar(context, scale)
    }

    private func drawScaleBar(_ context: CGContext, _ scale: CGFloat) {
        let bottom = (tags.map(\.y_mm).max() ?? 0) + tagMM
        let left = (widthMM - scaleBarMM) / 2
        let y = bottom + (tagMM > 45 ? 10 : 5)
        context.setFillColor(gray: 0, alpha: 1)
        let step = scaleBarMM / 10
        for index in 0..<10 {
            let x = left + Double(index) * step
            // Alternating blocks, with outline rules so the white blocks read as part of the bar.
            if index % 2 == 0 { context.fill(CGRect(x: x * scale, y: y * scale, width: step * scale, height: 2.5 * scale)) }
        }
        context.fill(CGRect(x: left * scale, y: y * scale, width: scaleBarMM * scale, height: 0.25 * scale))
        context.fill(CGRect(x: left * scale, y: (y + 2.25) * scale, width: scaleBarMM * scale, height: 0.25 * scale))

        context.fill(CGRect(x: (left + scaleBarMM - 0.25) * scale, y: y * scale, width: 0.25 * scale, height: 2.5 * scale))

        let large = tagMM > 45
        let detail = "AprilTag 36h11 · ID \(tags.count > 1 ? "0–\(tags.count - 1)" : "0") · tag \(Int(tagMM)) mm · bar \(Int(scaleBarMM)) mm"
        let text = large ? detail + " · print at 100% and measure the bar" : "ID 0 · bar \(Int(scaleBarMM)) mm"
        let attributes: [NSAttributedString.Key: Any] = [
            .font: UIFont.monospacedSystemFont(ofSize: (large ? 2.9 : 2.4) * scale, weight: .medium),
            .foregroundColor: UIColor.black,
        ]
        let size = (text as NSString).size(withAttributes: attributes)
        UIGraphicsPushContext(context)
        (text as NSString).draw(at: CGPoint(x: (widthMM * scale - size.width) / 2, y: (y + 4) * scale), withAttributes: attributes)
        UIGraphicsPopContext()
    }

    // MARK: Export

    private struct Description: Encodable {
        var family = "36h11"
        var tag_size_m: Double
        var scale_bar_mm: Double
        var tags: [Tag]
        var position = "x_mm and y_mm locate the top-left corner of each tag's black border; y points down"
    }

    /// Writes a true-scale PDF and a JSON description, and returns both for sharing.
    func export() throws -> [URL] {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("AprilTagBoards", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let base = "witness_apriltag_36h11_\(tags.count)x\(Int(tagMM))mm"
        let pdf = folder.appendingPathComponent(base + ".pdf"), json = folder.appendingPathComponent(base + ".json")
        let scale = CGFloat(72 / 25.4)
        let bounds = CGRect(x: 0, y: 0, width: widthMM * scale, height: heightMM * scale)
        try UIGraphicsPDFRenderer(bounds: bounds).writePDF(to: pdf) { page in
            page.beginPage()
            draw(in: page.cgContext, pointsPerMM: scale)
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(Description(tag_size_m: tagMM / 1000, scale_bar_mm: scaleBarMM, tags: tags)).write(to: json)
        return [pdf, json]
    }
}
