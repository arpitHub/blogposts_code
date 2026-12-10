import CoreGraphics
import Foundation

/// Board coordinates. The board is `size` points square with the origin at the
/// bottom left and y pointing up, matching SpriteKit. Square 1 is bottom left
/// and rows alternate direction.
enum BoardGeometry {
    static let size: CGFloat = 1000
    static var tile: CGFloat { size / 10 }

    static func center(of square: Int) -> CGPoint {
        let s = min(max(square, 1), 100)
        let row = (s - 1) / 10
        var col = (s - 1) % 10
        if row % 2 == 1 { col = 9 - col }
        return CGPoint(x: (CGFloat(col) + 0.5) * tile, y: (CGFloat(row) + 0.5) * tile)
    }

    static func tileRect(of square: Int) -> CGRect {
        let c = center(of: square)
        return CGRect(x: c.x - tile / 2, y: c.y - tile / 2, width: tile, height: tile)
    }

    /// Points along a snake's body from head (first) to tail (last).
    static func snakePoints(head: Int, tail: Int, samples: Int = 160) -> [CGPoint] {
        let p0 = center(of: head)
        let p1 = center(of: tail)
        let dx = p1.x - p0.x, dy = p1.y - p0.y
        let length = max(1, hypot(dx, dy))
        let normal = CGPoint(x: -dy / length, y: dx / length)

        let waves = max(1.2, Double(length) / 230)
        let amplitude = min(46, length * 0.13)
        let sign: CGFloat = head % 2 == 0 ? 1 : -1

        return (0...samples).map { i in
            let t = CGFloat(i) / CGFloat(samples)
            let envelope = pow(sin(t * .pi), 0.7)
            let wiggle = sin(Double(t) * waves * 2 * .pi)
            let offset = amplitude * envelope * CGFloat(wiggle) * sign
            return CGPoint(x: p0.x + dx * t + normal.x * offset,
                           y: p0.y + dy * t + normal.y * offset)
        }
    }

    /// The two rails of a ladder and the points where rungs sit.
    static func ladderGeometry(bottom: Int, top: Int, railGap: CGFloat = 36, rungSpacing: CGFloat = 34)
        -> (left: (CGPoint, CGPoint), right: (CGPoint, CGPoint), rungs: [(CGPoint, CGPoint)]) {
        let a = center(of: bottom)
        let b = center(of: top)
        let dx = b.x - a.x, dy = b.y - a.y
        let length = max(1, hypot(dx, dy))
        let ux = dx / length, uy = dy / length
        let nx = -uy * railGap / 2, ny = ux * railGap / 2

        // Pull the ends in a little so the ladder sits inside its squares.
        let inset: CGFloat = 14
        let start = CGPoint(x: a.x - ux * inset, y: a.y - uy * inset)
        let end = CGPoint(x: b.x + ux * inset, y: b.y + uy * inset)

        let left = (CGPoint(x: start.x + nx, y: start.y + ny), CGPoint(x: end.x + nx, y: end.y + ny))
        let right = (CGPoint(x: start.x - nx, y: start.y - ny), CGPoint(x: end.x - nx, y: end.y - ny))

        let total = length + inset * 2
        let count = max(2, Int(total / rungSpacing))
        let rungs: [(CGPoint, CGPoint)] = (1..<count).map { i in
            let t = CGFloat(i) / CGFloat(count)
            let cx = start.x + (end.x - start.x) * t
            let cy = start.y + (end.y - start.y) * t
            return (CGPoint(x: cx + nx, y: cy + ny), CGPoint(x: cx - nx, y: cy - ny))
        }
        return (left, right, rungs)
    }

    static func path(through points: [CGPoint]) -> CGPath {
        let path = CGMutablePath()
        guard let first = points.first else { return path }
        path.move(to: first)
        for p in points.dropFirst() { path.addLine(to: p) }
        return path
    }
}
