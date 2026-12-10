import UIKit

/// Draws the whole static board (tiles, numbers, ladders, snakes) into one image
/// with Core Graphics. Drawing once and showing a single sprite keeps the game
/// smooth and lets us use soft shadows and gradients SpriteKit shapes lack.
enum BoardRenderer {
    private static let cache = NSCache<NSString, UIImage>()

    static func image(board: BoardLayout, theme: BoardTheme, scale: CGFloat = 2) -> UIImage {
        let key = "\(board.id)|\(theme.id)|\(scale)|\(board.snakes.hashValue)|\(board.ladders.hashValue)" as NSString
        if let cached = cache.object(forKey: key) { return cached }

        let size = BoardGeometry.size
        let format = UIGraphicsImageRendererFormat()
        format.scale = scale
        format.opaque = false
        let renderer = UIGraphicsImageRenderer(size: CGSize(width: size, height: size), format: format)

        let image = renderer.image { rendererContext in
            let ctx = rendererContext.cgContext
            drawBase(ctx, theme: theme)

            // Board space: y up, like SpriteKit.
            ctx.saveGState()
            ctx.translateBy(x: 0, y: size)
            ctx.scaleBy(x: 1, y: -1)
            drawTiles(ctx, theme: theme)
            ctx.restoreGState()

            // Text is drawn in UIKit space so it is not upside down.
            drawNumbers(theme: theme)

            ctx.saveGState()
            ctx.translateBy(x: 0, y: size)
            ctx.scaleBy(x: 1, y: -1)
            for ladder in board.sortedLadders {
                drawLadder(ctx, bottom: ladder.from, top: ladder.to, theme: theme)
            }
            for (index, snake) in board.sortedSnakes.enumerated() {
                drawSnake(ctx, head: snake.from, tail: snake.to, palette: theme.snakePalette(at: index))
            }
            ctx.restoreGState()
        }
        cache.setObject(image, forKey: key)
        return image
    }

    // MARK: - Base and tiles

    private static func drawBase(_ ctx: CGContext, theme: BoardTheme) {
        let rect = CGRect(x: 0, y: 0, width: BoardGeometry.size, height: BoardGeometry.size)
        let path = UIBezierPath(roundedRect: rect, cornerRadius: 30).cgPath
        ctx.addPath(path)
        ctx.setFillColor(theme.boardBase.cgColor)
        ctx.fillPath()
    }

    private static func drawTiles(_ ctx: CGContext, theme: BoardTheme) {
        for square in 1...100 {
            let rect = BoardGeometry.tileRect(of: square).insetBy(dx: 3.5, dy: 3.5)
            let path = UIBezierPath(roundedRect: rect, cornerRadius: 14).cgPath
            let base = square % 2 == 0 ? theme.tileA : theme.tileB

            var colors = [base.lighter(0.07), base.darker(0.12)]
            if square == 100 {
                colors = [theme.finish.withAlphaComponent(0.55), theme.finish.darker(0.55).withAlphaComponent(0.85)]
            } else if square == 1 {
                colors = [theme.accent.withAlphaComponent(0.28), base.darker(0.1)]
            }
            fillGradient(ctx, path: path, colors: colors,
                         start: CGPoint(x: rect.midX, y: rect.maxY),
                         end: CGPoint(x: rect.midX, y: rect.minY))

            ctx.addPath(path)
            ctx.setLineWidth(square == 100 ? 3 : 1.5)
            let edge = square == 100 ? theme.finish.withAlphaComponent(0.9) : theme.accent.withAlphaComponent(0.10)
            ctx.setStrokeColor(edge.cgColor)
            ctx.strokePath()

            // Top-edge sheen gives each tile a slight glass bevel.
            let sheen = CGRect(x: rect.minX + 6, y: rect.maxY - 3, width: rect.width - 12, height: 1.5)
            ctx.setFillColor(UIColor.white.withAlphaComponent(0.06).cgColor)
            ctx.fill(sheen)
        }
    }

    private static func drawNumbers(theme: BoardTheme) {
        let size = BoardGeometry.size
        let small = roundedFont(size: 19, weight: .semibold)
        let numberColor = theme.number.withAlphaComponent(0.55)

        for square in 1...100 {
            let r = BoardGeometry.tileRect(of: square)
            let ui = CGRect(x: r.minX, y: size - r.maxY, width: r.width, height: r.height)

            if square == 100 {
                draw("100", font: roundedFont(size: 34, weight: .heavy), color: .white,
                     centeredIn: ui.offsetBy(dx: 0, dy: -10))
                draw("FINISH", font: roundedFont(size: 13, weight: .bold), color: UIColor.white.withAlphaComponent(0.8),
                     centeredIn: ui.offsetBy(dx: 0, dy: 20), kern: 2)
                continue
            }
            let attrs: [NSAttributedString.Key: Any] = [.font: small, .foregroundColor: numberColor]
            ("\(square)" as NSString).draw(at: CGPoint(x: ui.minX + 11, y: ui.minY + 8), withAttributes: attrs)

            if square == 1 {
                draw("START", font: roundedFont(size: 13, weight: .bold), color: theme.accent.withAlphaComponent(0.9),
                     centeredIn: ui.offsetBy(dx: 0, dy: 26), kern: 2)
            }
        }
    }

    // MARK: - Ladders

    private static func drawLadder(_ ctx: CGContext, bottom: Int, top: Int, theme: BoardTheme) {
        let geo = BoardGeometry.ladderGeometry(bottom: bottom, top: top)
        let color = theme.ladder

        func strokeLadder(railWidth: CGFloat, rungWidth: CGFloat, rail: UIColor, rung: UIColor) {
            ctx.setLineCap(.round)
            ctx.setStrokeColor(rung.cgColor)
            ctx.setLineWidth(rungWidth)
            for (a, b) in geo.rungs { ctx.move(to: a); ctx.addLine(to: b) }
            ctx.strokePath()
            ctx.setStrokeColor(rail.cgColor)
            ctx.setLineWidth(railWidth)
            ctx.move(to: geo.left.0); ctx.addLine(to: geo.left.1)
            ctx.move(to: geo.right.0); ctx.addLine(to: geo.right.1)
            ctx.strokePath()
        }

        // Drop shadow, then the neon ladder with a glow, then a thin highlight.
        ctx.saveGState()
        ctx.setShadow(offset: CGSize(width: 5, height: -8), blur: 10, color: UIColor.black.withAlphaComponent(0.6).cgColor)
        ctx.beginTransparencyLayer(auxiliaryInfo: nil)
        ctx.setShadow(offset: .zero, blur: 18, color: color.withAlphaComponent(0.85).cgColor)
        ctx.beginTransparencyLayer(auxiliaryInfo: nil)
        strokeLadder(railWidth: 9, rungWidth: 6, rail: color.darker(0.2), rung: color.darker(0.1))
        ctx.endTransparencyLayer()
        ctx.endTransparencyLayer()
        ctx.restoreGState()

        ctx.saveGState()
        ctx.translateBy(x: -1.5, y: 1.5)
        strokeLadder(railWidth: 2.5, rungWidth: 2, rail: color.lighter(0.6), rung: color.lighter(0.5))
        ctx.restoreGState()
    }

    // MARK: - Snakes

    private static func drawSnake(_ ctx: CGContext, head: Int, tail: Int, palette: SnakePalette) {
        let points = BoardGeometry.snakePoints(head: head, tail: tail)
        guard points.count > 8 else { return }
        let last = points.count - 1

        func radius(at i: Int) -> CGFloat {
            let t = CGFloat(i) / CGFloat(last)
            return 5 + 15 * pow(1 - t, 0.75)
        }

        ctx.saveGState()
        ctx.setShadow(offset: CGSize(width: 6, height: -9), blur: 10, color: UIColor.black.withAlphaComponent(0.6).cgColor)
        ctx.beginTransparencyLayer(auxiliaryInfo: nil)
        ctx.setShadow(offset: .zero, blur: 20, color: palette.head.withAlphaComponent(0.7).cgColor)
        ctx.beginTransparencyLayer(auxiliaryInfo: nil)

        // Body: overlapping discs from tail to head, so scales overlap forward.
        for i in stride(from: last, through: 0, by: -1) {
            let t = CGFloat(i) / CGFloat(last)
            var color = palette.head.mixed(with: palette.tail, amount: t)
            if (i / 7) % 3 == 0 { color = color.darker(0.3) }
            let r = radius(at: i)
            let p = points[i]
            ctx.setFillColor(color.cgColor)
            ctx.fillEllipse(in: CGRect(x: p.x - r, y: p.y - r, width: r * 2, height: r * 2))
        }
        drawSnakeHead(ctx, points: points, palette: palette)

        ctx.endTransparencyLayer()
        ctx.endTransparencyLayer()
        ctx.restoreGState()

        // Specular streak along the back.
        ctx.saveGState()
        ctx.setLineCap(.round)
        ctx.setLineJoin(.round)
        ctx.setStrokeColor(UIColor.white.withAlphaComponent(0.35).cgColor)
        ctx.setLineWidth(3)
        let start = Int(Double(last) * 0.08), end = Int(Double(last) * 0.88)
        let streak = points[start...end].enumerated().map { offset, p -> CGPoint in
            let shift = radius(at: start + offset) * 0.35
            return CGPoint(x: p.x - shift, y: p.y + shift)
        }
        ctx.addPath(BoardGeometry.path(through: Array(streak)))
        ctx.strokePath()
        ctx.restoreGState()
    }

    private static func drawSnakeHead(_ ctx: CGContext, points: [CGPoint], palette: SnakePalette) {
        let tip = points[0]
        let neck = points[min(8, points.count - 1)]
        let angle = atan2(tip.y - neck.y, tip.x - neck.x)

        ctx.saveGState()
        ctx.translateBy(x: tip.x, y: tip.y)
        ctx.rotate(by: angle)

        // Forked tongue.
        ctx.setStrokeColor(UIColor(hex: 0xFF3B5C).cgColor)
        ctx.setLineWidth(2.6)
        ctx.setLineCap(.round)
        ctx.move(to: CGPoint(x: 24, y: 0)); ctx.addLine(to: CGPoint(x: 38, y: 0))
        ctx.move(to: CGPoint(x: 38, y: 0)); ctx.addLine(to: CGPoint(x: 45, y: 5))
        ctx.move(to: CGPoint(x: 38, y: 0)); ctx.addLine(to: CGPoint(x: 45, y: -5))
        ctx.strokePath()

        // Head shape with a soft gradient.
        let headRect = CGRect(x: -18, y: -17, width: 46, height: 34)
        let headPath = UIBezierPath(ovalIn: headRect).cgPath
        fillGradient(ctx, path: headPath,
                     colors: [palette.head.lighter(0.35), palette.head, palette.head.darker(0.25)],
                     start: CGPoint(x: 0, y: 17), end: CGPoint(x: 0, y: -17))

        // Eyes with slit pupils.
        for side: CGFloat in [-1, 1] {
            let eye = CGPoint(x: 11, y: 9 * side)
            ctx.setFillColor(UIColor(hex: 0xFFF6C2).cgColor)
            ctx.fillEllipse(in: CGRect(x: eye.x - 5.5, y: eye.y - 5.5, width: 11, height: 11))
            ctx.setFillColor(UIColor.black.cgColor)
            ctx.fillEllipse(in: CGRect(x: eye.x - 1.3, y: eye.y - 4, width: 2.6, height: 8))
            ctx.setFillColor(UIColor.white.withAlphaComponent(0.9).cgColor)
            ctx.fillEllipse(in: CGRect(x: eye.x + 1, y: eye.y + 1.5, width: 2, height: 2))
            // Nostril
            ctx.setFillColor(palette.head.darker(0.6).cgColor)
            ctx.fillEllipse(in: CGRect(x: 22, y: 4 * side - 1, width: 2.2, height: 2.2))
        }
        ctx.restoreGState()
    }

    // MARK: - Helpers

    private static func fillGradient(_ ctx: CGContext, path: CGPath, colors: [UIColor], start: CGPoint, end: CGPoint) {
        guard let gradient = CGGradient(colorsSpace: CGColorSpaceCreateDeviceRGB(),
                                        colors: colors.map(\.cgColor) as CFArray,
                                        locations: nil) else { return }
        ctx.saveGState()
        ctx.addPath(path)
        ctx.clip()
        ctx.drawLinearGradient(gradient, start: start, end: end,
                               options: [.drawsBeforeStartLocation, .drawsAfterEndLocation])
        ctx.restoreGState()
    }

    private static func draw(_ text: String, font: UIFont, color: UIColor, centeredIn rect: CGRect, kern: CGFloat = 0) {
        let attrs: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: color, .kern: kern]
        let string = text as NSString
        let size = string.size(withAttributes: attrs)
        string.draw(at: CGPoint(x: rect.midX - size.width / 2, y: rect.midY - size.height / 2), withAttributes: attrs)
    }

    static func roundedFont(size: CGFloat, weight: UIFont.Weight) -> UIFont {
        let base = UIFont.systemFont(ofSize: size, weight: weight)
        guard let descriptor = base.fontDescriptor.withDesign(.rounded) else { return base }
        return UIFont(descriptor: descriptor, size: size)
    }
}
