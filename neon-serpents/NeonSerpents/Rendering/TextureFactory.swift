import SpriteKit
import UIKit

/// Textures drawn in code, so the app ships without image files.
enum TextureFactory {
    private static var cache: [String: SKTexture] = [:]

    private static func cached(_ key: String, make: () -> UIImage) -> SKTexture {
        if let texture = cache[key] { return texture }
        let texture = SKTexture(image: make())
        cache[key] = texture
        return texture
    }

    private static func render(size: CGSize, scale: CGFloat = 3, _ draw: (CGContext) -> Void) -> UIImage {
        let format = UIGraphicsImageRendererFormat()
        format.scale = scale
        format.opaque = false
        return UIGraphicsImageRenderer(size: size, format: format).image { draw($0.cgContext) }
    }

    /// White disc that fades to clear: glows, shadows and particles.
    static var softCircle: SKTexture {
        cached("soft") {
            render(size: CGSize(width: 64, height: 64), scale: 2) { ctx in
                let colors = [UIColor.white.cgColor, UIColor.white.withAlphaComponent(0.35).cgColor,
                              UIColor.white.withAlphaComponent(0).cgColor] as CFArray
                let gradient = CGGradient(colorsSpace: CGColorSpaceCreateDeviceRGB(), colors: colors,
                                          locations: [0, 0.4, 1])!
                ctx.drawRadialGradient(gradient, startCenter: CGPoint(x: 32, y: 32), startRadius: 0,
                                       endCenter: CGPoint(x: 32, y: 32), endRadius: 32, options: [])
            }
        }
    }

    /// Four-point star for sparkles.
    static var sparkle: SKTexture {
        cached("sparkle") {
            render(size: CGSize(width: 32, height: 32), scale: 2) { ctx in
                let c = CGPoint(x: 16, y: 16)
                let path = CGMutablePath()
                for i in 0..<8 {
                    let angle = CGFloat(i) * .pi / 4
                    let r: CGFloat = i % 2 == 0 ? 16 : 3.5
                    let p = CGPoint(x: c.x + cos(angle) * r, y: c.y + sin(angle) * r)
                    i == 0 ? path.move(to: p) : path.addLine(to: p)
                }
                path.closeSubpath()
                ctx.addPath(path)
                ctx.setFillColor(UIColor.white.cgColor)
                ctx.fillPath()
            }
        }
    }

    /// Small rectangle for confetti.
    static var confetti: SKTexture {
        cached("confetti") {
            render(size: CGSize(width: 10, height: 16), scale: 2) { ctx in
                ctx.setFillColor(UIColor.white.cgColor)
                ctx.fill(CGRect(x: 0, y: 0, width: 10, height: 16))
            }
        }
    }

    /// A glossy sphere in the player's color.
    static func token(color: UIColor) -> SKTexture {
        cached("token-\(color.hashValue)") {
            render(size: CGSize(width: 64, height: 64)) { ctx in
                let rect = CGRect(x: 2, y: 2, width: 60, height: 60)
                ctx.addEllipse(in: rect)
                ctx.clip()

                let colors = [color.lighter(0.55).cgColor, color.cgColor, color.darker(0.55).cgColor] as CFArray
                let gradient = CGGradient(colorsSpace: CGColorSpaceCreateDeviceRGB(), colors: colors,
                                          locations: [0, 0.45, 1])!
                ctx.drawRadialGradient(gradient,
                                       startCenter: CGPoint(x: 24, y: 20), startRadius: 2,
                                       endCenter: CGPoint(x: 32, y: 32), endRadius: 34,
                                       options: [.drawsAfterEndLocation])

                // Specular highlight.
                let highlight = [UIColor.white.withAlphaComponent(0.85).cgColor,
                                 UIColor.white.withAlphaComponent(0).cgColor] as CFArray
                let hg = CGGradient(colorsSpace: CGColorSpaceCreateDeviceRGB(), colors: highlight, locations: [0, 1])!
                ctx.drawRadialGradient(hg, startCenter: CGPoint(x: 22, y: 18), startRadius: 0,
                                       endCenter: CGPoint(x: 22, y: 18), endRadius: 16, options: [])

                ctx.resetClip()
                ctx.setStrokeColor(UIColor.white.withAlphaComponent(0.55).cgColor)
                ctx.setLineWidth(2)
                ctx.strokeEllipse(in: rect.insetBy(dx: 1, dy: 1))
            }
        }
    }

    static func gradient(top: UIColor, bottom: UIColor, size: CGSize) -> SKTexture {
        SKTexture(image: render(size: size, scale: 1) { ctx in
            let colors = [top.cgColor, bottom.cgColor] as CFArray
            let gradient = CGGradient(colorsSpace: CGColorSpaceCreateDeviceRGB(), colors: colors, locations: [0, 1])!
            ctx.drawLinearGradient(gradient, start: .zero, end: CGPoint(x: 0, y: size.height), options: [])
        })
    }
}
