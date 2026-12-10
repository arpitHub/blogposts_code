import SwiftUI
import UIKit

struct SnakePalette: Hashable {
    let head: UIColor
    let tail: UIColor
}

/// Colors for the board, snakes, ladders and the screens around them.
struct BoardTheme: Identifiable, Hashable {
    let id: String
    let name: String
    let backgroundTop: UIColor
    let backgroundBottom: UIColor
    let boardBase: UIColor
    let tileA: UIColor
    let tileB: UIColor
    let number: UIColor
    let accent: UIColor
    let ladder: UIColor
    let finish: UIColor
    let snakes: [SnakePalette]

    var backgroundGradient: LinearGradient {
        LinearGradient(colors: [Color(backgroundTop), Color(backgroundBottom)],
                       startPoint: .top, endPoint: .bottom)
    }

    var accentColor: Color { Color(accent) }

    func snakePalette(at index: Int) -> SnakePalette { snakes[index % snakes.count] }
}

extension BoardTheme {
    static let neonNoir = BoardTheme(
        id: "neon-noir", name: "Neon Noir",
        backgroundTop: UIColor(hex: 0x07070F), backgroundBottom: UIColor(hex: 0x171035),
        boardBase: UIColor(hex: 0x0B0B1A),
        tileA: UIColor(hex: 0x12122A), tileB: UIColor(hex: 0x1B1B3D),
        number: UIColor(hex: 0x8EA0FF), accent: UIColor(hex: 0x00F0FF),
        ladder: UIColor(hex: 0xFFD34D), finish: UIColor(hex: 0xFF2E88),
        snakes: [
            SnakePalette(head: UIColor(hex: 0xFF2E88), tail: UIColor(hex: 0x7A1FFF)),
            SnakePalette(head: UIColor(hex: 0x00F0FF), tail: UIColor(hex: 0x0057FF)),
            SnakePalette(head: UIColor(hex: 0xB6FF00), tail: UIColor(hex: 0x00B37A)),
        ]
    )

    static let midnightGold = BoardTheme(
        id: "midnight-gold", name: "Midnight Gold",
        backgroundTop: UIColor(hex: 0x0A0A0A), backgroundBottom: UIColor(hex: 0x1F190F),
        boardBase: UIColor(hex: 0x0E0C09),
        tileA: UIColor(hex: 0x17140F), tileB: UIColor(hex: 0x231D14),
        number: UIColor(hex: 0xC9A961), accent: UIColor(hex: 0xE8C26A),
        ladder: UIColor(hex: 0xF2D28B), finish: UIColor(hex: 0xE8C26A),
        snakes: [
            SnakePalette(head: UIColor(hex: 0xE8C26A), tail: UIColor(hex: 0x7A5A1F)),
            SnakePalette(head: UIColor(hex: 0xD8D8E0), tail: UIColor(hex: 0x4A4A55)),
            SnakePalette(head: UIColor(hex: 0xC8834A), tail: UIColor(hex: 0x4A2A12)),
        ]
    )

    static let synthwave = BoardTheme(
        id: "synthwave", name: "Synthwave",
        backgroundTop: UIColor(hex: 0x12002B), backgroundBottom: UIColor(hex: 0x3A0C45),
        boardBase: UIColor(hex: 0x170530),
        tileA: UIColor(hex: 0x1E0838), tileB: UIColor(hex: 0x2B0F4A),
        number: UIColor(hex: 0xFF9AE0), accent: UIColor(hex: 0xFF6AD5),
        ladder: UIColor(hex: 0xFFE66D), finish: UIColor(hex: 0xFF9E3D),
        snakes: [
            SnakePalette(head: UIColor(hex: 0xFF6AD5), tail: UIColor(hex: 0x8A3FD8)),
            SnakePalette(head: UIColor(hex: 0xFF9E3D), tail: UIColor(hex: 0xFF3D6E)),
            SnakePalette(head: UIColor(hex: 0x29F3FF), tail: UIColor(hex: 0x6A2BE2)),
        ]
    )

    static let arcticGlass = BoardTheme(
        id: "arctic-glass", name: "Arctic Glass",
        backgroundTop: UIColor(hex: 0x04121F), backgroundBottom: UIColor(hex: 0x0D2E46),
        boardBase: UIColor(hex: 0x061A2B),
        tileA: UIColor(hex: 0x0C2236), tileB: UIColor(hex: 0x11324C),
        number: UIColor(hex: 0x9FE7FF), accent: UIColor(hex: 0x7CF7E4),
        ladder: UIColor(hex: 0xF4FBFF), finish: UIColor(hex: 0x7CF7E4),
        snakes: [
            SnakePalette(head: UIColor(hex: 0x7CF7E4), tail: UIColor(hex: 0x1C8DB0)),
            SnakePalette(head: UIColor(hex: 0x9C8CFF), tail: UIColor(hex: 0x3F3A99)),
            SnakePalette(head: UIColor(hex: 0xFF8FA3), tail: UIColor(hex: 0x8A2A4F)),
        ]
    )

    static let all: [BoardTheme] = [.neonNoir, .midnightGold, .synthwave, .arcticGlass]

    static func named(_ id: String) -> BoardTheme { all.first { $0.id == id } ?? .neonNoir }
}

/// Token colors players can pick from.
enum TokenPalette {
    static let colors: [UIColor] = [
        UIColor(hex: 0x00F0FF), // cyan
        UIColor(hex: 0xFF2E88), // pink
        UIColor(hex: 0xFFD34D), // gold
        UIColor(hex: 0xB6FF00), // lime
        UIColor(hex: 0x9C8CFF), // violet
        UIColor(hex: 0xFF8A3D), // orange
    ]

    static func color(_ index: Int) -> UIColor { colors[((index % colors.count) + colors.count) % colors.count] }
}

extension UIColor {
    convenience init(hex: UInt32, alpha: CGFloat = 1) {
        self.init(red: CGFloat((hex >> 16) & 0xFF) / 255,
                  green: CGFloat((hex >> 8) & 0xFF) / 255,
                  blue: CGFloat(hex & 0xFF) / 255,
                  alpha: alpha)
    }

    /// Mix toward another color. `amount` 0 keeps self, 1 gives `other`.
    func mixed(with other: UIColor, amount: CGFloat) -> UIColor {
        var r1: CGFloat = 0, g1: CGFloat = 0, b1: CGFloat = 0, a1: CGFloat = 0
        var r2: CGFloat = 0, g2: CGFloat = 0, b2: CGFloat = 0, a2: CGFloat = 0
        getRed(&r1, green: &g1, blue: &b1, alpha: &a1)
        other.getRed(&r2, green: &g2, blue: &b2, alpha: &a2)
        let t = max(0, min(1, amount))
        return UIColor(red: r1 + (r2 - r1) * t, green: g1 + (g2 - g1) * t,
                       blue: b1 + (b2 - b1) * t, alpha: a1 + (a2 - a1) * t)
    }

    func lighter(_ amount: CGFloat) -> UIColor { mixed(with: .white, amount: amount) }
    func darker(_ amount: CGFloat) -> UIColor { mixed(with: .black, amount: amount) }
}
