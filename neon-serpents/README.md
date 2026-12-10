# Neon Serpents

A native iOS snakes & ladders game with a dark neon look, built with **SwiftUI + SpriteKit**.
All art, effects and audio are generated in code. The app ships no image or sound files
except the app icon.

## Features

- **Polished 2D board**: glass tiles, glowing snakes with scales, eyes and forked tongues,
  neon ladders. The board is drawn once with Core Graphics (soft shadows and gradients) and
  shown as one sprite, so animation stays smooth.
- **Animated play**: tokens hop square by square, climb ladders with a sparkle trail, and
  slide down along the snake's body. Snake bites flash the screen and shake the board. A win
  brings a confetti burst.
- **Play against the computer**: 1 to 3 opponents (Viper, Nova, Onyx).
- **Boards**: Classic, Serpent's Den (10 snakes), Skyline (9 ladders), and a **random board**
  generator. The same seed always builds the same layout.
- **4 themes**: Neon Noir, Midnight Gold, Synthwave, Arctic Glass.
- **Rules**: finish on an exact roll, bounce back, or win on any roll; a six rolls again;
  three sixes in a row lose the turn.
- **Sound & haptics**: a synthesized ambient music loop and effects for dice, steps, ladders,
  snakes and wins, plus Taptic feedback. Each can be turned off in Settings.
- Stats on the device: games, wins, win rate, and the fewest rolls in a win.

## Build

Requirements: Xcode 15 or later, iOS 17 or later, and [XcodeGen](https://github.com/yonaskolb/XcodeGen).

```bash
brew install xcodegen
cd neon-serpents
xcodegen generate
open NeonSerpents.xcodeproj
```

In Xcode, select the **NeonSerpents** target, then under *Signing & Capabilities* choose your team.
You may also need to change the bundle ID (`com.neonserpents.app` in `project.yml`). Then run it
on a simulator or a device. Haptics only work on a real iPhone.

Run the tests with ⌘U, or:

```bash
xcodebuild test -scheme NeonSerpents -destination 'platform=iOS Simulator,name=iPhone 15'
```

## Layout

```
NeonSerpents/
  App/          App entry point, scene-phase handling for music
  Models/       BoardLayout (presets, random generator, validation), GameEngine (rules), themes
  Rendering/    BoardGeometry (square → point, snake curves), BoardRenderer (Core Graphics art),
                TextureFactory (token spheres, glows, sparkles)
  Game/         BoardScene (SpriteKit animation), TokenNode, GameViewModel (turn flow, AI)
  Audio/        SoundManager (AVAudioEngine synthesis), Haptics
  Views/        Home, Setup, Game, Dice, Settings, shared components
NeonSerpentsTests/  Engine and board-generation tests
```

`GameEngine` is a pure value type. It works out each roll as a `TurnResult` (path, jump,
bounce, extra turn, win), and `BoardScene` only plays that result back. You can test or
change the rules without touching the graphics.
