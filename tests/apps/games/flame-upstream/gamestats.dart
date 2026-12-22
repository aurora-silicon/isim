// SPDX-License-Identifier: MIT
// The isim games harness hooks, shared by the upstream Flame games in this directory. It is added to an unchanged
// FlameGame from outside, as Comet Current (../flame) does it inside its own game:
//   - `GAMESTAT ready` after the first frame drawn with the game's world loaded;
//   - every second of play, `GAMESTAT name=<name> t=<s> frames=<n> fps=<f> p50_ms=<x> p99_ms=<y> max_ms=<z>` from the
//     Flame ticker's intervals, printed and appended to Documents/gamestats.txt;
//   - `GAMESTAT touch down` on every press;
//   - the 64 x 64 touch-to-photon marker, 16 logical pixels in from the safe area's top left, drawn last in the game's
//     own frame: black, white while any pointer is down.
// GameStatsShell can also lay a game out at a fixed logical height and scale it to the screen, for games whose levels
// assume a desktop window's height; the marker stays 64 x 64 screen points.
// It also tells a game's autoplay when nobody has touched the screen for a while (`idle`).
import 'dart:io';

import 'package:flame/components.dart';
import 'package:flame/game.dart';
import 'package:flutter/widgets.dart';

/// Uses the Flame ticker interval, before any simulation time step limits.
class FrameStats {
  FrameStats(this.name, this.log);

  final String name;
  final void Function(String) log;
  final _samples = <double>[];
  double _elapsed = 0, _window = 0;
  int _next = 1;

  void add(double dt) {
    if (dt <= 0) return;
    _elapsed += dt;
    _window += dt;
    _samples.add(dt * 1000);
    if (_elapsed < _next) return;
    _samples.sort();
    final n = _samples.length;
    String percentile(double fraction) =>
        _samples[(n * fraction).ceil() - 1].toStringAsFixed(2);
    log(
      'GAMESTAT name=$name t=${_elapsed.floor()} frames=$n '
      'fps=${(n / _window).toStringAsFixed(2)} '
      'p50_ms=${percentile(.5)} p99_ms=${percentile(.99)} '
      'max_ms=${_samples.last.toStringAsFixed(2)}',
    );
    _next = _elapsed.floor() + 1;
    _samples.clear();
    _window = 0;
  }
}

void Function(String) openGameLog() {
  final home = Platform.environment['HOME'] ?? Directory.systemTemp.parent.path;
  final file = File('$home/Documents/gamestats.txt');
  Future<void> writes = Future.value();
  return (line) {
    print(line);
    // Serialize appends off the render path, including rapid touch events.
    writes = writes.then((_) async {
      try {
        await file.parent.create(recursive: true);
        await file.writeAsString('$line\n', mode: FileMode.append, flush: true);
      } on FileSystemException catch (error) {
        stderr.writeln(error);
      }
    });
  };
}

/// Added to the game's root, so it updates with the game's ticker. The camera (world, HUD and viewport) has the
/// highest priority, 0x7fffffff; this component has it too and is added after the camera, so it draws last.
class GameStats extends Component with HasGameReference<FlameGame> {
  GameStats(String name, this.log, {this.idleAfter = 3})
    : stats = FrameStats(name, log),
      super(priority: 0x7fffffff);

  final void Function(String) log;
  final FrameStats stats;

  /// Seconds without a finger on the screen before [idle] turns true again.
  final double idleAfter;

  /// Fingers on the screen and where they are now, in the game's logical pixels.
  final pointers = <int, Offset>{};

  /// Called on every press with where it landed and how many fingers are down, including this one.
  void Function(Offset at, int held)? onPress;

  EdgeInsets insets = EdgeInsets.zero;

  /// The screen in logical pixels, and how much larger it shows the game's canvas (GameStatsShell.height).
  Size screen = Size.zero;
  double scale = 1;

  bool ready = false;
  bool _drawn = false;
  double _sinceTouch = double.infinity;
  final _paint = Paint();

  /// Nobody has touched the screen yet, or not for [idleAfter] seconds: autoplay may drive the game.
  bool get idle => pointers.isEmpty && _sinceTouch >= idleAfter;

  void down(PointerDownEvent e) {
    pointers[e.pointer] = e.localPosition;
    _sinceTouch = 0;
    log('GAMESTAT touch down');
    onPress?.call(e.localPosition, pointers.length);
  }

  void move(PointerMoveEvent e) {
    if (pointers.containsKey(e.pointer)) pointers[e.pointer] = e.localPosition;
  }

  void up(PointerEvent e) {
    pointers.remove(e.pointer);
    _sinceTouch = 0;
  }

  @override
  void update(double dt) {
    if (ready) stats.add(dt);
    if (pointers.isEmpty) _sinceTouch += dt;
  }

  @override
  void render(Canvas canvas) {
    canvas.drawRect(
      Rect.fromLTWH(
        (insets.left + 16) / scale,
        (insets.top + 16) / scale,
        64 / scale,
        64 / scale,
      ),
      _paint..color = Color(pointers.isEmpty ? 0xff000000 : 0xffffffff),
    );
    if (!_drawn && game.world.isMounted) {
      _drawn = true;
      WidgetsBinding.instance.addPostFrameCallback((_) {
        ready = true;
        log('GAMESTAT ready');
      });
    }
  }
}

/// Feeds the screen's pointers to [stats] (in screen coordinates) without taking them from the game below.
class GameStatsShell extends StatelessWidget {
  const GameStatsShell({
    required this.stats,
    required this.child,
    this.height,
    super.key,
  });

  final GameStats stats;
  final Widget child;

  /// When set, [child] is laid out this many logical pixels tall and as wide as the screen's aspect ratio makes it,
  /// then scaled to fill the screen.
  final double? height;

  @override
  Widget build(BuildContext context) {
    stats.insets = MediaQuery.viewPaddingOf(context);
    stats.screen = MediaQuery.sizeOf(context);
    final height = this.height;
    return Listener(
      behavior: HitTestBehavior.translucent,
      onPointerDown: stats.down,
      onPointerMove: stats.move,
      onPointerUp: stats.up,
      onPointerCancel: stats.up,
      child: height == null
          ? child
          : LayoutBuilder(
              builder: (context, box) {
                stats.scale = box.maxHeight / height;
                return FittedBox(
                  fit: BoxFit.fill,
                  child: SizedBox(
                    width: box.maxWidth / stats.scale,
                    height: height,
                    child: child,
                  ),
                );
              },
            ),
    );
  }
}
