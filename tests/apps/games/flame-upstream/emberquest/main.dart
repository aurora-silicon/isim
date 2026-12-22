// SPDX-License-Identifier: MIT
// Ember Quest (flame-engine/flame doc/tutorials/platformer) for the isim games corpus. It replaces the tutorial's
// lib/main.dart: the same GameWidget and overlays, plus the harness hooks (aurora_gamestats.dart), touch controls
// (the tutorial reads only the keyboard) and an autopilot.
//
// The tutorial builds its level up from the bottom of a desktop browser window, up to ten 64 px rows; on a phone in
// landscape (about 400 points tall) the upper rows would be off screen, so the game is laid out 640 logical pixels
// tall and scaled to the screen (GameStatsShell.height).
//
// Touch: hold the left third of the screen to run left, the right third to run right; a press in the middle third,
// or a second finger anywhere, jumps. The main menu closes by itself one second after the first frame, and Game Over
// restarts by itself after two seconds. While nobody has touched the screen for three seconds, the autopilot runs
// right; at edges, walls, water enemies and platforms within reach it picks the jump (and the steering in the air)
// that lands furthest ahead clear of enemies, from a simulation of Ember's own motion a few seconds ahead.
import 'dart:math';

import 'package:flame/components.dart';
import 'package:flame/game.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import 'actors/ember.dart';
import 'actors/water_enemy.dart';
import 'aurora_gamestats.dart';
import 'ember_quest.dart';
import 'objects/ground_block.dart';
import 'objects/platform_block.dart';
import 'overlays/game_over.dart';
import 'overlays/main_menu.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await SystemChrome.setPreferredOrientations([
    DeviceOrientation.landscapeLeft,
    DeviceOrientation.landscapeRight,
  ]);
  runApp(emberQuest(openGameLog()));
}

Widget emberQuest(void Function(String) log) {
  final game = EmberQuestGame();
  final stats = GameStats('flame-emberquest', log);
  game
    ..add(stats)
    ..add(EmberPilot(stats));
  return GameStatsShell(
    stats: stats,
    height: 640,
    child: GameWidget<EmberQuestGame>(
      game: game,
      overlayBuilderMap: {
        'MainMenu': (_, game) => MainMenu(game: game),
        'GameOver': (_, game) => GameOver(game: game),
      },
      initialActiveOverlays: const ['MainMenu'],
    ),
  );
}

class EmberPilot extends Component with HasGameReference<EmberQuestGame> {
  EmberPilot(this.stats) {
    stats.onPress = (at, held) {
      if (!isMounted) return;
      final third = stats.screen.width / 3;
      if (held > 1 || (at.dx >= third && at.dx <= 2 * third)) _jump = true;
    };
  }

  final GameStats stats;
  double _menu = 0, _over = 0;
  bool _jump = false, _steering = false;

  @override
  void update(double dt) {
    final overlays = game.overlays;
    if (overlays.isActive('MainMenu')) {
      if (stats.ready && (_menu += dt) > 1) overlays.remove('MainMenu');
      _jump = false;
      return;
    }
    if (overlays.isActive('GameOver')) {
      if ((_over += dt) > 2) {
        // What the overlay's Play Again button does.
        game.reset();
        overlays.remove('GameOver');
      }
      _jump = false;
      return;
    }
    _over = 0;
    final ember = game.world.children.whereType<EmberPlayer>().firstOrNull;
    if (ember == null || !ember.isLoaded) return;
    if (stats.idle) {
      _autopilot(ember, dt);
    } else {
      _touch(ember);
    }
  }

  void _touch(EmberPlayer ember) {
    if (_jump) ember.hasJumped = true;
    _jump = false;
    // Leave the direction to the keyboard while no finger is down.
    if (stats.pointers.isEmpty) {
      if (_steering) ember.horizontalDirection = 0;
      _steering = false;
      return;
    }
    final third = stats.screen.width / 3;
    var direction = 0;
    for (final p in stats.pointers.values) {
      if (p.dx < third) direction--;
      if (p.dx > 2 * third) direction++;
    }
    ember.horizontalDirection = direction.clamp(-1, 1);
    _steering = true;
  }

  void _autopilot(EmberPlayer ember, double dt) {
    _steering = true;
    final r = ember.width / 2;
    final feet = ember.y + r, head = ember.y - r;
    final blocks = <Rect>[], enemies = <Rect>[];
    var standing = false, floorAhead = false, wall = false, ledge = false;
    var enemy = false;
    for (final c in game.world.children) {
      if (c is GroundBlock || c is PlatformBlock) {
        final b = c as PositionComponent; // anchored bottom left
        if (b.x < ember.x - 300 || b.x > ember.x + 800) continue;
        final block = Rect.fromLTRB(b.x, b.y - b.height, b.x + b.width, b.y);
        blocks.add(block);
        bool under(double x) => x >= block.left - 4 && x <= block.right + 4;
        if ((block.top - feet).abs() < 12) {
          if (under(ember.x)) standing = true;
          if (under(ember.x + r + 24)) floorAhead = true;
        }
        if (block.left > ember.x &&
            block.left < ember.x + r + 120 &&
            block.bottom > head + 4 &&
            block.top < feet - 4) {
          wall = true;
        }
        if (block.right > ember.x - r &&
            block.left < ember.x + 4 * r &&
            block.top < feet - 40 &&
            block.top > feet - 200) {
          ledge = true;
        }
      } else if (c is WaterEnemy) {
        final left = c.x, top = c.y - c.height;
        // Enemies pace two blocks back and forth: keep clear of a little more than the sprite.
        enemies.add(
          Rect.fromLTRB(left - 12, top - 4, left + c.width + 12, c.y),
        );
        if (left + c.width > ember.x - r &&
            left < ember.x + 4 * r &&
            c.y > head &&
            top < feet) {
          enemy = true;
        }
      }
    }
    final world = (
      floors: _merge(blocks, horizontal: true),
      walls: _merge(blocks, horizontal: false),
      enemies: enemies,
    );
    if (standing && ember.velocity.y >= 0) {
      _plan = null;
      ember.horizontalDirection = 1;
      if (!floorAhead || wall || enemy || ledge) {
        final plan = _best(
          ember,
          world,
          -ember.jumpSpeed,
          climb: !floorAhead || wall || enemy,
        );
        if (plan != null) {
          _plan = plan;
          _planTime = 0;
          ember.hasJumped = true;
          ember.horizontalDirection = plan.first;
        } else if (!floorAhead || wall) {
          ember.hasJumped = true; // nothing better: jump and steer in the air
        } else if (enemy) {
          ember.horizontalDirection = 0; // let it pace away
        }
      }
      return;
    }
    // In the air: follow the plan while it still lands, else plan again from here.
    _planTime += dt;
    final plan = _plan;
    if (plan != null && (_check = (_check + 1) % 6) == 0) {
      final hold = plan.hold - _planTime;
      if (_land(ember, world, ember.velocity.y, plan.first, hold, plan.then) ==
          null) {
        _plan = null;
      }
    }
    if (_plan == null) {
      _plan = _best(ember, world, ember.velocity.y, climb: true);
      _planTime = 0;
    }
    final now = _plan;
    ember.horizontalDirection = now == null
        ? 1
        : (_planTime < now.hold ? now.first : now.then);
  }

  ({int first, double hold, int then})? _plan;
  double _planTime = 0;
  int _check = 0;

  /// The plan (hold [first] for [hold] seconds, then [then]) that lands furthest right; with [climb] false, only one
  /// that lands higher than Ember stands.
  ({int first, double hold, int then})? _best(
    EmberPlayer e,
    _Blocks world,
    double vy, {
    required bool climb,
  }) {
    ({int first, double hold, int then})? best;
    var bestX = double.negativeInfinity;
    for (final first in const [1, 0, -1]) {
      for (final hold in const [0.0, .1, .2, .35, .5, .75]) {
        for (final then in const [1, 0]) {
          if (then == 0 && first != 1) continue;
          final at = _land(e, world, vy, first, hold, then);
          if (at == null || at.dx <= e.x + 8) continue;
          if (!climb && at.dy > e.y + e.height / 2 - 40) continue;
          if (at.dx > bestX) {
            bestX = at.dx;
            best = (first: first, hold: hold, then: then);
          }
        }
      }
    }
    return best;
  }

  /// Ember's own motion (per 1/60 s gravity, its speed limits) holding [first] for [hold] seconds and then [then]:
  /// where it comes down with its centre over a floor (its x and the floor's top), or null for a pit or an enemy in
  /// the way. Walls stop it while its centre is beside them and ceilings while it is under them; like its circular
  /// hitbox, it slides past corners.
  Offset? _land(
    EmberPlayer e,
    _Blocks world,
    double vy,
    int first,
    double hold,
    int then,
  ) {
    final r = e.width / 2;
    var x = e.x, y = e.y;
    for (var i = 0; i < 240; i++) {
      final direction = i / 60 < hold ? first : then;
      vy = (vy + e.gravity).clamp(-e.jumpSpeed, e.terminalVelocity);
      x += direction * e.moveSpeed / 60;
      y += vy / 60;
      for (final s in world.walls) {
        if (y <= s.top || y >= s.bottom) continue;
        if (x < s.left && x + r > s.left) x = s.left - r;
        if (x > s.right && x - r < s.right) x = s.right + r;
      }
      for (final s in world.floors) {
        if (x < s.left || x > s.right) continue;
        if (vy >= 0 && y < s.top && y + r >= s.top) return Offset(x, s.top);
        if (vy < 0 && y > s.bottom && y - r < s.bottom) y = s.bottom + r;
      }
      for (final s in world.enemies) {
        final dx = x - x.clamp(s.left, s.right),
            dy = y - y.clamp(s.top, s.bottom);
        if (dx * dx + dy * dy < r * r) return null;
      }
      if (y - r > game.size.y) return null;
    }
    return null;
  }

  /// Blocks side by side (floors) or stacked (walls) joined into one rectangle; new segments overlap the last by a
  /// few pixels.
  static List<Rect> _merge(List<Rect> blocks, {required bool horizontal}) {
    final sorted = [...blocks]
      ..sort(
        (a, b) => horizontal
            ? (a.top != b.top
                  ? a.top.compareTo(b.top)
                  : a.left.compareTo(b.left))
            : (a.left != b.left
                  ? a.left.compareTo(b.left)
                  : a.top.compareTo(b.top)),
      );
    final out = <Rect>[];
    for (final b in sorted) {
      if (out.isNotEmpty) {
        final last = out.last;
        if (horizontal &&
            (b.top - last.top).abs() < 1 &&
            b.left <= last.right + 2) {
          out.last = Rect.fromLTRB(
            last.left,
            last.top,
            max(last.right, b.right),
            last.bottom,
          );
          continue;
        }
        if (!horizontal &&
            (b.left - last.left).abs() < 1 &&
            b.top <= last.bottom + 2) {
          out.last = Rect.fromLTRB(
            last.left,
            last.top,
            last.right,
            max(last.bottom, b.bottom),
          );
          continue;
        }
      }
      out.add(b);
    }
    return out;
  }
}

typedef _Blocks = ({List<Rect> floors, List<Rect> walls, List<Rect> enemies});
