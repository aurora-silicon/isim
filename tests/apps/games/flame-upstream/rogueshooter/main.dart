// SPDX-License-Identifier: MIT
// Rogue Shooter (flame-engine/flame examples/games/rogue_shooter) for the isim games corpus. It replaces the
// example's lib/main.dart with the same GameWidget, the harness hooks (aurora_gamestats.dart) and an autopilot.
//
// Touch is the game's own: drag anywhere to move the ship; it fires while the drag lasts. While nobody has touched
// the screen for three seconds, the autopilot flies the ship along a figure eight in the lower part of the screen and
// keeps firing. Enemies arrive by themselves (100 a second), so the scene is busy from the first frame.
import 'dart:math';

import 'package:flame/components.dart';
import 'package:flame/game.dart';
import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';
import 'package:rogue_shooter/aurora_gamestats.dart';
import 'package:rogue_shooter/components/player_component.dart';
import 'package:rogue_shooter/rogue_shooter_game.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await SystemChrome.setPreferredOrientations([DeviceOrientation.portraitUp]);
  runApp(rogueShooter(openGameLog()));
}

Widget rogueShooter(void Function(String) log) {
  final game = RogueShooterGame();
  final stats = GameStats('flame-rogueshooter', log);
  game
    ..add(stats)
    ..add(RoguePilot(stats));
  return GameStatsShell(
    stats: stats,
    child: GameWidget(game: game),
  );
}

class RoguePilot extends Component with HasGameReference<RogueShooterGame> {
  RoguePilot(this.stats);

  final GameStats stats;
  double _t = 0;
  bool _flying = false;

  @override
  void update(double dt) {
    final player = game.children.whereType<PlayerComponent>().firstOrNull;
    if (player == null || !player.isLoaded || !stats.ready) return;
    if (!stats.idle) {
      // The game's drag handlers fly and fire from here on.
      _flying = false;
      return;
    }
    if (!_flying) {
      _flying = true;
      player.beginFire();
    }
    _t += dt;
    final size = game.size;
    player.position.setValues(
      size.x * (.5 + .36 * sin(_t * .9)),
      size.y * (.72 + .08 * sin(_t * 1.8)),
    );
  }
}
