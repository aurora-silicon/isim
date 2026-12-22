// SPDX-License-Identifier: MIT
import 'package:comet_current/main.dart';
import 'package:comet_current/stats.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('percentiles retain slow frames and reset each second', () {
    final lines = <String>[];
    final stats = FrameStats(lines.add);
    stats.add(0);
    for (int i = 0; i < 99; i++) {
      stats.add(.009);
    }
    stats.add(.109);
    stats.add(1);
    expect(lines, [
      'GAMESTAT name=flame t=1 frames=100 fps=100.00 p50_ms=9.00 p99_ms=9.00 max_ms=109.00',
      'GAMESTAT name=flame t=2 frames=1 fps=1.00 p50_ms=1000.00 p99_ms=1000.00 max_ms=1000.00',
    ]);
  });

  testWidgets('safe area marker, movement, multitouch and cancellation', (
    tester,
  ) async {
    final lines = <String>[];
    final game = CometCurrent(lines.add);
    final key = GlobalKey();
    await tester.pumpWidget(
      MediaQuery(
        data: const MediaQueryData(viewPadding: EdgeInsets.only(top: 30)),
        child: RepaintBoundary(key: key, child: Flight(game)),
      ),
    );
    for (int i = 0; i < 8; i++) {
      await tester.pump(const Duration(milliseconds: 16));
    }
    expect(lines, ['GAMESTAT ready']);
    Future<void> marker(int channel) async {
      await tester.pump(const Duration(milliseconds: 16));
      final boundary =
          key.currentContext!.findRenderObject()! as RenderRepaintBoundary;
      await tester.runAsync(() async {
        final image = await boundary.toImage();
        final bytes = (await image.toByteData())!;
        for (final (x, y) in [(16, 46), (79, 109)]) {
          final index = (y * image.width + x) * 4;
          expect(bytes.getUint32(index), channel);
        }
        image.dispose();
      });
    }

    await marker(0x000000ff);
    final x = game.ship.dx;
    final first = await tester.startGesture(const Offset(130, 450));
    await first.moveTo(const Offset(80, 450));
    await marker(0xffffffff);
    expect(game.ship.dx, lessThan(x));
    expect(game.target, const Offset(80, 450));
    final second = await tester.startGesture(const Offset(150, 320));
    await first.up();
    await marker(0xffffffff);
    await second.cancel();
    await marker(0x000000ff);
    expect(lines.where((s) => s == 'GAMESTAT touch down'), hasLength(2));
    await tester.pumpWidget(const SizedBox());
  });
}
