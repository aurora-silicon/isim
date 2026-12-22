// SPDX-License-Identifier: MIT
// Shared by the games' widget tests (build.sh copies it to test/harness.dart).
import 'package:flutter/rendering.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';

final _boundary = GlobalKey();

/// Shows [app] with a 30 px top safe-area inset and runs it until it logs `GAMESTAT ready`, letting its images load.
Future<void> start(WidgetTester tester, Widget app, List<String> lines) async {
  await tester.pumpWidget(
    MediaQuery(
      data: const MediaQueryData(
        size: Size(800, 600),
        viewPadding: EdgeInsets.only(top: 30),
      ),
      child: RepaintBoundary(key: _boundary, child: app),
    ),
  );
  for (var i = 0; i < 1000 && !lines.contains('GAMESTAT ready'); i++) {
    await tester.runAsync(
      () => Future<void>.delayed(const Duration(milliseconds: 10)),
    );
    await tester.pump(const Duration(milliseconds: 16));
  }
  expect(lines, contains('GAMESTAT ready'));
}

/// [seconds] of 60 Hz frames; every tenth frame also lets real I/O finish (asset loads and image decodes).
Future<void> play(WidgetTester tester, double seconds) async {
  for (var i = 0; i < seconds * 60; i++) {
    if (i % 10 == 0) {
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 1)),
      );
    }
    await tester.pump(const Duration(milliseconds: 16));
  }
}

/// The marker, 64 x 64 at (16, 46): [rgba] at its corners.
Future<void> expectMarker(WidgetTester tester, int rgba) async {
  await tester.pump(const Duration(milliseconds: 16));
  final boundary =
      _boundary.currentContext!.findRenderObject()! as RenderRepaintBoundary;
  await tester.runAsync(() async {
    final image = await boundary.toImage();
    final bytes = (await image.toByteData())!;
    for (final (x, y) in [(16, 46), (79, 109), (16, 109), (79, 46)]) {
      expect(
        bytes.getUint32((y * image.width + x) * 4),
        rgba,
        reason: 'marker pixel ($x, $y)',
      );
    }
    image.dispose();
  });
}

/// The marker is black, white while a finger is down at [at], black again after; each press logs `touch down`.
Future<void> touchMarker(
  WidgetTester tester,
  List<String> lines,
  Offset at,
) async {
  final before = lines.where((l) => l == 'GAMESTAT touch down').length;
  await expectMarker(tester, 0x000000ff);
  final finger = await tester.startGesture(at);
  await expectMarker(tester, 0xffffffff);
  await finger.up();
  await expectMarker(tester, 0x000000ff);
  expect(lines.where((l) => l == 'GAMESTAT touch down'), hasLength(before + 1));
}

/// A per-second stats line was logged for [name].
void expectStats(List<String> lines, String name) {
  final stat = RegExp(
    '^GAMESTAT name=$name t=1 frames=[0-9]+ fps=[0-9.]+ '
    r'p50_ms=[0-9.]+ p99_ms=[0-9.]+ max_ms=[0-9.]+$',
  );
  expect(lines.where(stat.hasMatch), isNotEmpty, reason: lines.join('\n'));
}
