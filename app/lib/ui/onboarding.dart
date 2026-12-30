import 'package:flutter/material.dart';

import '../app_theme.dart';
import 'kit.dart';

class OnboardingPage {
  const OnboardingPage({required this.eyebrow, required this.title, required this.em, required this.copy, required this.kind});
  final String eyebrow;
  final String title;
  final String em;
  final String copy;
  final int kind;
}

const List<OnboardingPage> kOnboarding = [
  OnboardingPage(
    eyebrow: 'RE:PLAY · AI SPORTS INTELLIGENCE',
    title: 'TRAIN THE',
    em: 'MOMENT.',
    copy: 'Every mistake in a real match becomes a clip you can step back into and fix.',
    kind: 0,
  ),
  OnboardingPage(
    eyebrow: 'MATCH TO TRAINING',
    title: 'YOUR MISTAKE,',
    em: 'REPLAYED.',
    copy: 'The AI finds the moment, the pass you should have made, and puts you back inside it in 3D.',
    kind: 1,
  ),
  OnboardingPage(
    eyebrow: 'FOR THE WHOLE CLUB',
    title: 'THE COACH SEES',
    em: 'THE PATTERN.',
    copy: "Every player's mistakes, every team's week, one board that says what to train next.",
    kind: 2,
  ),
  OnboardingPage(
    eyebrow: 'READY',
    title: 'STEP ON THE',
    em: 'PITCH.',
    copy: 'Sign in with the account your club gave you. Same login as the RE:PLAY website.',
    kind: 3,
  ),
];

class OnboardingScreen extends StatefulWidget {
  const OnboardingScreen({super.key, required this.onDone});
  final VoidCallback onDone;

  @override
  State<OnboardingScreen> createState() => _OnboardingScreenState();
}

class _OnboardingScreenState extends State<OnboardingScreen> {
  final PageController _controller = PageController();
  int _page = 0;

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  void _next() {
    if (_page >= kOnboarding.length - 1) {
      widget.onDone();
      return;
    }
    _controller.nextPage(duration: const Duration(milliseconds: 320), curve: Curves.easeOutCubic);
  }

  @override
  Widget build(BuildContext context) {
    const p = Palette.dark;
    return Scaffold(
      backgroundColor: p.page,
      body: SafeArea(
        child: Column(
          children: [
            Padding(
              padding: const EdgeInsets.fromLTRB(20, 12, 12, 4),
              child: Row(
                children: [
                  Image.asset('assets/img/replay-wordmark-white.png',
                      height: 26, width: 130, fit: BoxFit.contain, alignment: Alignment.centerLeft),
                  const Spacer(),
                  TextButton(
                    onPressed: widget.onDone,
                    child: Text(
                      'SKIP',
                      style: TextStyle(
                          fontFamily: RType.family, fontSize: 11, fontWeight: FontWeight.w900, letterSpacing: 1.4, color: p.muted),
                    ),
                  ),
                ],
              ),
            ),
            Expanded(
              child: PageView.builder(
                controller: _controller,
                itemCount: kOnboarding.length,
                onPageChanged: (i) => setState(() => _page = i),
                itemBuilder: (context, i) => _OnboardingBody(page: kOnboarding[i]),
              ),
            ),
            Padding(
              padding: const EdgeInsets.fromLTRB(20, 8, 20, 18),
              child: Column(
                children: [
                  Row(
                    children: [
                      for (var i = 0; i < kOnboarding.length; i++)
                        AnimatedContainer(
                          duration: const Duration(milliseconds: 220),
                          margin: const EdgeInsets.only(right: 8),
                          height: 5,
                          width: i == _page ? 34 : 16,
                          color: i == _page ? p.yellow : p.line,
                        ),
                      const Spacer(),
                      Text('0${_page + 1} / 0${kOnboarding.length}', style: RType.tileLabel(p).copyWith(color: p.dim)),
                    ],
                  ),
                  const SizedBox(height: 16),
                  ReplayButton(label: _page == kOnboarding.length - 1 ? 'Get started' : 'Next', onPressed: _next),
                  const SizedBox(height: 8),
                  GestureDetector(
                    onTap: widget.onDone,
                    child: Padding(
                      padding: const EdgeInsets.symmetric(vertical: 8),
                      child: Text('I already have an account',
                          style: RType.rowSub(p).copyWith(color: p.text, fontWeight: FontWeight.w700)),
                    ),
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _OnboardingBody extends StatelessWidget {
  const _OnboardingBody({required this.page});
  final OnboardingPage page;

  @override
  Widget build(BuildContext context) {
    const p = Palette.dark;
    return Padding(
      padding: const EdgeInsets.fromLTRB(20, 8, 20, 8),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          // the graphic takes every pixel the copy does not need, so no page
          // ends up with a dead band above the buttons
          Expanded(
            child: ClipPath(
              clipper: const CutCornerClipper(size: 20),
              child: Container(
                width: double.infinity,
                decoration: BoxDecoration(color: p.panel, border: Border.all(color: p.line)),
                child: Stack(
                  children: [
                    Positioned.fill(child: CustomPaint(painter: _PitchPainter(kind: page.kind, palette: p))),
                    Positioned(
                      left: 14,
                      top: 14,
                      child: Container(
                        padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 6),
                        color: p.red,
                        child: Text('LIVE · 32:36',
                            style: TextStyle(
                                fontFamily: RType.family,
                                fontSize: 9,
                                fontWeight: FontWeight.w900,
                                letterSpacing: 1.2,
                                color: Colors.white)),
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
          const SizedBox(height: 26),
          Eyebrow(page.eyebrow),
          const SizedBox(height: 12),
          PageHeading(title: page.title, em: page.em, style: RType.h1(p).copyWith(fontSize: 34, height: 1.0)),
          const SizedBox(height: 12),
          Text(page.copy, style: RType.body(p).copyWith(color: p.muted, fontSize: 14, height: 1.5)),
          const SizedBox(height: 10),
        ],
      ),
    );
  }
}

/// The pitch graphic on each page: lines, players and the pass that was not
/// taken. Drawn, not an image, so it stays sharp on every screen.
class _PitchPainter extends CustomPainter {
  const _PitchPainter({required this.kind, required this.palette});
  final int kind;
  final Palette palette;

  @override
  void paint(Canvas canvas, Size size) {
    final p = palette;
    final line = Paint()
      ..color = Colors.white.withValues(alpha: 0.10)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1;
    canvas.drawRect(Rect.fromLTWH(0, 0, size.width, size.height), Paint()..color = p.pitch.withValues(alpha: 0.30));
    final stripe = Paint()..color = Colors.black.withValues(alpha: 0.10);
    for (var x = 0.0; x < size.width; x += 34) {
      canvas.drawRect(Rect.fromLTWH(x, 0, 17, size.height), stripe);
    }
    canvas.drawRect(Rect.fromLTWH(12, 12, size.width - 24, size.height - 24), line);
    canvas.drawLine(Offset(size.width / 2, 12), Offset(size.width / 2, size.height - 12), line);
    canvas.drawCircle(Offset(size.width / 2, size.height / 2), 42, line);

    final home = Offset(size.width * 0.30, size.height * 0.62);
    final target = Offset(size.width * 0.66, size.height * 0.30);
    final other = Offset(size.width * 0.52, size.height * 0.66);

    if (kind >= 1) {
      canvas.drawLine(
        home,
        other,
        Paint()
          ..color = p.yellow
          ..strokeWidth = 2.5
          ..style = PaintingStyle.stroke,
      );
      final dashed = Paint()
        ..color = p.green
        ..strokeWidth = 2
        ..style = PaintingStyle.stroke;
      var start = other;
      const steps = 7;
      for (var i = 0; i < steps; i++) {
        final end = Offset.lerp(other, target, (i + 1) / steps)!;
        if (i.isEven) canvas.drawLine(start, end, dashed);
        start = end;
      }
    }

    void dot(Offset at, Color color, {bool selected = false}) {
      canvas.drawCircle(at, selected ? 11 : 9, Paint()..color = color);
      if (selected) {
        canvas.drawCircle(
          at,
          16,
          Paint()
            ..color = color
            ..style = PaintingStyle.stroke
            ..strokeWidth = 1.5,
        );
      }
    }

    dot(home, p.red, selected: true);
    dot(other, p.yellow);
    dot(target, p.yellow);
    dot(Offset(size.width * 0.20, size.height * 0.34), p.yellow);
    dot(Offset(size.width * 0.78, size.height * 0.70), p.red);
    dot(Offset(size.width * 0.42, size.height * 0.26), p.red);
    if (kind == 2) {
      dot(Offset(size.width * 0.60, size.height * 0.50), p.blue);
      dot(Offset(size.width * 0.34, size.height * 0.80), p.blue);
    }
    if (kind == 3) {
      final centre = Offset(size.width * 0.5, size.height * 0.5);
      canvas.drawCircle(centre, 26, Paint()..color = p.yellow.withValues(alpha: 0.18));
      canvas.drawCircle(
        centre,
        26,
        Paint()
          ..color = p.yellow
          ..style = PaintingStyle.stroke
          ..strokeWidth = 2,
      );
    }
  }

  @override
  bool shouldRepaint(_PitchPainter old) => old.kind != kind;
}
