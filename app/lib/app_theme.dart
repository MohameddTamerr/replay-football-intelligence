import 'package:flutter/material.dart';

/// The two palettes the web UI B uses, carried over value for value so the
/// phone app and the website read as one product.
@immutable
class Palette {
  const Palette({
    required this.id,
    required this.isDark,
    required this.page,
    required this.panel,
    required this.card,
    required this.ink,
    required this.text,
    required this.muted,
    required this.dim,
    required this.line,
    required this.red,
    required this.yellow,
    required this.green,
    required this.blue,
    required this.pitch,
    required this.headingEm,
    required this.onAccent,
  });

  final String id;
  final bool isDark;
  final Color page;
  final Color panel;
  final Color card;
  final Color ink;
  final Color text;
  final Color muted;
  final Color dim;
  final Color line;
  final Color red;
  final Color yellow;
  final Color green;
  final Color blue;
  final Color pitch;
  final Color headingEm;
  final Color onAccent;

  Color tone(String? name) {
    switch (name) {
      case 'yellow':
        return yellow;
      case 'green':
        return green;
      case 'blue':
        return blue;
      case 'none':
        return dim;
      default:
        return red;
    }
  }

  static const Palette light = Palette(
    id: 'light',
    isDark: false,
    page: Color(0xFFFFFFFF),
    panel: Color(0xFFF4F6FB),
    card: Color(0xFFFFFFFF),
    ink: Color(0xFF0B1226),
    text: Color(0xFF1A2340),
    muted: Color(0xFF6B7690),
    dim: Color(0xFF9AA3B8),
    line: Color(0x1A0B1226),
    red: Color(0xFFE8112D),
    yellow: Color(0xFFFFD200),
    green: Color(0xFF00C46A),
    blue: Color(0xFF4C9BFF),
    pitch: Color(0xFF0D7743),
    headingEm: Color(0xFFD8A800),
    onAccent: Color(0xFF0B1226),
  );

  static const Palette dark = Palette(
    id: 'dark',
    isDark: true,
    page: Color(0xFF070C20),
    panel: Color(0xFF111B3E),
    card: Color(0xFF0E1637),
    ink: Color(0xFFFFFFFF),
    text: Color(0xFFE7ECF9),
    muted: Color(0xFF8B97B8),
    dim: Color(0xFF5C6A92),
    line: Color(0x17FFFFFF),
    red: Color(0xFFE8112D),
    yellow: Color(0xFFFFD200),
    green: Color(0xFF00C46A),
    blue: Color(0xFF4C9BFF),
    pitch: Color(0xFF0D7743),
    headingEm: Color(0xFFFFD200),
    onAccent: Color(0xFF0B1226),
  );
}

class ReplayStyle extends InheritedWidget {
  const ReplayStyle({
    super.key,
    required this.palette,
    required this.textScale,
    required this.togglePalette,
    required this.setPalette,
    required this.setScale,
    required super.child,
  });

  final Palette palette;
  final double textScale;
  final VoidCallback togglePalette;
  final ValueChanged<Palette> setPalette;
  final ValueChanged<double> setScale;

  static ReplayStyle of(BuildContext context) {
    final style = context.dependOnInheritedWidgetOfExactType<ReplayStyle>();
    assert(style != null, 'ReplayStyle missing above this widget');
    return style!;
  }

  static Palette paletteOf(BuildContext context) => of(context).palette;

  @override
  bool updateShouldNotify(ReplayStyle oldWidget) =>
      oldWidget.palette != palette || oldWidget.textScale != textScale;
}

/// Type ramp taken from the web stylesheet: heavy headings, small uppercase
/// labels with wide tracking, quiet body copy.
class RType {
  const RType._();

  static const String family = 'Inter';

  static TextStyle h1(Palette p) => TextStyle(
        fontFamily: family,
        fontSize: 29,
        height: 1.0,
        fontWeight: FontWeight.w900,
        letterSpacing: -0.6,
        color: p.ink,
      );

  static TextStyle pageTitle(Palette p) => TextStyle(
        fontFamily: family,
        fontSize: 24,
        height: 1.02,
        fontWeight: FontWeight.w900,
        letterSpacing: -0.5,
        color: p.ink,
      );

  static TextStyle eyebrow(Palette p) => TextStyle(
        fontFamily: family,
        fontSize: 11,
        fontWeight: FontWeight.w800,
        letterSpacing: 1.7,
        color: p.muted,
      );

  static TextStyle micro(Palette p) => TextStyle(
        fontFamily: family,
        fontSize: 9.5,
        fontWeight: FontWeight.w900,
        letterSpacing: 1.1,
        color: p.ink,
      );

  static TextStyle microMuted(Palette p) => TextStyle(
        fontFamily: family,
        fontSize: 9.5,
        fontWeight: FontWeight.w900,
        letterSpacing: 1.5,
        color: p.muted,
      );

  static TextStyle hero(Palette p, Color color) => TextStyle(
        fontFamily: family,
        fontSize: 56,
        height: 0.92,
        fontWeight: FontWeight.w900,
        letterSpacing: -2.2,
        color: color,
      );

  static TextStyle tileValue(Palette p) => TextStyle(
        fontFamily: family,
        fontSize: 20,
        height: 1.0,
        fontWeight: FontWeight.w900,
        color: p.ink,
      );

  static TextStyle tileLabel(Palette p) => TextStyle(
        fontFamily: family,
        fontSize: 8.5,
        fontWeight: FontWeight.w800,
        letterSpacing: 0.85,
        color: p.muted,
      );

  static TextStyle rowTitle(Palette p) => TextStyle(
        fontFamily: family,
        fontSize: 16.5,
        height: 1.1,
        fontWeight: FontWeight.w900,
        letterSpacing: -0.2,
        color: p.ink,
      );

  static TextStyle rowSub(Palette p) => TextStyle(
        fontFamily: family,
        fontSize: 11,
        height: 1.3,
        fontWeight: FontWeight.w400,
        color: p.muted,
      );

  static TextStyle tag(Palette p) => TextStyle(
        fontFamily: family,
        fontSize: 9,
        fontWeight: FontWeight.w900,
        letterSpacing: 1.1,
        color: Colors.white,
      );

  static TextStyle body(Palette p) => TextStyle(
        fontFamily: family,
        fontSize: 13,
        height: 1.45,
        color: p.text,
      );

  static TextStyle label(Palette p) => TextStyle(
        fontFamily: family,
        fontSize: 11.5,
        fontWeight: FontWeight.w800,
        letterSpacing: 0.9,
        color: p.muted,
      );
}
