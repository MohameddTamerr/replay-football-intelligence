import 'package:flutter/material.dart';

import '../app_theme.dart';

/// A card whose top-right or bottom-right corner is sliced, the way every card
/// on the web build is cut.
class CutCornerClipper extends CustomClipper<Path> {
  const CutCornerClipper({this.size = 14, this.topRight = true, this.bottomRight = false});

  final double size;
  final bool topRight;
  final bool bottomRight;

  @override
  Path getClip(Size s) {
    final path = Path()..moveTo(0, 0);
    if (topRight) {
      path.lineTo(s.width - size, 0);
      path.lineTo(s.width, size);
    } else {
      path.lineTo(s.width, 0);
    }
    if (bottomRight) {
      path.lineTo(s.width, s.height - size);
      path.lineTo(s.width - size, s.height);
    } else {
      path.lineTo(s.width, s.height);
    }
    path.lineTo(0, s.height);
    path.close();
    return path;
  }

  @override
  bool shouldReclip(CutCornerClipper old) =>
      old.size != size || old.topRight != topRight || old.bottomRight != bottomRight;
}

class SlantClipper extends CustomClipper<Path> {
  const SlantClipper({this.cut = 8});
  final double cut;

  @override
  Path getClip(Size s) => Path()
    ..moveTo(0, 0)
    ..lineTo(s.width, 0)
    ..lineTo(s.width - cut, s.height)
    ..lineTo(0, s.height)
    ..close();

  @override
  bool shouldReclip(SlantClipper old) => old.cut != cut;
}

class ReplayHeader extends StatelessWidget {
  const ReplayHeader({super.key, this.initials, this.onAvatar});

  final String? initials;
  final VoidCallback? onAvatar;

  @override
  Widget build(BuildContext context) {
    final p = ReplayStyle.paletteOf(context);
    return Container(
      height: 58,
      color: p.page,
      padding: const EdgeInsets.only(left: 16, right: 12),
      child: Row(
        children: [
          Image.asset(
            p.isDark ? 'assets/img/replay-wordmark-white.png' : 'assets/img/logo-light.png',
            height: 28,
            width: 112,
            fit: BoxFit.contain,
            alignment: Alignment.centerLeft,
          ),
          const Spacer(),
          GestureDetector(
            onTap: onAvatar,
            child: Row(
              children: [
                Container(
                  width: 34,
                  height: 34,
                  decoration: BoxDecoration(
                    shape: BoxShape.circle,
                    gradient: LinearGradient(
                      begin: Alignment.topLeft,
                      end: Alignment.bottomRight,
                      colors: p.isDark
                          ? const [Color(0xFF24325F), Color(0xFF111B3E)]
                          : const [Color(0xFFE9EEF9), Color(0xFFDCE4F3)],
                    ),
                    border: Border.all(color: p.line),
                  ),
                  alignment: Alignment.center,
                  child: Icon(Icons.person_rounded, size: 19, color: p.isDark ? p.text : p.muted),
                ),
                const SizedBox(width: 6),
                Icon(Icons.keyboard_arrow_down_rounded, size: 18, color: p.dim),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

class Eyebrow extends StatelessWidget {
  const Eyebrow(this.text, {super.key, this.tone});
  final String text;
  final String? tone;

  @override
  Widget build(BuildContext context) {
    final p = ReplayStyle.paletteOf(context);
    return Row(
      children: [
        ClipPath(
          clipper: const CutCornerClipper(size: 3, topRight: false),
          child: Container(width: 9, height: 9, color: p.tone(tone ?? 'green')),
        ),
        const SizedBox(width: 8),
        Expanded(child: Text(text.toUpperCase(), style: RType.eyebrow(p), maxLines: 1, overflow: TextOverflow.ellipsis)),
      ],
    );
  }
}

class PageHeading extends StatelessWidget {
  const PageHeading({super.key, required this.title, this.em, this.style});
  final String title;
  final String? em;
  final TextStyle? style;

  @override
  Widget build(BuildContext context) {
    final p = ReplayStyle.paletteOf(context);
    final base = style ?? RType.h1(p);
    return Text.rich(
      TextSpan(
        text: title.toUpperCase(),
        children: [
          if (em != null && em!.isNotEmpty)
            TextSpan(text: ' ${em!.toUpperCase()}', style: base.copyWith(color: p.headingEm)),
        ],
      ),
      style: base,
    );
  }
}

class TagPill extends StatelessWidget {
  const TagPill(this.text, {super.key, this.tone});
  final String text;
  final String? tone;

  @override
  Widget build(BuildContext context) {
    final p = ReplayStyle.paletteOf(context);
    final color = p.tone(tone);
    final onColor = (tone == 'yellow' || tone == 'green') ? p.onAccent : Colors.white;
    return ClipPath(
      clipper: const SlantClipper(cut: 8),
      child: Container(
        color: color,
        padding: const EdgeInsets.symmetric(horizontal: 11, vertical: 6),
        child: Text(text.toUpperCase(), style: RType.tag(p).copyWith(color: onColor)),
      ),
    );
  }
}

class SparkBars extends StatelessWidget {
  const SparkBars({super.key, required this.heights, this.color, this.barWidth = 3, this.gap = 3, this.height = 70});
  final List<int> heights;
  final Color? color;
  final double barWidth;
  final double gap;
  final double height;

  @override
  Widget build(BuildContext context) {
    final p = ReplayStyle.paletteOf(context);
    return SizedBox(
      height: height,
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.end,
        mainAxisSize: MainAxisSize.min,
        children: [
          for (final h in heights)
            Padding(
              padding: EdgeInsets.only(right: gap),
              child: Container(
                width: barWidth,
                height: height * (h / 100),
                color: (color ?? p.red).withValues(alpha: 0.85),
              ),
            ),
        ],
      ),
    );
  }
}

/// The big number card: red figure, label, delta and a sparkline on the right.
class HeroCard extends StatelessWidget {
  const HeroCard({
    super.key,
    required this.value,
    required this.label,
    this.delta,
    this.pill = 'LIVE',
    this.pillTone = 'red',
    this.spark = const [42, 58, 36, 64, 48, 72, 54, 66, 44, 60, 38, 56, 70, 50, 62, 46, 68, 52, 58, 40, 64, 48],
    this.sparkTone,
    this.accentTone = 'red',
    this.valueColor,
  });

  final String value;
  final String label;
  final String? delta;
  final String pill;
  final String pillTone;
  final List<int> spark;
  final String? sparkTone;
  final String accentTone;
  final Color? valueColor;

  @override
  Widget build(BuildContext context) {
    final p = ReplayStyle.paletteOf(context);
    final accent = p.tone(accentTone);
    return ClipPath(
      clipper: const CutCornerClipper(size: 16, topRight: true),
      child: Container(
        height: 122,
        decoration: BoxDecoration(color: p.card, border: Border.all(color: p.line)),
        child: Stack(
          children: [
            Positioned(left: 0, top: 0, child: Container(width: 22, height: 7, color: accent)),
            Positioned(
              left: 18,
              top: 18,
              right: 110,
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    value,
                    maxLines: 1,
                    style: RType.hero(p, valueColor ?? accent),
                  ),
                  const SizedBox(height: 8),
                  Text(label.toUpperCase(), style: RType.micro(p), maxLines: 2),
                  if (delta != null) ...[
                    const SizedBox(height: 4),
                    Text(
                      delta!.toUpperCase(),
                      style: TextStyle(
                        fontFamily: RType.family,
                        fontSize: 9,
                        fontWeight: FontWeight.w900,
                        letterSpacing: 1.0,
                        color: accent,
                      ),
                    ),
                  ],
                ],
              ),
            ),
            Positioned(
              right: 16,
              top: 14,
              child: Container(
                padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
                color: p.red.withValues(alpha: 0.10),
                child: Text(
                  pill.toUpperCase(),
                  style: TextStyle(fontFamily: RType.family, fontSize: 9, fontWeight: FontWeight.w900, letterSpacing: 1.3, color: p.red),
                ),
              ),
            ),
            Positioned(
              right: 16,
              bottom: 14,
              child: SparkBars(heights: spark, height: 66, color: p.tone(sparkTone ?? 'red')),
            ),
          ],
        ),
      ),
    );
  }
}

class StatTile extends StatelessWidget {
  const StatTile({super.key, required this.value, required this.label, this.tone = 'yellow'});
  final String value;
  final String label;
  final String tone;

  @override
  Widget build(BuildContext context) {
    final p = ReplayStyle.paletteOf(context);
    return Expanded(
      child: Container(
        height: 64,
        decoration: BoxDecoration(color: p.card, border: Border.all(color: p.line)),
        child: Stack(
          children: [
            Positioned(left: 0, top: 0, bottom: 0, child: Container(width: 4, color: p.tone(tone))),
            Padding(
              padding: const EdgeInsets.only(left: 12, top: 11, right: 6),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(value, style: RType.tileValue(p), maxLines: 1),
                  const SizedBox(height: 4),
                  Text(label.toUpperCase(), style: RType.tileLabel(p), maxLines: 2),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class TileRow extends StatelessWidget {
  const TileRow({super.key, required this.tiles});
  final List<StatTile> tiles;

  @override
  Widget build(BuildContext context) {
    return Row(
      children: [
        for (var i = 0; i < tiles.length; i++) ...[
          if (i > 0) const SizedBox(width: 8),
          tiles[i],
        ],
      ],
    );
  }
}

class SectionLabel extends StatelessWidget {
  const SectionLabel(this.text, {super.key});
  final String text;

  @override
  Widget build(BuildContext context) {
    final p = ReplayStyle.paletteOf(context);
    Widget slash(Color c) => Transform(
          transform: Matrix4.skewX(-0.32),
          child: Container(width: 2, height: 12, color: c),
        );
    return Padding(
      padding: const EdgeInsets.only(top: 20, bottom: 10),
      child: Row(
        children: [
          Expanded(
            child: Text(
              text.toUpperCase(),
              style: RType.microMuted(p),
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
            ),
          ),
          const SizedBox(width: 10),
          Row(
            children: [
              slash(p.yellow),
              const SizedBox(width: 3),
              slash(p.green),
              const SizedBox(width: 3),
              slash(p.red),
            ],
          ),
        ],
      ),
    );
  }
}

class RowCard extends StatelessWidget {
  const RowCard({
    super.key,
    required this.title,
    required this.sub,
    this.tag,
    this.tone,
    this.onTap,
    this.height = 80,
  });

  final String title;
  final String sub;
  final String? tag;
  final String? tone;
  final VoidCallback? onTap;
  final double height;

  @override
  Widget build(BuildContext context) {
    final p = ReplayStyle.paletteOf(context);
    final card = ClipPath(
      clipper: const CutCornerClipper(size: 12, topRight: false, bottomRight: true),
      child: Container(
        height: height,
        decoration: BoxDecoration(color: p.card, border: Border.all(color: p.line)),
        child: Stack(
          children: [
            Positioned(left: 0, top: 0, bottom: 0, child: Container(width: 4, color: p.tone(tone))),
            Padding(
              padding: const EdgeInsets.only(left: 18, top: 15, right: 86),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(title, style: RType.rowTitle(p), maxLines: 1, overflow: TextOverflow.ellipsis),
                  const SizedBox(height: 3),
                  Text(sub, style: RType.rowSub(p), maxLines: 2, overflow: TextOverflow.ellipsis),
                ],
              ),
            ),
            if (tag != null && tag!.isNotEmpty)
              Positioned(
                right: 14,
                top: 0,
                bottom: 0,
                child: Center(child: TagPill(tag!, tone: tone)),
              ),
          ],
        ),
      ),
    );
    if (onTap == null) return Padding(padding: const EdgeInsets.only(bottom: 10), child: card);
    return Padding(
      padding: const EdgeInsets.only(bottom: 10),
      child: InkWell(onTap: onTap, child: card),
    );
  }
}

class ReplayButton extends StatelessWidget {
  const ReplayButton({super.key, required this.label, this.onPressed, this.busy = false, this.height = 46, this.color});
  final String label;
  final VoidCallback? onPressed;
  final bool busy;
  final double height;
  final Color? color;

  @override
  Widget build(BuildContext context) {
    final p = ReplayStyle.paletteOf(context);
    final bg = color ?? p.yellow;
    return Opacity(
      opacity: onPressed == null || busy ? 0.55 : 1,
      child: GestureDetector(
        onTap: busy ? null : onPressed,
        child: ClipPath(
          clipper: const CutCornerClipper(size: 12, topRight: false, bottomRight: true),
          child: Container(
            height: height,
            color: bg,
            alignment: Alignment.center,
            child: busy
                ? SizedBox(
                    width: 18,
                    height: 18,
                    child: CircularProgressIndicator(strokeWidth: 2, color: p.onAccent),
                  )
                : Text(
                    label.toUpperCase(),
                    style: TextStyle(
                      fontFamily: RType.family,
                      fontSize: 12.5,
                      fontWeight: FontWeight.w900,
                      letterSpacing: 1.6,
                      color: p.onAccent,
                    ),
                  ),
          ),
        ),
      ),
    );
  }
}

class ReplayField extends StatelessWidget {
  const ReplayField({
    super.key,
    required this.label,
    required this.controller,
    this.obscure = false,
    this.keyboard = TextInputType.text,
    this.onSubmitted,
    this.enabled = true,
    this.autofill,
  });

  final String label;
  final TextEditingController controller;
  final bool obscure;
  final TextInputType keyboard;
  final ValueChanged<String>? onSubmitted;
  final bool enabled;
  final List<String>? autofill;

  @override
  Widget build(BuildContext context) {
    final p = ReplayStyle.paletteOf(context);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(
          label.toUpperCase(),
          style: TextStyle(fontFamily: RType.family, fontSize: 11, fontWeight: FontWeight.w800, letterSpacing: 1.0, color: p.muted),
        ),
        const SizedBox(height: 6),
        SizedBox(
          height: 44,
          child: TextField(
            controller: controller,
            obscureText: obscure,
            keyboardType: keyboard,
            enabled: enabled,
            autofillHints: autofill,
            onSubmitted: onSubmitted,
            style: TextStyle(fontFamily: RType.family, fontSize: 14, color: p.ink),
            cursorColor: p.yellow,
            decoration: InputDecoration(
              isDense: true,
              filled: true,
              fillColor: p.card,
              contentPadding: const EdgeInsets.symmetric(horizontal: 12, vertical: 13),
              enabledBorder: OutlineInputBorder(borderRadius: BorderRadius.zero, borderSide: BorderSide(color: p.line)),
              focusedBorder: OutlineInputBorder(borderRadius: BorderRadius.zero, borderSide: BorderSide(color: p.yellow, width: 1.4)),
              disabledBorder: OutlineInputBorder(borderRadius: BorderRadius.zero, borderSide: BorderSide(color: p.line)),
            ),
          ),
        ),
      ],
    );
  }
}

class BottomTabs extends StatelessWidget {
  const BottomTabs({super.key, required this.labels, required this.ids, required this.index, required this.onTap});
  final List<String> labels;
  final List<String> ids;
  final int index;
  final ValueChanged<int> onTap;

  static IconData iconFor(String id) {
    switch (id) {
      case 'home':
        return Icons.home_outlined;
      case 'clips':
        return Icons.play_circle_outline;
      case 'progress':
        return Icons.insights_outlined;
      case 'me':
        return Icons.person_outline;
      case 'teams':
        return Icons.groups_outlined;
      case 'players':
        return Icons.groups_2_outlined;
      case 'train':
        return Icons.fitness_center_outlined;
      case 'matches':
        return Icons.sports_soccer_outlined;
      case 'analysis':
        return Icons.bar_chart_rounded;
      case 'chat':
        return Icons.chat_bubble_outline;
      case 'reports':
        return Icons.assignment_outlined;
      case 'inbox':
        return Icons.inbox_outlined;
      case 'jobs':
        return Icons.layers_outlined;
      case 'devices':
        return Icons.devices_other_outlined;
      case 'pulse':
        return Icons.monitor_heart_outlined;
      default:
        return Icons.more_horiz;
    }
  }

  @override
  Widget build(BuildContext context) {
    final p = ReplayStyle.paletteOf(context);
    final active = p.isDark ? p.yellow : p.headingEm;
    return Container(
      decoration: BoxDecoration(color: p.page, border: Border(top: BorderSide(color: p.line))),
      padding: const EdgeInsets.only(top: 6, bottom: 6),
      child: Row(
        children: [
          for (var i = 0; i < labels.length; i++)
            Expanded(
              child: GestureDetector(
                behavior: HitTestBehavior.opaque,
                onTap: () => onTap(i),
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    AnimatedContainer(
                      duration: const Duration(milliseconds: 180),
                      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 5),
                      decoration: BoxDecoration(
                        color: i == index ? active.withValues(alpha: 0.16) : Colors.transparent,
                        borderRadius: BorderRadius.circular(14),
                      ),
                      child: Icon(
                        iconFor(i < ids.length ? ids[i] : labels[i]),
                        size: 21,
                        color: i == index ? active : p.muted,
                      ),
                    ),
                    const SizedBox(height: 3),
                    Text(
                      labels[i].toUpperCase(),
                      style: TextStyle(
                        fontFamily: RType.family,
                        fontSize: 8.5,
                        fontWeight: FontWeight.w800,
                        letterSpacing: 0.5,
                        color: i == index ? p.ink : p.muted,
                      ),
                    ),
                  ],
                ),
              ),
            ),
        ],
      ),
    );
  }
}
