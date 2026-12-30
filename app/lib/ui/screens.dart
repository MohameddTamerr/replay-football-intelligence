import 'package:flutter/material.dart';

import '../app_theme.dart';
import '../data/api.dart';
import '../data/content.dart';
import 'kit.dart';

class ScreenBody extends StatelessWidget {
  const ScreenBody({
    super.key,
    required this.spec,
    this.session,
    this.onSignOut,
  });

  final ScreenSpec spec;
  final Session? session;
  final Future<void> Function()? onSignOut;

  @override
  Widget build(BuildContext context) {
    final s = spec;
    if (s is HomeSpec) return _HomeScreen(spec: s);
    if (s is ClipsSpec) return _ClipsScreen(spec: s);
    if (s is ReportSpec) return _ReportScreen(spec: s);
    if (s is ProfileSpec) return _ProfileScreen(spec: s);
    if (s is RowsSpec) return _RowsScreen(spec: s);
    if (s is MoreSpec) return _MoreScreen(spec: s, session: session, onSignOut: onSignOut);
    if (s is SettingsSpec) return SettingsScreen(spec: s, session: session, onSignOut: onSignOut);
    return const SizedBox.shrink();
  }
}

EdgeInsets get _pagePadding => const EdgeInsets.fromLTRB(16, 20, 16, 28);

class _HomeScreen extends StatelessWidget {
  const _HomeScreen({required this.spec});
  final HomeSpec spec;

  @override
  Widget build(BuildContext context) {
    final p = ReplayStyle.paletteOf(context);
    return ListView(
      padding: _pagePadding,
      children: [
        Eyebrow(spec.eyebrow),
        const SizedBox(height: 8),
        PageHeading(title: spec.title, em: spec.em),
        const SizedBox(height: 18),
        HeroCard(
          value: spec.trendValue,
          label: spec.trendLabel,
          delta: spec.trendDelta,
          spark: spec.spark,
          sparkTone: spec.sparkTone,
        ),
        const SizedBox(height: 12),
        TileRow(tiles: [for (final c in spec.stats.take(3)) StatTile(value: c.value, label: c.label, tone: c.tone)]),
        if (spec.ribbon != null) SectionLabel(spec.ribbon!),
        for (final a in spec.actions) RowCard(title: a.value, sub: a.label, tone: a.tone),
        if (spec.today.isNotEmpty) ...[
          const SectionLabel('Today'),
          for (final t in spec.today) RowCard(title: t.value, sub: t.label, tone: t.tone),
        ],
        const SectionLabel('Live feed'),
        for (final f in spec.feed) RowCard(title: f.title, sub: f.sub, tag: f.tag, tone: f.tone),
        const SizedBox(height: 10),
        Row(
          children: [
            Text('RE:PLAY · ${spec.eyebrow.split('·').first.trim()}', style: RType.tileLabel(p)),
            const Spacer(),
            Text('SAMPLE DATA', style: RType.tileLabel(p)),
          ],
        ),
      ],
    );
  }
}

class _ClipsScreen extends StatelessWidget {
  const _ClipsScreen({required this.spec});
  final ClipsSpec spec;

  @override
  Widget build(BuildContext context) {
    final p = ReplayStyle.paletteOf(context);
    return ListView(
      padding: _pagePadding,
      children: [
        Eyebrow(spec.eyebrow),
        const SizedBox(height: 8),
        PageHeading(title: spec.title, em: spec.em),
        if (spec.subtitle != null) ...[
          const SizedBox(height: 8),
          Text(spec.subtitle!, style: RType.body(p).copyWith(color: p.muted)),
        ],
        const SizedBox(height: 16),
        for (final item in spec.items)
          Padding(
            padding: const EdgeInsets.only(bottom: 10),
            child: InkWell(
              onTap: () => Navigator.of(context).push(
                MaterialPageRoute<void>(builder: (_) => ClipDetailPage(item: item, eyebrow: spec.eyebrow, cta: spec.ctaLabel)),
              ),
              child: _ClipCard(item: item),
            ),
          ),
      ],
    );
  }
}

class _ClipCard extends StatelessWidget {
  const _ClipCard({required this.item});
  final ClipItem item;

  @override
  Widget build(BuildContext context) {
    final p = ReplayStyle.paletteOf(context);
    return ClipPath(
      clipper: const CutCornerClipper(size: 12, topRight: false, bottomRight: true),
      child: Container(
        decoration: BoxDecoration(color: p.card, border: Border.all(color: p.line)),
        child: Stack(
          children: [
            Positioned(left: 0, top: 0, bottom: 0, child: Container(width: 4, color: p.tone(item.tone))),
            Padding(
              padding: const EdgeInsets.fromLTRB(18, 14, 14, 14),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(item.name, style: RType.rowTitle(p), maxLines: 1, overflow: TextOverflow.ellipsis),
                        const SizedBox(height: 4),
                        Text(item.meta, style: RType.rowSub(p), maxLines: 2),
                        const SizedBox(height: 10),
                        ClipPath(
                          clipper: const SlantClipper(cut: 7),
                          child: Container(
                            color: p.tone(item.tone),
                            padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 5),
                            child: Text(
                              item.badge.toUpperCase(),
                              style: RType.tag(p).copyWith(
                                color: (item.tone == 'yellow' || item.tone == 'green') ? p.onAccent : Colors.white,
                              ),
                            ),
                          ),
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(width: 10),
                  Column(
                    crossAxisAlignment: CrossAxisAlignment.end,
                    children: [
                      Text(item.metric, style: RType.rowTitle(p).copyWith(color: p.tone(item.tone))),
                      const SizedBox(height: 10),
                      SizedBox(
                        width: 74,
                        child: ClipRRect(
                          borderRadius: BorderRadius.zero,
                          child: LinearProgressIndicator(
                            value: (item.pct / 100).clamp(0.0, 1.0),
                            minHeight: 5,
                            backgroundColor: p.line,
                            valueColor: AlwaysStoppedAnimation<Color>(p.tone(item.tone)),
                          ),
                        ),
                      ),
                    ],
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

class ClipDetailPage extends StatelessWidget {
  const ClipDetailPage({super.key, required this.item, required this.eyebrow, required this.cta});
  final ClipItem item;
  final String eyebrow;
  final String cta;

  @override
  Widget build(BuildContext context) {
    final p = ReplayStyle.paletteOf(context);
    return Scaffold(
      backgroundColor: p.panel,
      appBar: AppBar(
        backgroundColor: p.page,
        elevation: 0,
        iconTheme: IconThemeData(color: p.ink),
        title: Text(item.name.toUpperCase(), style: RType.rowTitle(p)),
      ),
      body: ListView(
        padding: _pagePadding,
        children: [
          Eyebrow(eyebrow),
          const SizedBox(height: 12),
          Align(alignment: Alignment.centerLeft, child: TagPill(item.badge, tone: item.tone)),
          const SizedBox(height: 12),
          PageHeading(title: item.lede, style: RType.pageTitle(p)),
          const SizedBox(height: 10),
          Text(item.note, style: RType.body(p)),
          const SectionLabel('Last 30 days'),
          SizedBox(
            height: 120,
            child: Row(
              crossAxisAlignment: CrossAxisAlignment.end,
              children: [
                for (final b in item.bars)
                  Expanded(
                    child: Padding(
                      padding: const EdgeInsets.only(right: 4),
                      child: Container(
                        height: 120 * (b / 100),
                        color: p.tone(item.tone).withValues(alpha: 0.85),
                      ),
                    ),
                  ),
              ],
            ),
          ),
          const SizedBox(height: 28),
          ReplayButton(label: cta, onPressed: () {}),
        ],
      ),
    );
  }
}

class _ReportScreen extends StatelessWidget {
  const _ReportScreen({required this.spec});
  final ReportSpec spec;

  @override
  Widget build(BuildContext context) {
    final p = ReplayStyle.paletteOf(context);
    final maxH = spec.buckets.fold<int>(1, (m, b) => b.height > m ? b.height : m);
    return ListView(
      padding: _pagePadding,
      children: [
        Eyebrow(spec.eyebrow),
        const SizedBox(height: 8),
        PageHeading(title: spec.title, em: spec.em),
        const SizedBox(height: 18),
        ClipPath(
          clipper: const CutCornerClipper(size: 16),
          child: Container(
            padding: const EdgeInsets.all(18),
            decoration: BoxDecoration(color: p.card, border: Border.all(color: p.line)),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                TagPill(spec.heroTag, tone: spec.heroTone.isEmpty ? 'red' : spec.heroTone),
                const SizedBox(height: 12),
                Text(
                  spec.heroValue,
                  style: RType.hero(p, spec.heroTone == 'green' ? p.green : p.red),
                ),
                const SizedBox(height: 10),
                Text(spec.heroTitle, style: RType.rowTitle(p)),
                const SizedBox(height: 6),
                Text(spec.heroNote, style: RType.rowSub(p).copyWith(fontSize: 12)),
                const SizedBox(height: 22),
                Text(spec.chartTitle, style: RType.microMuted(p)),
                const SizedBox(height: 12),
                SizedBox(
                  height: 96,
                  child: Row(
                    crossAxisAlignment: CrossAxisAlignment.end,
                    children: [
                      for (final b in spec.buckets)
                        Expanded(
                          child: Padding(
                            padding: const EdgeInsets.only(right: 6),
                            child: Column(
                              mainAxisAlignment: MainAxisAlignment.end,
                              children: [
                                Container(
                                  height: 78 * (b.height / maxH),
                                  color: b.hot ? p.yellow : p.dim.withValues(alpha: 0.45),
                                ),
                                const SizedBox(height: 6),
                                Text(b.label, style: RType.tileLabel(p)),
                              ],
                            ),
                          ),
                        ),
                    ],
                  ),
                ),
              ],
            ),
          ),
        ),
        const SectionLabel('Findings'),
        for (final f in spec.findings)
          Padding(
            padding: const EdgeInsets.only(bottom: 10),
            child: Container(
              decoration: BoxDecoration(color: p.card, border: Border.all(color: p.line)),
              padding: const EdgeInsets.fromLTRB(14, 14, 14, 14),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(f.num, style: RType.microMuted(p).copyWith(color: p.tone(f.tone))),
                  const SizedBox(width: 14),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(f.title, style: RType.rowTitle(p).copyWith(fontSize: 14.5)),
                        const SizedBox(height: 3),
                        Text(f.sub, style: RType.rowSub(p)),
                      ],
                    ),
                  ),
                  const SizedBox(width: 8),
                  Text(f.value, style: RType.rowTitle(p).copyWith(fontSize: 14, color: p.tone(f.tone))),
                ],
              ),
            ),
          ),
        for (final panel in spec.panels) ...[
          SectionLabel(panel.title),
          Container(
            decoration: BoxDecoration(color: p.card, border: Border.all(color: p.line)),
            padding: const EdgeInsets.all(14),
            child: Column(
              children: [
                for (final bar in panel.bars)
                  Padding(
                    padding: const EdgeInsets.only(bottom: 8),
                    child: Row(
                      children: [
                        SizedBox(width: 62, child: Text(bar.label, style: RType.tileLabel(p))),
                        Expanded(
                          child: Align(
                            alignment: Alignment.centerLeft,
                            child: FractionallySizedBox(
                              widthFactor: (bar.width / 200).clamp(0.05, 1.0),
                              child: Container(height: 8, color: p.tone(bar.tone)),
                            ),
                          ),
                        ),
                        const SizedBox(width: 8),
                        SizedBox(
                          width: 26,
                          child: Text(bar.value, textAlign: TextAlign.right, style: RType.tileLabel(p)),
                        ),
                      ],
                    ),
                  ),
              ],
            ),
          ),
        ],
      ],
    );
  }
}

class _ProfileScreen extends StatelessWidget {
  const _ProfileScreen({required this.spec});
  final ProfileSpec spec;

  @override
  Widget build(BuildContext context) {
    final p = ReplayStyle.paletteOf(context);
    return ListView(
      padding: _pagePadding,
      children: [
        Eyebrow(spec.eyebrow),
        const SizedBox(height: 8),
        PageHeading(title: spec.title, em: spec.em),
        const SizedBox(height: 18),
        Row(
          children: [
            Container(
              width: 54,
              height: 54,
              decoration: BoxDecoration(shape: BoxShape.circle, border: Border.all(color: p.yellow, width: 2)),
              alignment: Alignment.center,
              child: Text(spec.avatar, style: RType.rowTitle(p)),
            ),
            const SizedBox(width: 14),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(spec.name, style: RType.rowTitle(p)),
                  const SizedBox(height: 4),
                  Text(spec.roleLine, style: RType.rowSub(p)),
                ],
              ),
            ),
          ],
        ),
        const SizedBox(height: 18),
        for (var i = 0; i < spec.cards.length; i += 2)
          Padding(
            padding: const EdgeInsets.only(bottom: 8),
            child: Row(
              children: [
                Expanded(child: _ProfileCard(card: spec.cards[i])),
                const SizedBox(width: 8),
                Expanded(
                  child: i + 1 < spec.cards.length ? _ProfileCard(card: spec.cards[i + 1]) : const SizedBox.shrink(),
                ),
              ],
            ),
          ),
      ],
    );
  }
}

class _ProfileCard extends StatelessWidget {
  const _ProfileCard({required this.card});
  final CardSpec card;

  @override
  Widget build(BuildContext context) {
    final p = ReplayStyle.paletteOf(context);
    return Container(
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(color: p.card, border: Border.all(color: p.line)),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(card.num, style: RType.tileLabel(p).copyWith(color: p.yellow)),
          const SizedBox(height: 8),
          Text(card.label, style: RType.tileLabel(p)),
          const SizedBox(height: 6),
          Text(card.value, style: RType.rowTitle(p).copyWith(fontSize: 15)),
          const SizedBox(height: 4),
          Text(card.sub, style: RType.rowSub(p).copyWith(fontSize: 10.5)),
        ],
      ),
    );
  }
}

class _RowsScreen extends StatelessWidget {
  const _RowsScreen({required this.spec});
  final RowsSpec spec;

  @override
  Widget build(BuildContext context) {
    final p = ReplayStyle.paletteOf(context);
    return ListView(
      padding: _pagePadding,
      children: [
        Eyebrow(spec.eyebrow),
        const SizedBox(height: 8),
        PageHeading(title: spec.title, em: spec.em),
        const SizedBox(height: 18),
        ClipPath(
          clipper: const CutCornerClipper(size: 16),
          child: Container(
            padding: const EdgeInsets.all(18),
            decoration: BoxDecoration(color: p.card, border: Border.all(color: p.line)),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                TagPill(spec.heroTag, tone: 'red'),
                const SizedBox(height: 12),
                Text(spec.heroValue, style: RType.hero(p, p.red).copyWith(fontSize: 44)),
                const SizedBox(height: 8),
                Text(spec.heroTitle, style: RType.rowTitle(p).copyWith(fontSize: 15)),
                const SizedBox(height: 6),
                Text(spec.heroNote, style: RType.rowSub(p).copyWith(fontSize: 12)),
                const SizedBox(height: 16),
                ReplayButton(label: spec.ctaLabel, onPressed: () {}),
              ],
            ),
          ),
        ),
        const SectionLabel('All'),
        for (final row in spec.rows)
          Padding(
            padding: const EdgeInsets.only(bottom: 10),
            child: Container(
              decoration: BoxDecoration(color: p.card, border: Border.all(color: p.line)),
              padding: const EdgeInsets.fromLTRB(12, 12, 12, 12),
              child: Row(
                children: [
                  Container(
                    width: 34,
                    height: 34,
                    alignment: Alignment.center,
                    color: p.tone(row.tone).withValues(alpha: 0.16),
                    child: Text(
                      row.left,
                      style: RType.tileLabel(p).copyWith(color: p.tone(row.tone), fontSize: 9),
                    ),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(row.title, style: RType.rowTitle(p).copyWith(fontSize: 14), maxLines: 1, overflow: TextOverflow.ellipsis),
                        const SizedBox(height: 3),
                        Text(row.sub, style: RType.rowSub(p), maxLines: 1, overflow: TextOverflow.ellipsis),
                      ],
                    ),
                  ),
                  const SizedBox(width: 8),
                  Text(row.right, style: RType.tileLabel(p).copyWith(color: p.tone(row.tone))),
                ],
              ),
            ),
          ),
      ],
    );
  }
}

class _MoreScreen extends StatelessWidget {
  const _MoreScreen({required this.spec, this.session, this.onSignOut});
  final MoreSpec spec;
  final Session? session;
  final Future<void> Function()? onSignOut;

  @override
  Widget build(BuildContext context) {
    final p = ReplayStyle.paletteOf(context);
    return ListView(
      padding: _pagePadding,
      children: [
        Eyebrow(spec.eyebrow),
        const SizedBox(height: 8),
        PageHeading(title: spec.title, em: null),
        const SizedBox(height: 18),
        Row(
          children: [
            Container(
              width: 50,
              height: 50,
              decoration: BoxDecoration(shape: BoxShape.circle, border: Border.all(color: p.yellow, width: 2)),
              alignment: Alignment.center,
              child: Text(
                session?.profile.initials ?? spec.avatar,
                style: RType.rowTitle(p).copyWith(fontSize: 14),
              ),
            ),
            const SizedBox(width: 14),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(session?.profile.name.toUpperCase() ?? spec.name, style: RType.rowTitle(p)),
                  const SizedBox(height: 3),
                  Text(session?.profile.email ?? spec.sub, style: RType.rowSub(p)),
                ],
              ),
            ),
          ],
        ),
        const SizedBox(height: 18),
        for (final tile in spec.tiles)
          Padding(
            padding: const EdgeInsets.only(bottom: 10),
            child: InkWell(
              onTap: tile.route == 'settings'
                  ? () => Navigator.of(context).push(
                        MaterialPageRoute<void>(
                          builder: (_) => Scaffold(
                            backgroundColor: p.panel,
                            appBar: AppBar(
                              backgroundColor: p.page,
                              elevation: 0,
                              iconTheme: IconThemeData(color: p.ink),
                            ),
                            body: SettingsScreen(
                              spec: SettingsSpec(eyebrow: spec.eyebrow, title: 'Settings'),
                              session: session,
                              onSignOut: onSignOut,
                              embedded: true,
                            ),
                          ),
                        ),
                      )
                  : null,
              child: Container(
                decoration: BoxDecoration(color: p.card, border: Border.all(color: p.line)),
                padding: const EdgeInsets.fromLTRB(16, 14, 16, 14),
                child: Row(
                  children: [
                    Text(tile.tag, style: RType.tileLabel(p).copyWith(color: p.yellow)),
                    const SizedBox(width: 14),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(tile.label, style: RType.rowTitle(p).copyWith(fontSize: 14)),
                          const SizedBox(height: 3),
                          Text(tile.sub, style: RType.rowSub(p)),
                        ],
                      ),
                    ),
                    Icon(Icons.chevron_right, size: 18, color: p.dim),
                  ],
                ),
              ),
            ),
          ),
      ],
    );
  }
}

class SettingsScreen extends StatefulWidget {
  const SettingsScreen({super.key, required this.spec, this.session, this.onSignOut, this.embedded = false});
  final SettingsSpec spec;
  final Session? session;
  final Future<void> Function()? onSignOut;
  final bool embedded;

  @override
  State<SettingsScreen> createState() => _SettingsScreenState();
}

class _SettingsScreenState extends State<SettingsScreen> {
  final TextEditingController _password = TextEditingController();
  String? _note;
  bool _busy = false;

  @override
  void dispose() {
    _password.dispose();
    super.dispose();
  }

  Future<void> _changePassword() async {
    final session = widget.session;
    if (session == null) {
      setState(() => _note = 'Sign in to change the password.');
      return;
    }
    if (_password.text.length < 6) {
      setState(() => _note = 'Use 6 characters or more.');
      return;
    }
    setState(() {
      _busy = true;
      _note = null;
    });
    try {
      await ReplayApi().changePassword(session, _password.text);
      setState(() {
        _busy = false;
        _note = 'Password updated.';
        _password.clear();
      });
    } catch (error) {
      setState(() {
        _busy = false;
        _note = error.toString();
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    final style = ReplayStyle.of(context);
    final p = style.palette;
    final session = widget.session;
    final body = ListView(
      padding: _pagePadding,
      children: [
        Eyebrow(widget.spec.eyebrow),
        const SizedBox(height: 8),
        PageHeading(title: widget.spec.title, em: null),
        const SectionLabel('Appearance'),
        _SettingRow(
          title: 'Palette',
          note: 'Dark is the RE:PLAY default on the phone',
          child: Row(
            children: [
              _Choice(label: 'Dark', selected: p.isDark, onTap: () => style.setPalette(Palette.dark)),
              const SizedBox(width: 8),
              _Choice(label: 'Light', selected: !p.isDark, onTap: () => style.setPalette(Palette.light)),
            ],
          ),
        ),
        const SectionLabel('Text size'),
        _SettingRow(
          title: 'Scale',
          note: 'Applies to every screen',
          child: Row(
            children: [
              _Choice(label: 'Small', selected: style.textScale < 0.95, onTap: () => style.setScale(0.9)),
              const SizedBox(width: 8),
              _Choice(label: 'Default', selected: style.textScale >= 0.95 && style.textScale < 1.1, onTap: () => style.setScale(1.0)),
              const SizedBox(width: 8),
              _Choice(label: 'Large', selected: style.textScale >= 1.1, onTap: () => style.setScale(1.15)),
            ],
          ),
        ),
        const SectionLabel('Account'),
        _SettingRow(
          title: session?.profile.email ?? 'Demo preview',
          note: session == null ? 'No account signed in' : 'Role: ${session.profile.role}',
          child: ReplayButton(
            label: 'Sign out',
            height: 40,
            onPressed: () async {
              if (widget.onSignOut != null) await widget.onSignOut!();
            },
          ),
        ),
        if (session != null) ...[
          const SizedBox(height: 12),
          ReplayField(label: 'New password', controller: _password, obscure: true),
          const SizedBox(height: 10),
          ReplayButton(label: 'Update password', busy: _busy, onPressed: _changePassword),
          if (_note != null) ...[
            const SizedBox(height: 10),
            Text(_note!, style: RType.rowSub(p).copyWith(color: p.red)),
          ],
        ],
      ],
    );
    if (widget.embedded) return body;
    return Scaffold(
      backgroundColor: p.panel,
      appBar: AppBar(
        backgroundColor: p.page,
        elevation: 0,
        iconTheme: IconThemeData(color: p.ink),
        title: Text(widget.spec.title, style: RType.rowTitle(p)),
      ),
      body: body,
    );
  }
}

class _SettingRow extends StatelessWidget {
  const _SettingRow({required this.title, required this.note, required this.child});
  final String title;
  final String note;
  final Widget child;

  @override
  Widget build(BuildContext context) {
    final p = ReplayStyle.paletteOf(context);
    return Container(
      margin: const EdgeInsets.only(bottom: 10),
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(color: p.card, border: Border.all(color: p.line)),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(title, style: RType.rowTitle(p).copyWith(fontSize: 14)),
          const SizedBox(height: 3),
          Text(note, style: RType.rowSub(p)),
          const SizedBox(height: 10),
          child,
        ],
      ),
    );
  }
}

class _Choice extends StatelessWidget {
  const _Choice({required this.label, required this.selected, required this.onTap});
  final String label;
  final bool selected;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final p = ReplayStyle.paletteOf(context);
    return GestureDetector(
      onTap: onTap,
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 9),
        color: selected ? p.yellow : Colors.transparent,
        child: Text(
          label.toUpperCase(),
          style: RType.tileLabel(p).copyWith(color: selected ? p.onAccent : p.muted, fontSize: 10),
        ),
      ),
    );
  }
}
