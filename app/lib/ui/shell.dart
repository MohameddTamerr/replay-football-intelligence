import 'package:flutter/material.dart';

import '../app_theme.dart';
import '../data/api.dart';
import '../data/content.dart';
import 'kit.dart';
import 'screens.dart';

class RoleShell extends StatefulWidget {
  const RoleShell({super.key, this.session, required this.onSignOut, this.previewRole});
  final Session? session;
  final Future<void> Function() onSignOut;
  final String? previewRole;

  @override
  State<RoleShell> createState() => _RoleShellState();
}

class _RoleShellState extends State<RoleShell> {
  int _index = 0;

  @override
  Widget build(BuildContext context) {
    final p = ReplayStyle.paletteOf(context);
    final role = widget.previewRole ?? widget.session?.profile.role ?? 'club';
    final spec = roleSpecFor(role);
    final tabs = spec.tabs;
    if (_index >= tabs.length) _index = 0;
    final current = tabs[_index];
    final screen = spec.screens[current.id] ?? spec.screens['home']!;
    return Scaffold(
      backgroundColor: p.isDark ? p.page : p.panel,
      body: SafeArea(
        bottom: false,
        child: Column(
          children: [
            ReplayHeader(
              initials: widget.session?.profile.initials ?? spec.badge,
              onAvatar: () {
                final moreIndex = tabs.indexWhere((t) => t.id == 'more');
                if (moreIndex >= 0) setState(() => _index = moreIndex);
              },
            ),
            Expanded(
              child: ScreenBody(
                key: ValueKey('${spec.id}-${current.id}'),
                spec: screen,
                session: widget.session,
                onSignOut: widget.onSignOut,
              ),
            ),
            SafeArea(
              top: false,
              child: BottomTabs(
                labels: [for (final t in tabs) t.label],
                ids: [for (final t in tabs) t.id],
                index: _index,
                onTap: (i) => setState(() => _index = i),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
