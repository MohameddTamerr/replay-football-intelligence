import 'package:flutter/material.dart';

import 'package:shared_preferences/shared_preferences.dart';

import 'app_theme.dart';
import 'data/api.dart';
import 'ui/onboarding.dart';
import 'ui/shell.dart';
import 'ui/sign_in.dart';

/// Set at build time to open a workspace without an account, for design review
/// only: flutter run --dart-define=PREVIEW_ROLE=player
const String _previewRole = String.fromEnvironment('PREVIEW_ROLE');

void main() {
  runApp(const ReplayApp());
}

class ReplayApp extends StatefulWidget {
  const ReplayApp({super.key});

  @override
  State<ReplayApp> createState() => _ReplayAppState();
}

class _ReplayAppState extends State<ReplayApp> {
  final ReplayApi _api = ReplayApi();
  Palette _palette = Palette.dark;
  double _scale = 1.0;
  Session? _session;
  bool _restoring = _previewRole.isEmpty;
  bool _seenOnboarding = true;

  static const String _onboardingKey = 'replay.onboarding_seen';

  Future<void> _loadOnboarding() async {
    final prefs = await SharedPreferences.getInstance();
    if (!mounted) return;
    setState(() => _seenOnboarding = prefs.getBool(_onboardingKey) ?? false);
  }

  Future<void> _finishOnboarding() async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.setBool(_onboardingKey, true);
    if (!mounted) return;
    setState(() => _seenOnboarding = true);
  }

  @override
  void initState() {
    super.initState();
    _loadOnboarding();
    if (_previewRole.isEmpty) _restore();
  }

  Future<void> _restore() async {
    final session = await _api.restore();
    if (!mounted) return;
    setState(() {
      _session = session;
      _restoring = false;
    });
  }

  Future<void> _signOut() async {
    final session = _session;
    if (session != null) await _api.signOut(session);
    if (!mounted) return;
    setState(() => _session = null);
  }

  @override
  Widget build(BuildContext context) {
    final theme = ThemeData(
      useMaterial3: true,
      fontFamily: RType.family,
      scaffoldBackgroundColor: _palette.page,
      colorScheme: ColorScheme.fromSeed(
        seedColor: _palette.yellow,
        brightness: _palette.isDark ? Brightness.dark : Brightness.light,
      ),
    );

    Widget home;
    if (_restoring) {
      home = Scaffold(
        backgroundColor: _palette.page,
        body: Center(child: CircularProgressIndicator(color: _palette.yellow)),
      );
    } else if (!_seenOnboarding) {
      home = OnboardingScreen(onDone: _finishOnboarding);
    } else if (_previewRole.isNotEmpty) {
      home = RoleShell(onSignOut: () async {}, previewRole: _previewRole);
    } else if (_session == null) {
      home = SignInScreen(
        onSignedIn: (session) => setState(() => _session = session),
      );
    } else {
      home = RoleShell(session: _session, onSignOut: _signOut);
    }

    return ReplayStyle(
      palette: _palette,
      textScale: _scale,
      togglePalette: () => setState(() => _palette = _palette.isDark ? Palette.light : Palette.dark),
      setPalette: (palette) => setState(() => _palette = palette),
      setScale: (scale) => setState(() => _scale = scale),
      child: MaterialApp(
        title: 'RE:PLAY',
        debugShowCheckedModeBanner: false,
        theme: theme,
        builder: (context, child) => MediaQuery.withClampedTextScaling(
          minScaleFactor: _scale,
          maxScaleFactor: _scale,
          child: child ?? const SizedBox.shrink(),
        ),
        home: home,
      ),
    );
  }
}
