import 'package:flutter/material.dart';

import '../app_theme.dart';
import '../data/api.dart';
import 'kit.dart';

class SignInScreen extends StatefulWidget {
  const SignInScreen({super.key, required this.onSignedIn});
  final ValueChanged<Session> onSignedIn;

  @override
  State<SignInScreen> createState() => _SignInScreenState();
}

class _SignInScreenState extends State<SignInScreen> {
  final _email = TextEditingController();
  final _password = TextEditingController();
  final _api = ReplayApi();
  bool _busy = false;
  String? _error;

  @override
  void dispose() {
    _email.dispose();
    _password.dispose();
    super.dispose();
  }

  Future<void> _submit() async {
    if (_busy) return;
    if (_email.text.trim().isEmpty || _password.text.isEmpty) {
      setState(() => _error = 'Enter your email and password.');
      return;
    }
    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      final session = await _api.signIn(_email.text, _password.text);
      if (!mounted) return;
      widget.onSignedIn(session);
    } catch (error) {
      if (!mounted) return;
      setState(() {
        _busy = false;
        _error = error is AuthException ? error.message : 'Could not sign in. Check your connection and try again.';
      });
    }
  }

  Future<void> _reset() async {
    final email = _email.text.trim();
    if (email.isEmpty) {
      setState(() => _error = 'Type your email first, then tap Forgot password.');
      return;
    }
    try {
      await _api.requestPasswordReset(email);
      if (!mounted) return;
      setState(() => _error = 'Reset link sent to $email.');
    } catch (error) {
      if (!mounted) return;
      setState(() => _error = error.toString());
    }
  }

  @override
  Widget build(BuildContext context) {
    final outer = ReplayStyle.paletteOf(context);
    return Scaffold(
      backgroundColor: Palette.light.pitch,
      body: SafeArea(
        child: LayoutBuilder(
          builder: (context, constraints) => SingleChildScrollView(
            padding: const EdgeInsets.fromLTRB(16, 18, 16, 26),
            child: ConstrainedBox(
              constraints: BoxConstraints(minHeight: constraints.maxHeight - 44),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Image.asset('assets/img/replay-wordmark-white.png', height: 30, width: 150, fit: BoxFit.contain, alignment: Alignment.centerLeft),
                  const SizedBox(height: 26),
                  ReplayStyle(
                    palette: Palette.light,
                    textScale: 1,
                    togglePalette: () {},
                    setPalette: (_) {},
                    setScale: (_) {},
                    child: ClipPath(
                      clipper: const CutCornerClipper(size: 18),
                      child: Container(
                        decoration: const BoxDecoration(color: Colors.white),
                        padding: const EdgeInsets.fromLTRB(20, 20, 20, 22),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Container(
                              color: Palette.light.yellow,
                              padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 7),
                              child: Row(
                                mainAxisSize: MainAxisSize.min,
                                children: [
                                  Container(width: 7, height: 7, color: Palette.light.onAccent),
                                  const SizedBox(width: 8),
                                  Text(
                                    'ACCOUNT',
                                    style: TextStyle(
                                      fontFamily: RType.family,
                                      fontSize: 10,
                                      fontWeight: FontWeight.w900,
                                      letterSpacing: 1.6,
                                      color: Palette.light.onAccent,
                                    ),
                                  ),
                                ],
                              ),
                            ),
                            const SizedBox(height: 16),
                            PageHeading(title: 'Welcome', em: 'back', style: RType.h1(Palette.light).copyWith(fontSize: 32)),
                            const SizedBox(height: 10),
                            Text(
                              'Same account as the RE:PLAY website. Your role decides which workspace opens.',
                              style: RType.body(Palette.light).copyWith(color: Palette.light.muted, fontSize: 13),
                            ),
                            const SizedBox(height: 20),
                            ReplayField(
                              label: 'Email',
                              controller: _email,
                              keyboard: TextInputType.emailAddress,
                              autofill: const [AutofillHints.username],
                              onSubmitted: (_) => _submit(),
                            ),
                            const SizedBox(height: 14),
                            ReplayField(
                              label: 'Password',
                              controller: _password,
                              obscure: true,
                              autofill: const [AutofillHints.password],
                              onSubmitted: (_) => _submit(),
                            ),
                            if (_error != null) ...[
                              const SizedBox(height: 12),
                              Text(
                                _error!,
                                style: TextStyle(
                                  fontFamily: RType.family,
                                  fontSize: 12,
                                  fontWeight: FontWeight.w800,
                                  color: Palette.light.red,
                                ),
                              ),
                            ],
                            const SizedBox(height: 6),
                            Align(
                              alignment: Alignment.centerRight,
                              child: TextButton(
                                onPressed: _busy ? null : _reset,
                                style: TextButton.styleFrom(padding: EdgeInsets.zero, minimumSize: const Size(0, 32)),
                                child: Text(
                                  'Forgot password?',
                                  style: TextStyle(fontFamily: RType.family, fontSize: 12, fontWeight: FontWeight.w700, color: Palette.light.muted),
                                ),
                              ),
                            ),
                            const SizedBox(height: 6),
                            ReplayButton(label: 'Log in', busy: _busy, onPressed: _submit),
                            const SizedBox(height: 12),
                            Text(
                              'No account yet? Requests are approved by the RE:PLAY admin, then the same login works here.',
                              style: RType.rowSub(Palette.light).copyWith(fontSize: 11.5),
                            ),
                          ],
                        ),
                      ),
                    ),
                  ),
                  const SizedBox(height: 16),
                  Row(
                    children: [
                      Container(width: 22, height: 4, color: outer.yellow),
                      const SizedBox(width: 4),
                      Container(width: 22, height: 4, color: outer.green),
                      const SizedBox(width: 4),
                      Container(width: 22, height: 4, color: outer.red),
                      const Spacer(),
                      Text(
                        'RE:PLAY · MOBILE',
                        style: TextStyle(fontFamily: RType.family, fontSize: 9, fontWeight: FontWeight.w900, letterSpacing: 1.4, color: Colors.white70),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}
