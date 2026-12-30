# RE:PLAY mobile app - state

Flutter app, one codebase for Android / iOS / web. Built and verified on Dec 30, 2026.

## Run it
export PATH=/tmp/flutter/bin:$PATH   # Flutter 3.35.1 SDK unpacked at /tmp/flutter (not persistent)
cd /workspace/app
flutter pub get
flutter build web --release                                  # real sign-in
flutter build web --release --dart-define=PREVIEW_ROLE=player # workspace preview, no login

Screenshots: node /workspace/shots/drive.mjs <url> <steps.json> (puppeteer, 390x844 phone frame).
Serve: cd build/web && python3 -m http.server 8131 --bind 127.0.0.1

## Where things are
- lib/main.dart      app root, theme state, onboarding gate, session restore
- lib/app_theme.dart palette (web UI B values), type ramp
- lib/data/api.dart  Supabase auth (sign-in, refresh, reset, change password) + profile/club
- lib/data/content.dart screen content for all six roles, transcribed from the web
- lib/ui/kit.dart    header, hero card, tiles, rows, tag pill, tab bar, fields
- lib/ui/screens.dart home / clips / report / profile / rows / more / settings
- lib/ui/onboarding.dart  four intro pages
- lib/ui/shell.dart  role shell (header + body + tabs)
- .github/workflows/build-app.yml  APK + unsigned iOS on CI (expects the app at app/ in the repo)

## Accounts
player.demo@nilefc.com / replay123  (role player, Omar Khaled, Nile FC, approved)
admin@nilefc.com / replay123, club@nilefc.com / replay123 - same as the web demo.

## Open
- Push to MohameddTamerr/replay-football-intelligence (needs his GitHub session or a token).
- Build APK + iOS from CI after the push.
- Match the four Figma onboarding frames exactly if he sends them.
- Player screens still show the web's sample clips; no clip rows in Supabase yet.
