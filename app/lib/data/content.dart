/// Screen content, transcribed from the web build's role screens so the phone
/// app says the same things in the same order. Numbers are the demo numbers the
/// website shows until a club has its own imported matches.

class Cell {
  const Cell(this.value, this.label, [this.tone = '']);
  final String value;
  final String label;
  final String tone;
}

class FeedRow {
  const FeedRow(this.title, this.sub, this.tag, [this.tone = '']);
  final String title;
  final String sub;
  final String tag;
  final String tone;
}

class SparkBucket {
  const SparkBucket(this.label, this.height, {this.hot = false});
  final String label;
  final int height;
  final bool hot;
}

class Finding {
  const Finding(this.num, this.title, this.sub, this.value, [this.tone = '']);
  final String num;
  final String title;
  final String sub;
  final String value;
  final String tone;
}

class PanelBar {
  const PanelBar(this.label, this.width, {this.tone = '', this.value = ''});
  final String label;
  final double width;
  final String tone;
  final String value;
}

class PanelSpec {
  const PanelSpec(this.title, this.bars);
  final String title;
  final List<PanelBar> bars;
}

class CardSpec {
  const CardSpec(this.num, this.label, this.value, this.sub);
  final String num;
  final String label;
  final String value;
  final String sub;
}

class MenuTile {
  const MenuTile(this.tag, this.label, this.sub, {this.route = ''});
  final String tag;
  final String label;
  final String sub;
  final String route;
}

class ListRowSpec {
  const ListRowSpec(this.left, this.title, this.sub, this.right, {this.tone = ''});
  final String left;
  final String title;
  final String sub;
  final String right;
  final String tone;
}

class ClipItem {
  const ClipItem({
    required this.name,
    required this.meta,
    required this.metric,
    required this.badge,
    required this.lede,
    required this.note,
    required this.bars,
    this.tone = '',
    this.pct = 0,
  });
  final String name;
  final String meta;
  final String metric;
  final String badge;
  final String lede;
  final String note;
  final List<int> bars;
  final String tone;
  final int pct;
}

abstract class ScreenSpec {
  const ScreenSpec({required this.eyebrow});
  final String eyebrow;
}

class HomeSpec extends ScreenSpec {
  const HomeSpec({
    required super.eyebrow,
    required this.title,
    required this.em,
    required this.trendValue,
    required this.trendLabel,
    required this.stats,
    required this.feed,
    this.trendDelta,
    this.ribbon,
    this.actions = const [],
    this.today = const [],
    this.spark = const [42, 58, 36, 64, 48, 72, 54, 66, 44, 60, 38, 56, 70, 50, 62, 46, 68, 52, 58, 40, 64, 48],
    this.sparkTone,
  });
  final String title;
  final String em;
  final String trendValue;
  final String trendLabel;
  final String? trendDelta;
  final String? ribbon;
  final List<Cell> stats;
  final List<Cell> actions;
  final List<Cell> today;
  final List<FeedRow> feed;
  final List<int> spark;
  final String? sparkTone;
}

class ClipsSpec extends ScreenSpec {
  const ClipsSpec({
    required super.eyebrow,
    required this.title,
    required this.em,
    required this.items,
    this.subtitle,
    this.ctaLabel = 'REPLAY IT',
  });
  final String title;
  final String em;
  final String? subtitle;
  final String ctaLabel;
  final List<ClipItem> items;
}

class ReportSpec extends ScreenSpec {
  const ReportSpec({
    required super.eyebrow,
    required this.title,
    required this.em,
    required this.heroTag,
    required this.heroValue,
    required this.heroTitle,
    required this.heroNote,
    required this.chartTitle,
    required this.buckets,
    required this.findings,
    required this.panels,
    this.heroTone = '',
  });
  final String title;
  final String em;
  final String heroTag;
  final String heroValue;
  final String heroTitle;
  final String heroNote;
  final String chartTitle;
  final List<SparkBucket> buckets;
  final List<Finding> findings;
  final List<PanelSpec> panels;
  final String heroTone;
}

class ProfileSpec extends ScreenSpec {
  const ProfileSpec({
    required super.eyebrow,
    required this.title,
    required this.em,
    required this.avatar,
    required this.name,
    required this.roleLine,
    required this.cards,
  });
  final String title;
  final String em;
  final String avatar;
  final String name;
  final String roleLine;
  final List<CardSpec> cards;
}

class RowsSpec extends ScreenSpec {
  const RowsSpec({
    required super.eyebrow,
    required this.title,
    required this.em,
    required this.heroTag,
    required this.heroValue,
    required this.heroTitle,
    required this.heroNote,
    required this.rows,
    this.ctaLabel = 'OPEN',
  });
  final String title;
  final String em;
  final String heroTag;
  final String heroValue;
  final String heroTitle;
  final String heroNote;
  final String ctaLabel;
  final List<ListRowSpec> rows;
}

class MoreSpec extends ScreenSpec {
  const MoreSpec({
    required super.eyebrow,
    required this.title,
    required this.avatar,
    required this.name,
    required this.sub,
    required this.tiles,
  });
  final String title;
  final String avatar;
  final String name;
  final String sub;
  final List<MenuTile> tiles;
}

class SettingsSpec extends ScreenSpec {
  const SettingsSpec({required super.eyebrow, required this.title});
  final String title;
}

class NavTab {
  const NavTab(this.id, this.label);
  final String id;
  final String label;
}

class RoleSpec {
  const RoleSpec({required this.id, required this.label, required this.badge, required this.tabs, required this.screens});
  final String id;
  final String label;
  final String badge;
  final List<NavTab> tabs;
  final Map<String, ScreenSpec> screens;
}

const _clipBars = [20, 35, 50, 44, 70, 82, 68, 90, 84, 76, 88, 92];

RoleSpec roleSpecFor(String role) {
  final key = switch (role) {
    'maintenance' || 'maint' => 'maint',
    'player' => 'player',
    'coach' => 'coach',
    'support' => 'support',
    'admin' => 'admin',
    _ => 'club',
  };
  return kRoles[key]!;
}

const Map<String, RoleSpec> kRoles = {
  'player': RoleSpec(
    id: 'player',
    label: 'Player',
    badge: 'OK',
    tabs: [
      NavTab('home', 'HOME'),
      NavTab('clips', 'CLIPS'),
      NavTab('progress', 'PROGRESS'),
      NavTab('me', 'ME'),
      NavTab('more', 'MORE'),
    ],
    screens: {
      'home': HomeSpec(
        eyebrow: 'PLAYER · OMAR #10',
        title: 'FIX IT. THEN',
        em: 'REPLAY IT',
        trendValue: '5',
        trendLabel: 'MY MISTAKES',
        trendDelta: '-22% this month',
        stats: [
          Cell('5', 'OPEN CLIPS', 'red'),
          Cell('12', 'FIXED', 'green'),
          Cell('6.5h', 'TRAINED', 'blue'),
        ],
        ribbon: 'YOUR COACH SENT YOU A CLIP · 32:36',
        actions: [
          Cell('#10', 'pass chosen', 'red'),
          Cell('21 → 92', 'best option', 'green'),
          Cell('PLAY', 'open in 3D', 'red'),
        ],
        today: [
          Cell('3', 'New clips'),
          Cell('1', 'Due today', 'red'),
          Cell('2', 'Replayed', 'green'),
        ],
        feed: [
          FeedRow('Wrong pass chosen', 'Coach Mahmoud · 32:36', 'PLAY', 'red'),
          FeedRow('Late press', 'Coach Mahmoud · 28:12', 'NEW', 'yellow'),
          FeedRow('Shape broke', 'Fixed in MR', 'FIXED', 'blue'),
        ],
      ),
      'clips': ClipsSpec(
        eyebrow: 'PLAYER · MY CLIPS',
        title: 'MY',
        em: 'CLIPS',
        subtitle: '5 open clips from Coach Mahmoud',
        items: [
          ClipItem(
            name: 'Wrong pass',
            meta: 'NEW · From Coach · 32:36',
            metric: '32:36',
            badge: 'FROM YOUR COACH',
            lede: 'OPEN OPTION ON THE WEAK SIDE',
            note: 'You carried into traffic instead of switching to #9.',
            bars: _clipBars,
            tone: 'red',
            pct: 90,
          ),
          ClipItem(
            name: 'Late press',
            meta: 'NEW · From Coach · 28:12',
            metric: '28:12',
            badge: 'NEW CLIP',
            lede: 'TRIGGER 1.2S EARLIER',
            note: 'Close the passing lane before the pivot turns.',
            bars: [30, 40, 45, 55, 48, 60, 52, 64, 58, 70, 62, 66],
            tone: 'yellow',
            pct: 65,
          ),
          ClipItem(
            name: 'Lost his mark',
            meta: 'OPEN · 2 attempts',
            metric: '19:40',
            badge: 'IN PROGRESS',
            lede: 'CHECK SHOULDER ON CROSS',
            note: '2 MR attempts completed.',
            bars: [40, 50, 42, 38, 30, 34, 28, 24, 20, 18, 14, 12],
            tone: 'yellow',
            pct: 45,
          ),
          ClipItem(
            name: 'Shape broke',
            meta: 'FIXED · 4 attempts',
            metric: 'FIXED',
            badge: 'FIXED IN MR',
            lede: 'CLEARED BY COACH',
            note: 'Great recovery spacing in your last 3 replays.',
            bars: [15, 25, 35, 45, 60, 72, 80, 86, 90, 94, 96, 100],
            tone: 'green',
            pct: 100,
          ),
        ],
      ),
      'progress': ReportSpec(
        eyebrow: 'PLAYER · PROGRESS',
        title: 'MY',
        em: 'PROGRESS',
        heroTag: 'THIS MONTH',
        heroTone: 'green',
        heroValue: '12',
        heroTitle: 'MISTAKES FIXED THIS MONTH',
        heroNote: 'Your decision speed improved by 18% after MR replays.',
        chartTitle: 'WEEKLY REPLAYS',
        buckets: [
          SparkBucket('W1', 42),
          SparkBucket('W2', 58),
          SparkBucket('W3', 74),
          SparkBucket('W4', 94, hot: true),
        ],
        findings: [
          Finding('02', 'Pass choice', 'Weak-side vision & timing', '+52%', 'green'),
          Finding('03', 'Press timing', 'Needs 1s faster trigger after min 60', '-8%', 'yellow'),
          Finding('04', 'Marking', 'Shoulder checks in the box', '+12%', 'blue'),
        ],
        panels: [
          PanelSpec('HOURS TRAINED', [
            PanelBar('MR', 170),
            PanelBar('VIDEO', 120, tone: 'yellow'),
            PanelBar('PITCH', 195),
          ]),
          PanelSpec('MISTAKES BY TYPE', [
            PanelBar('PASS', 140, tone: 'red'),
            PanelBar('PRESS', 110, tone: 'yellow'),
            PanelBar('MARK', 60),
          ]),
        ],
      ),
      'me': ProfileSpec(
        eyebrow: 'PLAYER · PROFILE',
        title: 'MY',
        em: 'PROFILE',
        avatar: 'OK',
        name: 'OMAR KHALED',
        roleLine: '#10 Midfielder · Nile FC · First team',
        cards: [
          CardSpec('01', 'POSITION', 'CAM / #10', 'Right-footed playmaker'),
          CardSpec('02', 'MATCHES', '22', '1,840 minutes played'),
          CardSpec('03', 'STREAK', '5 DAYS', 'Active MR training streak'),
          CardSpec('04', 'BADGES', '8 EARNED', 'Vision Pro · Quick Switch'),
          CardSpec('05', 'COACH', 'MAHMOUD H.', 'First team head coach'),
          CardSpec('06', 'TEAM', 'NILE FC', 'Senior squad'),
        ],
      ),
      'more': MoreSpec(
        eyebrow: 'PLAYER · SETTINGS',
        title: 'MORE',
        avatar: 'OK',
        name: 'OMAR KHALED',
        sub: '#10 Midfielder · Nile FC',
        tiles: [
          MenuTile('01', 'SETTINGS', 'Appearance, language, account', route: 'settings'),
          MenuTile('02', 'HELP', 'Ask your coach or support'),
          MenuTile('03', 'PRIVACY', 'Clip visibility settings'),
          MenuTile('04', 'SHARE', 'Export highlight card'),
        ],
      ),
      'settings': SettingsSpec(eyebrow: 'PLAYER · SETTINGS', title: 'SETTINGS'),
    },
  ),
  'club': RoleSpec(
    id: 'club',
    label: 'Club',
    badge: 'AS',
    tabs: [
      NavTab('home', 'HOME'),
      NavTab('teams', 'TEAMS'),
      NavTab('matches', 'MATCHES'),
      NavTab('analysis', 'ANALYSIS'),
      NavTab('more', 'MORE'),
    ],
    screens: {
      'home': HomeSpec(
        eyebrow: 'CLUB · DASHBOARD',
        title: 'AL AHLY SC IS',
        em: 'IMPROVING',
        trendValue: '342',
        trendLabel: 'MISTAKES FOUND',
        trendDelta: '+18% vs last week',
        stats: [
          Cell('128', 'MATCHES'),
          Cell('342', 'MISTAKES', 'red'),
          Cell('57', 'VR SESSIONS', 'blue'),
        ],
        ribbon: 'AI FLAGGED A MISTAKE · 32:36',
        actions: [
          Cell('#10', 'pass chosen', 'red'),
          Cell('21 → 92', 'best option', 'green'),
          Cell('MR', 'ready to send', 'red'),
        ],
        today: [
          Cell('3', 'Renewals due'),
          Cell('2', 'Idle teams', 'red'),
          Cell('11', 'Processed', 'green'),
        ],
        feed: [
          FeedRow('Wrong pass chosen', '#10 · First team', '32:36', 'red'),
          FeedRow('Late press', '#6 · U18', '28:12', 'yellow'),
          FeedRow('Lost his mark', '#4 · First team', '19:40', 'red'),
          FeedRow('Shape broke', '#8 · U15', '11:05', 'blue'),
        ],
      ),
      'teams': ClipsSpec(
        eyebrow: 'CLUB · SQUADS',
        title: 'ALL MY',
        em: 'TEAMS',
        subtitle: '4 teams · 86 players · 112h worked this month',
        ctaLabel: 'OPEN TEAM',
        items: [
          ClipItem(name: 'First team', meta: 'SENIOR · Active today · 26 players', metric: '48h', badge: 'ON TRACK', lede: 'HIGHEST ACTIVITY IN THE CLUB', note: '48h logged across 26 players.', bars: [55, 70, 62, 80, 90, 72, 65, 84, 78, 92, 68, 74], pct: 88),
          ClipItem(name: 'U18', meta: 'YOUTH · Active yesterday', metric: '31h', badge: 'ACTIVE', lede: 'STEADY WEEKLY SESSIONS', note: '31h logged with 9 MR clips reviewed.', bars: [45, 58, 52, 66, 70, 40, 50, 62, 54, 48, 60, 52], pct: 58),
          ClipItem(name: 'U15', meta: 'YOUTH · Active 3 days ago', metric: '24h', badge: 'WATCH', lede: 'SLIGHT DIP THIS WEEK', note: '24h logged. 3 days since last MR review.', bars: [60, 48, 40, 55, 38, 30, 44, 36, 28, 22, 18, 12], tone: 'yellow', pct: 44),
          ClipItem(name: 'U13', meta: 'YOUTH · Idle 6 days', metric: '9h', badge: 'NEEDS ATTENTION', lede: 'BARELY USED THE APP THIS MONTH', note: '9h worked vs 31h for U18. Idle for 6 days.', bars: [62, 80, 44, 70, 30, 14, 10, 8, 6, 4, 2, 2], tone: 'red', pct: 18),
        ],
      ),
      'matches': RowsSpec(
        eyebrow: 'CLUB · MATCHES',
        title: 'ALL',
        em: 'MATCHES',
        heroTag: 'NEXT MATCH',
        heroValue: '5 DAYS',
        heroTitle: 'AL AHLY SC vs EL SHAMS',
        heroNote: '5 days to kick off. Prep session and 3D match review ready.',
        ctaLabel: 'PREP SESSION',
        rows: const [
          ListRowSpec('W', 'Nile FC vs El Shams', 'First team · 4 – 1', '4-1', tone: 'green'),
          ListRowSpec('D', 'Nile FC vs Nasr', 'First team · 1 – 1', '1-1', tone: 'yellow'),
          ListRowSpec('W', 'Nile FC vs Maadi', 'First team · 3 – 0', '3-0', tone: 'green'),
          ListRowSpec('L', 'Heliopolis vs Nile FC', 'First team · 0 – 1', '0-1', tone: 'blue'),
        ],
      ),
      'analysis': ReportSpec(
        eyebrow: 'CLUB · REPORTS',
        title: 'WHAT YOU',
        em: 'SHOULD KNOW',
        heroTag: 'TOP FINDING',
        heroValue: '38%',
        heroTitle: 'LATE PRESSING IS THE TOP MISTAKE',
        heroNote: 'Across all teams. Most happen after minute 60.',
        chartTitle: 'MISTAKES BY MINUTE',
        buckets: [
          SparkBucket('0-15', 35),
          SparkBucket('15-30', 46),
          SparkBucket('30-45', 58),
          SparkBucket('45-60', 66),
          SparkBucket('60-75', 96, hot: true),
          SparkBucket('75-90', 88, hot: true),
        ],
        findings: [
          Finding('02', 'U13 barely used the app', '9h this month vs 31h for U18.', '9h'),
          Finding('03', 'Fixed in MR is going up', 'Players who replay their mistake repeat it less.', '+12%', 'green'),
          Finding('04', '3 players repeat the same mistake', '#4, #6 and #8 across two teams, 4+ times each.', '3', 'blue'),
        ],
        panels: [
          PanelSpec('HOURS BY TEAM', [
            PanelBar('FIRST', 190),
            PanelBar('U18', 130),
            PanelBar('U15', 100, tone: 'yellow'),
            PanelBar('U13', 42, tone: 'red'),
          ]),
          PanelSpec('TOP MISTAKE TYPES', [
            PanelBar('PASS', 180, tone: 'red'),
            PanelBar('MARK', 150, tone: 'red'),
            PanelBar('PRESS', 104, tone: 'yellow'),
            PanelBar('SHAPE', 80, tone: 'yellow'),
          ]),
        ],
      ),
      'more': MoreSpec(
        eyebrow: 'CLUB · SETTINGS',
        title: 'MORE',
        avatar: 'AS',
        name: 'AL AHLY SC',
        sub: 'Club workspace · Pro plan',
        tiles: [
          MenuTile('01', 'SETTINGS', 'Club preferences & branding', route: 'settings'),
          MenuTile('02', 'BILLING', '4 teams · 86 active players'),
          MenuTile('03', 'HELP', '24/7 support desk'),
          MenuTile('04', 'PRIVACY', 'Data & video permissions'),
        ],
      ),
      'settings': SettingsSpec(eyebrow: 'CLUB · SETTINGS', title: 'SETTINGS'),
    },
  ),
  'coach': RoleSpec(
    id: 'coach',
    label: 'Coach',
    badge: 'MH',
    tabs: [
      NavTab('home', 'HOME'),
      NavTab('players', 'PLAYERS'),
      NavTab('train', 'TRAIN'),
      NavTab('matches', 'MATCHES'),
      NavTab('more', 'MORE'),
    ],
    screens: {
      'home': HomeSpec(
        eyebrow: 'COACH · MATCH PREP',
        title: 'READY FOR',
        em: 'SATURDAY',
        trendValue: '27',
        trendLabel: 'MISTAKES THIS WEEK',
        trendDelta: '-14% vs last week',
        stats: [
          Cell('24', 'PLAYERS'),
          Cell('6', 'MISTAKES', 'red'),
          Cell('9', 'VR SESSIONS', 'blue'),
        ],
        ribbon: 'CLIP READY FOR #10 · 32:36',
        actions: [
          Cell('#10', 'pass chosen', 'red'),
          Cell('21 → 92', 'best option', 'green'),
          Cell('SEND', 'to MR headset', 'red'),
        ],
        today: [
          Cell('3', 'Clips queued'),
          Cell('2', 'Unwatched', 'red'),
          Cell('9', 'Completed', 'green'),
        ],
        feed: [
          FeedRow('Wrong pass chosen', 'Omar #10 · 32:36', 'SEND', 'red'),
          FeedRow('Late press', 'Karim #6 · 28:12', 'SEND', 'yellow'),
          FeedRow('Lost his mark', 'Adam #4 · 19:40', 'SENT', 'blue'),
        ],
      ),
      'players': ClipsSpec(
        eyebrow: 'COACH · SQUAD',
        title: 'MY',
        em: 'PLAYERS',
        subtitle: '24 active players · First team',
        ctaLabel: 'SEND TO MR',
        items: [
          ClipItem(name: 'Omar #10', meta: 'MIDFIELDER · 5 mistakes', metric: '5', badge: 'NEEDS ATTENTION', lede: 'REPEATS THE SAME MISTAKE', note: 'Missed the weak-side switch 5 times in the last 3 matches.', bars: [40, 62, 55, 78, 84, 64, 70, 88, 92, 74, 80, 90], tone: 'red', pct: 88),
          ClipItem(name: 'Karim #6', meta: 'DEFENSIVE MID · 3 mistakes', metric: '3', badge: 'REVIEWING', lede: 'LATE PRESSING AFTER 60 MIN', note: '3 late-press clips queued for MR.', bars: [30, 44, 52, 48, 60, 40, 35, 50, 46, 38, 42, 30], tone: 'yellow', pct: 56),
          ClipItem(name: 'Adam #4', meta: 'CENTER BACK · 1 mistake', metric: '1', badge: 'IMPROVING', lede: 'MARKING FIXED IN MR', note: 'Completed 4 MR sessions this week.', bars: [60, 50, 44, 32, 28, 22, 18, 16, 12, 10, 8, 6], pct: 24),
          ClipItem(name: 'Ziad #8', meta: 'MIDFIELDER · 0 mistakes', metric: '0', badge: 'ON FORM', lede: 'ZERO REPEATED MISTAKES', note: '100% pass-option accuracy in drills.', bars: [20, 18, 15, 12, 10, 8, 8, 6, 4, 4, 2, 2], tone: 'green', pct: 10),
        ],
      ),
      'train': ReportSpec(
        eyebrow: 'COACH · TRAIN',
        title: 'SEND IT',
        em: 'TO MR',
        heroTag: 'QUEUE',
        heroValue: '3',
        heroTitle: 'THREE CLIPS READY TO SEND',
        heroNote: 'Assign clips directly to player headsets before Saturday training.',
        chartTitle: 'MISTAKES BY MINUTE',
        buckets: [
          SparkBucket('0-15', 30),
          SparkBucket('15-30', 42),
          SparkBucket('30-45', 64),
          SparkBucket('45-60', 52),
          SparkBucket('60-75', 92, hot: true),
          SparkBucket('75-90', 78, hot: true),
        ],
        findings: [
          Finding('01', 'Wrong pass chosen · #10 Omar', '32:36 · Carry decision', 'SEND', 'red'),
          Finding('02', 'Late press · #6 Karim', '28:12 · Midfield trigger', 'SEND', 'green'),
          Finding('03', 'Lost his mark · #4 Adam', '19:40 · Corner setup', 'SENT', 'blue'),
        ],
        panels: [
          PanelSpec('MISTAKES BY PLAYER', [
            PanelBar('#10', 180, tone: 'red', value: '5'),
            PanelBar('#6', 118, tone: 'yellow', value: '3'),
            PanelBar('#4', 56, value: '1'),
          ]),
          PanelSpec('MISTAKE TYPES', [
            PanelBar('PASS', 170, tone: 'red'),
            PanelBar('PRESS', 130, tone: 'yellow'),
            PanelBar('MARK', 80),
          ]),
        ],
      ),
      'matches': RowsSpec(
        eyebrow: 'COACH · MATCHES',
        title: 'MY TEAM',
        em: 'MATCHES',
        heroTag: 'NEXT MATCH',
        heroValue: '5 DAYS',
        heroTitle: 'NILE FC vs EL SHAMS',
        heroNote: 'Lineup & 3D tactical review ready for squad walkthrough.',
        ctaLabel: 'OPEN LINEUP',
        rows: const [
          ListRowSpec('W', 'Nile FC vs El Shams', 'First team · 4 – 1', '4-1', tone: 'green'),
          ListRowSpec('D', 'Nile FC vs Nasr', 'First team · 1 – 1', '1-1', tone: 'yellow'),
          ListRowSpec('W', 'Nile FC vs Maadi', 'First team · 3 – 0', '3-0', tone: 'green'),
          ListRowSpec('L', 'Heliopolis vs Nile FC', 'First team · 0 – 1', '0-1', tone: 'blue'),
        ],
      ),
      'more': MoreSpec(
        eyebrow: 'COACH · SETTINGS',
        title: 'MORE',
        avatar: 'MH',
        name: 'MAHMOUD HASSAN',
        sub: 'Head Coach · First team',
        tiles: [
          MenuTile('01', 'SETTINGS', 'Notifications & MR defaults', route: 'settings'),
          MenuTile('02', 'LINEUPS', 'Starting XI & formations'),
          MenuTile('03', 'HELP', 'Support & guides'),
          MenuTile('04', 'PRIVACY', 'Squad sharing rules'),
        ],
      ),
      'settings': SettingsSpec(eyebrow: 'COACH · SETTINGS', title: 'SETTINGS'),
    },
  ),
  'admin': RoleSpec(
    id: 'admin',
    label: 'Admin',
    badge: '01',
    tabs: [
      NavTab('home', 'HOME'),
      NavTab('teams', 'TEAMS'),
      NavTab('matches', 'MATCHES'),
      NavTab('analysis', 'ANALYSIS'),
      NavTab('more', 'MORE'),
    ],
    screens: {
      'home': HomeSpec(
        eyebrow: 'ADMIN · CONTROL ROOM',
        title: 'CONTROL',
        em: 'ROOM',
        trendValue: '342',
        trendLabel: 'MISTAKES THIS WEEK',
        trendDelta: '+18% vs last week',
        stats: [
          Cell('128', 'MATCHES'),
          Cell('57', 'MR SESSIONS', 'blue'),
          Cell('4', 'TEAMS', 'green'),
        ],
        feed: [
          FeedRow('Wrong pass · #10', '32:36 · Nile FC', 'NEW', 'red'),
          FeedRow('Late press · #6', '28:12 · Nile FC', 'NEW', 'yellow'),
          FeedRow('Lost mark · #4', '19:40 · El Shams', 'OPEN', 'yellow'),
          FeedRow('Shape broke · #8', '11:05 · Nasr', 'OPEN', 'blue'),
        ],
      ),
      'teams': ClipsSpec(
        eyebrow: 'ADMIN · TEAMS',
        title: 'MY',
        em: 'TEAMS',
        subtitle: '4 teams · 86 players · 112h worked this month',
        ctaLabel: 'OPEN TEAM',
        items: [
          ClipItem(name: 'First team', meta: 'SENIOR · Active today · 26 players', metric: '48h', badge: 'ON TRACK', lede: 'HIGHEST ACTIVITY IN THE CLUB', note: '48h logged across 26 players.', bars: [55, 70, 62, 80, 90, 72, 65, 84, 78, 92, 68, 74], pct: 88),
          ClipItem(name: 'U18', meta: 'YOUTH · Active yesterday', metric: '31h', badge: 'ACTIVE', lede: 'STEADY WEEKLY SESSIONS', note: '31h logged with 9 MR clips reviewed.', bars: [45, 58, 52, 66, 70, 40, 50, 62, 54, 48, 60, 52], pct: 58),
          ClipItem(name: 'U15', meta: 'YOUTH · Active 3 days ago', metric: '24h', badge: 'WATCH', lede: 'SLIGHT DIP THIS WEEK', note: '24h logged. 3 days since last MR review.', bars: [60, 48, 40, 55, 38, 30, 44, 36, 28, 22, 18, 12], tone: 'yellow', pct: 44),
          ClipItem(name: 'U13', meta: 'YOUTH · Idle 6 days', metric: '9h', badge: 'NEEDS ATTENTION', lede: 'BARELY USED THE APP THIS MONTH', note: '9h worked vs 31h for U18. Idle for 6 days.', bars: [62, 80, 44, 70, 30, 14, 10, 8, 6, 4, 2, 2], tone: 'red', pct: 18),
        ],
      ),
      'matches': RowsSpec(
        eyebrow: 'ADMIN · MATCHES',
        title: 'ALL',
        em: 'MATCHES',
        heroTag: 'NEXT MATCH',
        heroValue: '5 DAYS',
        heroTitle: 'NILE FC vs EL SHAMS',
        heroNote: '5 days to kick off. Prep session and 3D match review ready.',
        ctaLabel: 'PREP SESSION',
        rows: const [
          ListRowSpec('W', 'Nile FC vs El Shams', 'First team · 4 – 1', '4-1', tone: 'green'),
          ListRowSpec('D', 'Nile FC vs Nasr', 'First team · 1 – 1', '1-1', tone: 'yellow'),
          ListRowSpec('W', 'Nile FC vs Maadi', 'First team · 3 – 0', '3-0', tone: 'green'),
          ListRowSpec('L', 'Heliopolis vs Nile FC', 'First team · 0 – 1', '0-1', tone: 'blue'),
        ],
      ),
      'analysis': ReportSpec(
        eyebrow: 'ADMIN · ANALYSIS',
        title: 'KEY',
        em: 'FINDINGS',
        heroTag: 'TOP FINDING',
        heroValue: '38%',
        heroTitle: 'LATE PRESSING IS THE TOP MISTAKE',
        heroNote: 'Across every club. Most happen after minute 60.',
        chartTitle: 'MISTAKES BY MINUTE',
        buckets: [
          SparkBucket('0-15', 35),
          SparkBucket('15-30', 46),
          SparkBucket('30-45', 58),
          SparkBucket('45-60', 66),
          SparkBucket('60-75', 96, hot: true),
          SparkBucket('75-90', 88, hot: true),
        ],
        findings: [
          Finding('02', 'Wrong pass', 'Second most common', '31%'),
          Finding('03', 'U13 barely used', '9h vs 31h for U18', '9h', 'yellow'),
          Finding('04', 'MR fixes rising', 'Replay works', '+12%', 'green'),
        ],
        panels: [
          PanelSpec('CLUBS ONBOARDED', [
            PanelBar('NILE', 190),
            PanelBar('SHAMS', 130),
            PanelBar('NASR', 100, tone: 'yellow'),
            PanelBar('MAADI', 42, tone: 'red'),
          ]),
          PanelSpec('TOP MISTAKE TYPES', [
            PanelBar('PASS', 180, tone: 'red'),
            PanelBar('MARK', 150, tone: 'red'),
            PanelBar('PRESS', 104, tone: 'yellow'),
          ]),
        ],
      ),
      'more': MoreSpec(
        eyebrow: 'ADMIN · SETTINGS',
        title: 'MORE',
        avatar: '01',
        name: 'RE:PLAY ADMIN',
        sub: 'System owner · all clubs',
        tiles: [
          MenuTile('01', 'SETTINGS', 'Appearance, language, account', route: 'settings'),
          MenuTile('02', 'BILLING', 'Clubs, plans and invoices'),
          MenuTile('03', 'USERS', 'Accounts and access requests'),
          MenuTile('04', 'AUDIT', 'Who did what, when'),
        ],
      ),
      'settings': SettingsSpec(eyebrow: 'ADMIN · SETTINGS', title: 'SETTINGS'),
    },
  ),
  'support': RoleSpec(
    id: 'support',
    label: 'Support',
    badge: 'SD',
    tabs: [
      NavTab('home', 'HOME'),
      NavTab('chat', 'CHAT'),
      NavTab('reports', 'REPORTS'),
      NavTab('inbox', 'INBOX'),
      NavTab('more', 'MORE'),
    ],
    screens: {
      'home': HomeSpec(
        eyebrow: 'SUPPORT · DESK',
        title: 'HELP THEM',
        em: 'FAST',
        trendValue: '58',
        trendLabel: 'TICKETS TODAY',
        trendDelta: '96% first-day solve',
        stats: [
          Cell('14', 'OPEN', 'red'),
          Cell('3', 'URGENT', 'red'),
          Cell('52m', 'AVG REPLY', 'blue'),
        ],
        ribbon: 'NEW TICKET · NILE FC · 3 MIN AGO',
        actions: [
          Cell('#4821', 'ticket id'),
          Cell('52m', 'avg reply', 'green'),
          Cell('3', 'urgent queue', 'red'),
        ],
        today: [
          Cell('14', 'Open'),
          Cell('3', 'Urgent', 'red'),
          Cell('41', 'Closed', 'green'),
        ],
        feed: [
          FeedRow('Nile FC: login problem', 'Coach cannot sign in · 2m', 'URGENT', 'red'),
          FeedRow('El Shams: add a coach', 'Seat invite pending · 14m', 'OPEN', 'yellow'),
          FeedRow('Nasr: invoice copy', 'Billing PDF request · 31m', 'OPEN', 'blue'),
        ],
      ),
      'chat': ClipsSpec(
        eyebrow: 'SUPPORT · LIVE CHAT',
        title: 'TALK TO',
        em: 'NILE FC',
        subtitle: '14 open conversations · 52m average reply',
        ctaLabel: 'REPLY NOW',
        items: [
          ClipItem(name: 'Nile FC', meta: 'NEW · Ticket #4821 · 2m', metric: '2m', badge: 'URGENT · #4821', lede: 'COACH CANNOT SIGN IN', note: 'Coach Mahmoud requested a fresh pairing code 2 minutes ago.', bars: [30, 45, 60, 75, 80, 90, 88, 95, 72, 84, 91, 96], tone: 'red', pct: 95),
          ClipItem(name: 'El Shams', meta: 'OPEN · Ticket #4819 · 14m', metric: '14m', badge: 'OPEN', lede: 'ADD A NEW COACH SEAT', note: 'Admin asked to upgrade from 4 to 5 coach accounts.', bars: [25, 32, 48, 52, 44, 60, 56, 48, 42, 50, 46, 40], tone: 'yellow', pct: 65),
          ClipItem(name: 'Nasr', meta: 'OPEN · Ticket #4814 · 31m', metric: '31m', badge: 'BILLING', lede: 'INVOICE PDF COPY', note: 'Requested November VAT invoice copy.', bars: [20, 22, 28, 34, 30, 26, 24, 28, 32, 26, 22, 20], tone: 'yellow', pct: 45),
          ClipItem(name: 'Maadi', meta: 'SOLVED · Ticket #4802 · 2h', metric: 'OK', badge: 'SOLVED', lede: 'VIDEO NOT LOADING', note: 'Confirmed playback working on desktop & mobile.', bars: [40, 35, 30, 25, 20, 15, 12, 10, 8, 6, 4, 4], tone: 'green', pct: 20),
        ],
      ),
      'reports': ReportSpec(
        eyebrow: 'SUPPORT · REPORTS',
        title: 'DESK',
        em: 'NUMBERS',
        heroTag: 'SLA',
        heroTone: 'green',
        heroValue: '96%',
        heroTitle: 'TICKETS SOLVED ON THE FIRST DAY',
        heroNote: 'Average response time is 52 minutes across all 48 clubs.',
        chartTitle: 'TICKETS BY DAY',
        buckets: [
          SparkBucket('MON', 68),
          SparkBucket('TUE', 82),
          SparkBucket('WED', 74),
          SparkBucket('THU', 90, hot: true),
          SparkBucket('FRI', 55),
          SparkBucket('SAT', 64),
        ],
        findings: [
          Finding('02', 'Login problems', 'Headset pairing & SSO resets', '31%'),
          Finding('03', 'Billing questions', 'Invoices & seat upgrades', '22%', 'blue'),
          Finding('04', 'Video not loading', 'Range-request & codec checks', '14%', 'green'),
        ],
        panels: [
          PanelSpec('REPLY TIME BY CLUB', [
            PanelBar('NILE', 96),
            PanelBar('SHAMS', 120, tone: 'yellow'),
            PanelBar('NASR', 145, tone: 'yellow'),
          ]),
          PanelSpec('TOP REASONS', [
            PanelBar('LOGIN', 185, tone: 'red'),
            PanelBar('BILLING', 132, tone: 'yellow'),
            PanelBar('VIDEO', 84),
          ]),
        ],
      ),
      'inbox': RowsSpec(
        eyebrow: 'SUPPORT · INBOX',
        title: 'ALL',
        em: 'TICKETS',
        heroTag: 'QUEUE',
        heroValue: '14 OPEN',
        heroTitle: 'NEXT UP: NILE FC · LOGIN PROBLEM',
        heroNote: '3 urgent tickets waiting for first response.',
        ctaLabel: 'OPEN TICKET',
        rows: const [
          ListRowSpec('#4821', 'Nile FC · Login problem', 'Coach cannot sign in · 2m ago', 'URGENT', tone: 'red'),
          ListRowSpec('#4819', 'El Shams · Add a coach', 'Seat upgrade · 14m ago', 'OPEN', tone: 'blue'),
          ListRowSpec('#4814', 'Nasr · Invoice copy', 'Billing PDF · 31m ago', 'OPEN', tone: 'blue'),
          ListRowSpec('#4802', 'Maadi · Video not loading', 'Resolved · 2h ago', 'SOLVED', tone: 'green'),
        ],
      ),
      'more': MoreSpec(
        eyebrow: 'SUPPORT · DESK',
        title: 'MORE',
        avatar: 'SD',
        name: 'SUPPORT DESK',
        sub: '14 open · 41 closed · 52m avg',
        tiles: [
          MenuTile('01', 'SETTINGS', 'Routing & SLA alerts', route: 'settings'),
          MenuTile('02', 'MACROS', 'Saved reply templates'),
          MenuTile('03', 'HELP', 'Internal runbooks'),
          MenuTile('04', 'PRIVACY', 'Customer data access logs'),
        ],
      ),
      'settings': SettingsSpec(eyebrow: 'SUPPORT · SETTINGS', title: 'SETTINGS'),
    },
  ),
  'maint': RoleSpec(
    id: 'maint',
    label: 'Maint',
    badge: 'MT',
    tabs: [
      NavTab('home', 'HOME'),
      NavTab('jobs', 'JOBS'),
      NavTab('devices', 'DEVICES'),
      NavTab('pulse', 'PULSE'),
      NavTab('more', 'MORE'),
    ],
    screens: {
      'home': HomeSpec(
        eyebrow: 'MAINT · OPERATIONS',
        title: 'EVERYTHING',
        em: 'RUNNING',
        trendValue: '218',
        trendLabel: 'JOBS TODAY',
        trendDelta: '1 retry pending',
        sparkTone: 'green',
        stats: [
          Cell('99.9%', 'UPTIME', 'green'),
          Cell('1', 'FAILED JOB', 'red'),
          Cell('38', 'DEVICES', 'blue'),
        ],
        ribbon: '1 JOB FAILED · DAILY BACKUP · 01:40',
        actions: [
          Cell('99.9%', 'uptime', 'green'),
          Cell('1', 'failed job', 'red'),
          Cell('4', 'queued', 'yellow'),
        ],
        today: [
          Cell('1', 'Failed', 'red'),
          Cell('4', 'Queued'),
          Cell('213', 'Completed', 'green'),
        ],
        feed: [
          FeedRow('Daily backup', 'Storage timeout · 01:40', 'FAIL', 'red'),
          FeedRow('AI analysis', 'Match 15 · Stage 11', 'RUN', 'yellow'),
          FeedRow('Video upload', 'Nile FC · 750 frames', 'WAIT', 'blue'),
          FeedRow('Report email', 'Weekly digest', 'OK', 'green'),
        ],
      ),
      'jobs': ClipsSpec(
        eyebrow: 'MAINT · JOBS',
        title: 'JOB',
        em: 'QUEUE',
        subtitle: '218 jobs today · 1 failed · 4 queued',
        ctaLabel: 'RETRY NOW',
        items: [
          ClipItem(name: 'Daily backup', meta: 'FAIL · 2x retries', metric: 'FAIL', badge: 'JOB #01 · FAILED', lede: 'STORAGE TIMEOUT AT 01:40', note: 'Snapshot upload stalled after 2 retries. Ready for manual retry.', bars: [80, 75, 82, 90, 88, 70, 60, 50, 45, 85, 92, 96], tone: 'red', pct: 95),
          ClipItem(name: 'AI analysis', meta: 'RUN · 62% complete', metric: 'RUN', badge: 'RUNNING', lede: 'AI RECONSTRUCTION', note: 'Processing 750 frames at 25 fps.', bars: [40, 50, 60, 70, 65, 72, 68, 74, 62, 66, 70, 64], tone: 'yellow', pct: 62),
          ClipItem(name: 'Video upload', meta: 'WAIT · Queued', metric: 'WAIT', badge: 'QUEUED', lede: 'BROADCAST INGEST', note: 'sample_match.mp4 queued behind AI analysis.', bars: [20, 30, 28, 35, 40, 32, 38, 44, 36, 40, 42, 38], tone: 'yellow', pct: 40),
          ClipItem(name: 'Report email', meta: 'OK · Finished', metric: 'OK', badge: 'HEALTHY', lede: 'WEEKLY CLUB DIGEST', note: '0 bounces in the last 24h.', bars: [22, 24, 20, 18, 22, 20, 18, 16, 18, 20, 16, 14], tone: 'green', pct: 18),
        ],
      ),
      'devices': ReportSpec(
        eyebrow: 'MAINT · DEVICES',
        title: 'HEADSETS',
        em: 'FLEET',
        heroTag: 'FLEET',
        heroTone: 'green',
        heroValue: '38',
        heroTitle: 'HEADSETS ONLINE',
        heroNote: '1 offline, 1 update pending, 1 low battery across 4 clubs.',
        chartTitle: 'ISSUES BY HOUR',
        buckets: [
          SparkBucket('00h', 18),
          SparkBucket('04h', 14),
          SparkBucket('08h', 32),
          SparkBucket('12h', 54),
          SparkBucket('16h', 78, hot: true),
          SparkBucket('20h', 40),
        ],
        findings: [
          Finding('02', 'Headset 17 offline', 'U13 locker · last seen 2h ago', 'OFF'),
          Finding('03', 'Headset 24 needs update', 'Firmware v2.4.1 ready', 'UPD', 'blue'),
          Finding('04', 'Headset 31 low battery', 'First team · plug in charger', '12%'),
        ],
        panels: [
          PanelSpec('BATTERY LEVELS', [
            PanelBar('80-100%', 190),
            PanelBar('40-79%', 120, tone: 'yellow'),
            PanelBar('< 20%', 42, tone: 'red'),
          ]),
          PanelSpec('STATUS', [
            PanelBar('ONLINE', 195),
            PanelBar('UPDATE', 50, tone: 'yellow'),
            PanelBar('OFF', 30, tone: 'red'),
          ]),
        ],
      ),
      'pulse': RowsSpec(
        eyebrow: 'MAINT · PULSE',
        title: 'SYSTEM',
        em: 'PULSE',
        heroTag: 'UPTIME',
        heroValue: '99.9%',
        heroTitle: 'API · STORAGE · LATENCY 120 MS',
        heroNote: '6 of 7 core services healthy. Storage experiencing elevated latency.',
        ctaLabel: 'RUN CHECK',
        rows: const [
          ListRowSpec('OK', 'Core API', '120 ms average latency', 'OK', tone: 'green'),
          ListRowSpec('OK', 'Database', '40 ms query p95', 'OK', tone: 'green'),
          ListRowSpec('SLOW', 'Storage', 'Backup bucket timeout warning', 'SLOW', tone: 'yellow'),
          ListRowSpec('BUSY', 'AI analysis', '62% GPU utilization', 'BUSY', tone: 'blue'),
          ListRowSpec('OK', 'Video encoder & CDN', 'All edge nodes healthy', 'OK', tone: 'green'),
        ],
      ),
      'more': MoreSpec(
        eyebrow: 'MAINT · SETTINGS',
        title: 'MORE',
        avatar: 'MT',
        name: 'MAINTENANCE',
        sub: '1 failed · 4 queued · 38 devices',
        tiles: [
          MenuTile('01', 'SETTINGS', 'Worker concurrency & retries', route: 'settings'),
          MenuTile('02', 'ALERTS', 'Pager & threshold rules'),
          MenuTile('03', 'LOGS', 'System & job audit stream'),
          MenuTile('04', 'HELP', 'Infrastructure runbooks'),
        ],
      ),
      'settings': SettingsSpec(eyebrow: 'MAINT · SETTINGS', title: 'SETTINGS'),
    },
  ),
};
