/* RE:PLAY interface languages.
   One dictionary, applied to the rendered DOM: every text node and every
   placeholder / title / aria-label is looked up, so a screen added later is
   translated the moment its words exist here. Arabic view also flips the
   document to RTL (assets/rtl.css mirrors the layout) and swaps the club name
   for its Arabic form. */
(function () {
  const AR = {
    /* nav + shell */
    'HOME': 'الرئيسية', 'TEAMS': 'الفرق', 'MATCHES': 'المباريات', 'ANALYSIS': 'التحليل',
    'COACH': 'المدرب', 'APP': 'التطبيق', 'REQUESTS': 'الطلبات', 'MORE': 'المزيد',
    'CLIPS': 'المقاطع', 'PLAYERS': 'اللاعبون', 'TRAIN': 'التدريب', 'PROGRESS': 'التقدم',
    'ME': 'حسابي', 'CHAT': 'المحادثة', 'REPORTS': 'التقارير', 'INBOX': 'الوارد',
    'JOBS': 'المهام', 'DEVICES': 'الأجهزة', 'PULSE': 'النبض',
    'DEMO': 'تجريبي', 'LIVE': 'مباشر',
    'WORKSPACE': 'مساحة العمل', 'DEMO WORKSPACE': 'مساحة عمل تجريبية',

    /* sign in */
    'RE:PLAY · SIGN IN': 'ري:بلاي · تسجيل الدخول',
    'WELCOME': 'أهلاً بعودتك', 'BACK': 'بعودتك',
    'Your club\u2019s mistakes, cut and ready to review. Sign in to the control room.':
      'أخطاء ناديك، مقطعة وجاهزة للمراجعة. سجّل الدخول إلى غرفة التحكم.',
    "Your club's mistakes, cut and ready to review. Sign in to the control room.":
      'أخطاء ناديك، مقطعة وجاهزة للمراجعة. سجّل الدخول إلى غرفة التحكم.',
    'Email': 'البريد الإلكتروني', 'Password': 'كلمة المرور', 'LOG IN': 'تسجيل الدخول',
    'SIGN IN': 'تسجيل الدخول', 'Forgot Password?': 'نسيت كلمة المرور؟',
    'New to RE:PLAY?': 'جديد على ري:بلاي؟', 'REQUEST AN ACCOUNT': 'اطلب حساباً',
    'Already have an account?': 'لديك حساب بالفعل؟',
    'DEMO ACCOUNTS': 'حسابات تجريبية', 'ADMIN': 'أدمن', 'CLUB': 'نادي',

    /* application */
    'RE:PLAY · ACCESS REQUEST': 'ري:بلاي · طلب وصول',
    'REQUEST': 'طلب', 'ACCESS': 'الوصول',
    'RE:PLAY is invite only. Tell us who you are and an admin approves the account.':
      'ري:بلاي بالدعوة فقط. عرّفنا بنفسك، والأدمن يوافق على الحساب.',
    'Full name': 'الاسم بالكامل', 'Work email': 'بريد العمل', 'Your role': 'دورك',
    'Why do you need access?': 'لماذا تحتاج الوصول؟', 'SEND REQUEST': 'أرسل الطلب',
    'Club manager': 'مدير النادي', 'Analyst': 'محلل', 'Coach': 'مدرب',
    'Player': 'لاعب', 'Support': 'دعم', 'Maint': 'صيانة', 'Admin': 'أدمن', 'Club': 'نادي',
    'Choose a role': 'اختر دوراً',

    /* club dashboard */
    'CLUB · DASHBOARD': 'النادي · اللوحة', 'ADMIN · CONTROL ROOM': 'الأدمن · غرفة التحكم',
    'ADMIN · TEAMS': 'الأدمن · الفرق', 'ADMIN · MATCHES': 'الأدمن · المباريات',
    'ADMIN · ANALYSIS': 'الأدمن · التحليل', 'ADMIN · MORE': 'الأدمن · المزيد',
    'ADMIN · ACCESS REQUESTS': 'الأدمن · طلبات الوصول',
    'CLUB · MATCHES': 'النادي · المباريات', 'CLUB · SETTINGS': 'النادي · الإعدادات',
    'CLUB · SQUADS': 'النادي · الفرق', 'CLUB · REPORTS': 'النادي · التقارير',
    'IMPROVING': 'يتحسّن', 'IS': 'في تحسّن',
    'TODAY': 'اليوم', 'Renewals due': 'تجديدات مستحقة', 'Idle teams': 'فرق متوقفة',
    'Processed': 'تمت معالجته', 'MISTAKES FOUND': 'أخطاء مرصودة',
    '+18% vs last week': '+18% عن الأسبوع الماضي',
    'LIVE FEED': 'آخر الأحداث', 'Wrong pass chosen': 'تمريرة خاطئة',
    'Late press': 'ضغط متأخر', 'Lost his mark': 'فقد رقابته',
    'Shape broke': 'انهيار الشكل', 'Wrong pass': 'تمريرة خاطئة',
    'AI FLAGGED A MISTAKE': 'الذكاء الاصطناعي رصد خطأ',
    'pass chosen': 'التمريرة المختارة', 'best option': 'الخيار الأفضل',
    'ready to send': 'جاهز للإرسال',
    'MATCHES': 'المباريات', 'MISTAKES': 'الأخطاء', 'VR SESSIONS': 'جلسات الواقع الافتراضي',
    'TEAMS': 'الفرق', 'MATCH': 'مباراة', 'SAMPLE': 'عينة',
    'REVIEW FLAGGED CARRY': 'راجع الخطأ المرصود',
    'FLAGGED TRACK': 'اللاعب المرصود', 'REFERENCE PASSING OPTION': 'خيار التمرير المرجعي',

    /* teams */
    'YOUR TEAMS': 'فرقك', 'ALL MY': 'كل', 'TEAM ACTIVITY · DEMO': 'نشاط الفرق · تجريبي',
    'DAILY ACTIVITY · LAST 30 DAYS': 'النشاط اليومي · آخر 30 يوماً',
    'HOURS BY TEAM': 'الساعات حسب الفريق',
    'HIGHEST ACTIVITY IN THE CLUB': 'أعلى نشاط في النادي',
    'Select a bar to see the minutes logged that day.': 'اختر عموداً لعرض دقائق ذلك اليوم.',
    'First team': 'الفريق الأول', 'Senior · Active today': 'الكبار · نشط اليوم',
    'Youth · Active 3 days ago': 'الشباب · نشط قبل 3 أيام',
    'Youth · Active yesterday': 'الشباب · نشط أمس',
    'Youth · Idle 6 days ago': 'الشباب · متوقف منذ 6 أيام',
    '+ ADD TEAM': '+ أضف فريقاً', '+ ADD CLUB': '+ أضف نادياً',

    /* matches */
    'ALL': 'الكل', 'ALL MATCHES': 'كل المباريات', 'NEXT MATCH': 'المباراة القادمة',
    'PREP SESSION': 'جلسة تحضير', 'MATCH REVIEW': 'مراجعة المباراة',
    'League': 'الدوري', 'Cup': 'الكأس',

    /* analysis */
    'BALL OBSERVATIONS BY CLIP TIME': 'مشاهدات الكرة حسب زمن المقطع',
    'BALL OBSERVED': 'كرة مرصودة', 'OBSERVED': 'مرصود', 'INFERRED': 'مستنتج',
    'MISSING': 'مفقود', 'RECONSTRUCTED FRAMES': 'إطارات معاد بناؤها',
    'Reconstruction coverage': 'تغطية إعادة البناء',
    'MISTAKES BY MINUTE': 'الأخطاء حسب الدقيقة',
    'TOP MISTAKE TYPES': 'أكثر أنواع الأخطاء', 'TOP FINDING': 'أهم نتيجة',
    'Across all teams. Most happen after minute 60.': 'في كل الفرق. معظمها بعد الدقيقة 60.',
    'MISTAKES TO FIX · 30 CLIPS': 'أخطاء للإصلاح · 30 مقطعاً',
    'MISTAKES WITH A CLIP · 15 MATCHES': 'أخطاء لها مقطع · 15 مباراة',
    'What to fix': 'ما يجب إصلاحه', 'Fix these': 'أصلح هذه',
    'SEASON': 'الموسم', 'SEASON xG': 'xG الموسم', 'xG LOST': 'xG مفقود',
    'ON TRACK': 'على المسار', 'KEY': 'المفتاح', 'FINDINGS': 'النتائج',
    'PASS': 'تمرير', 'MARK': 'رقابة', 'PRESS': 'ضغط', 'SHAPE': 'شكل',

    /* coach / clips / more */
    'REVIEW': 'مراجعة', 'OPEN': 'افتح', 'OPEN U13': 'افتح U13', 'OPTIONS': 'خيارات',
    'SETTINGS': 'الإعدادات', 'BILLING': 'الفواتير', 'HELP': 'المساعدة', 'PRIVACY': 'الخصوصية',
    'Club preferences & branding': 'تفضيلات النادي وهويته',
    '4 teams · 86 active players': '4 فرق · 86 لاعباً نشطاً',
    '24/7 support desk': 'دعم على مدار الساعة',
    'Data & video permissions': 'صلاحيات البيانات والفيديو',
    'Club workspace · Pro plan': 'مساحة النادي · خطة برو',
    'Sign out': 'تسجيل الخروج', 'Signed out': 'تم تسجيل الخروج',
    'Profile': 'الملف الشخصي', 'Appearance': 'المظهر', 'Light': 'فاتح', 'Dark': 'غامق',
    'Roles & Club Themes': 'الأدوار وثيمات الأندية',
    'Switch Role & Club Theme': 'تغيير الدور وثيم النادي',
    'Switch between all Figma role workspaces, club branding, and Login & Onboarding.':
      'التنقل بين مساحات الأدوار وهوية النادي وشاشة الدخول.',
    'Choose a theme for the current workspace.': 'اختر ثيماً لمساحة العمل الحالية.',
    'Login & Onboarding': 'الدخول والتسجيل', 'Desktop layout': 'نسخة سطح المكتب',
    'RE:PLAY mobile': 'ري:بلاي للجوال', 'Player app': 'تطبيق اللاعب',

    /* admin queue */
    'WHO GETS': 'من يدخل', 'IN': 'إلى ري:بلاي',
    'QUEUE': 'قائمة الانتظار', 'WAITING FOR A DECISION': 'بانتظار قرار',
    'waiting for a decision': 'بانتظار قرار',
    'PENDING': 'قيد الانتظار', 'DECIDED': 'تم البت',
    'APPROVE': 'موافقة', 'REJECT': 'رفض', 'APPROVED': 'مقبول', 'REJECTED': 'مرفوض',
    'Approving a request lets the account in with the role it asked for. Rejecting keeps them out.':
      'الموافقة تُدخل الحساب بالدور المطلوب. الرفض يمنعه من الدخول.',
    'No requests waiting. A new one appears here the moment a club asks for access.':
      'لا طلبات في الانتظار. يظهر الطلب هنا لحظة تقديمه.',

    /* video + review */
    'Original broadcast': 'البث الأصلي', 'Tactical reconstruction': 'إعادة البناء التكتيكي',
    'Full screen': 'ملء الشاشة', 'Play both': 'شغّل الاثنين', 'Close': 'إغلاق',
    'Tactical': 'تكتيكي', 'Third person': 'من الخارج', 'First person': 'من الداخل',
    'Match timeline': 'الخط الزمني للمباراة', 'Review interval': 'فترة المراجعة',
    'Play the return ball': 'مرّر الكرة المرتدة', 'Switch to the far side': 'بدّل للجهة البعيدة',
    'Open the source clip': 'افتح المقطع الأصلي', 'Jump to flagged carry': 'اذهب للخطأ المرصود',
    'RIGHT CHOICE': 'القرار الصحيح', 'better': 'أفضل', 'next': 'التالي', 'six': 'ستة',
    'waiting': 'انتظار', 'REPLAYED': 'أُعيد', 'REPEAT': 'تكرار', 'REPLAY': 'إعادة',
    'RECONSTRUCTED': 'معاد بناؤه', 'FIXED': 'أُصلح', 'FIRST': 'الأول',
    'TRACKS': 'مسارات', 'SESSIONS': 'جلسات', 'NOW': 'الآن', 'NEW': 'جديد',
    '30 DAYS AGO': 'قبل 30 يوماً', 'LAST 30 DAYS': 'آخر 30 يوماً',
    'REPLAY QUEUE': 'قائمة الإعادة', 'Replay queue': 'قائمة الإعادة',
    'Open the additional Admin screens from the Figma file.': 'افتح شاشات الأدمن الإضافية من ملف فيجما.',
    'Preview any Figma role workspace, club branding, or Login & Onboarding screen.':
      'استعرض أي مساحة دور أو هوية نادٍ أو شاشة دخول من فيجما.',
    'Design gallery': 'معرض التصميم', 'Admin extra': 'الأدمن الإضافي',
    'Alerts': 'التنبيهات', 'Three clips': 'ثلاثة مقاطع',
    'The 3 clips in his app': 'المقاطع الثلاثة في تطبيقه',
    'Views and data': 'المشاهدات والبيانات', 'Your season': 'موسمك',
    'Players who replay their mistake repeat it less.': 'اللاعبون الذين يعيدون أخطاءهم يكررونها أقل.',
    '3 players repeat the same mistake': '3 لاعبين يكررون الخطأ نفسه',
    'LATE PRESSING IS THE TOP MISTAKE': 'الضغط المتأخر هو الخطأ الأكثر تكراراً',
    '3 clips ready to review': '3 مقاطع جاهزة للمراجعة',
    'clips ready to review': 'مقاطع جاهزة للمراجعة',
    'flagged · match 15': 'مرصودة · المباراة 15',
    'mistakes · season': 'خطأ · الموسم',
    'CLIPS FROM HAZEM SALEM · 1 QUESTION EACH': 'مقاطع من حازم سالم · سؤال لكل مقطع',
    'Wrong passes per match': 'التمريرات الخاطئة في المباراة',
    'Ball watching': 'مشاهدة الكرة', 'Slow recovery': 'عودة بطيئة',
    'Fixed in MR is going up': 'الإصلاح في المراجعة يتقدم',
    '24h': '24 ساعة', '48h': '48 ساعة', '31h': '31 ساعة', '9h': '9 ساعات',
    'Recorded camera views': 'زوايا الكاميرا المسجلة',
    'Recorded tactical reconstruction': 'إعادة البناء التكتيكي المسجلة',
    'Sample match broadcast': 'بث مباراة تجريبي',
    'Compare the broadcast and 3D recordings': 'قارن البث بإعادة البناء ثلاثية الأبعاد',
    'Explore ball samples by interval': 'استعرض مشاهدات الكرة حسب الفترة',
    'Ball observations by clip interval': 'مشاهدات الكرة حسب فترة المقطع',
    'Main navigation': 'التنقل الرئيسي', 'Workspace role': 'دور مساحة العمل',
    'Source frame timing · 30 s': 'توقيت الإطارات المصدرية · 30 ثانية',
    'This recording is unavailable. Check this site\u2019s media folder or choose another camera.':
      'هذا التسجيل غير متاح. تحقق من مجلد الوسائط أو اختر كاميرا أخرى.',
    "This recording is unavailable. Check this site's media folder or choose another camera.":
      'هذا التسجيل غير متاح. تحقق من مجلد الوسائط أو اختر كاميرا أخرى.',
    'Source video unavailable. Add sample_match_source.mp4 to this site\u2019s media folder.':
      'الفيديو الأصلي غير متاح. أضف sample_match_source.mp4 إلى مجلد الوسائط.',
    'Club activity is demo data. Added clubs and activity stay in this browser. Match review uses the bundled reconstruction.':
      'نشاط النادي بيانات تجريبية. الأندية والنشاط المضافان يبقيان في هذا المتصفح. مراجعة المباراة تستخدم إعادة البناء المرفقة.',

    'last 7 days': 'آخر 7 أيام', 'Sample data': 'بيانات تجريبية',
    'MR SESSIONS': 'جلسات المراجعة', 'VR SESSIONS': 'جلسات المراجعة', 'EVERY MISTAKE': 'كل خطأ', 'IS A LESSON': 'درس',
    'This month': 'هذا الشهر', 'SAMPLE DATA': 'بيانات تجريبية',
    'Control room': 'غرفة التحكم', 'Season': 'الموسم', 'Team': 'الفريق',
    'Session': 'جلسة', 'Clip': 'مقطع', 'Clips': 'مقاطع', 'View': 'عرض',
    'Open': 'افتح', 'Back': 'رجوع', 'Next': 'التالي', 'Previous': 'السابق',
    'Search': 'بحث', 'Filter': 'تصفية', 'All': 'الكل', 'None': 'لا شيء',
    'Yes': 'نعم', 'No': 'لا', 'Cancel': 'إلغاء', 'Save': 'حفظ', 'Send': 'إرسال',
    'Loading': 'جارٍ التحميل', 'No data': 'لا توجد بيانات',

    /* data that carries words */
    'Mariam Saad': 'مريم سعد', 'Hazem Adel': 'حازم عادل', 'Nour Hassan': 'نور حسن',
    'Ahmed Selim': 'أحمد سليم', 'Hassan Kamal': 'حسن كمال', 'Karim Fouad': 'كريم فؤاد',
    'Omar Tarek': 'عمر طارق', 'Youssef Hany': 'يوسف هاني',
    'U13': 'تحت 13', 'U15': 'تحت 15', 'U18': 'تحت 18',
    'PYRAMIDS': 'بيراميدز', 'Delta Academy': 'أكاديمية دلتا', 'El Shams': 'الشمس',
    'El Entag': 'الإنتاج', 'Maadi': 'المعادي', 'Nasr': 'النصر', 'Ismaily': 'الإسماعيلي',
    'Heliopolis': 'هليوبوليس', 'Zamalek': 'الزمالك',
    'Video analysis for the U18 side': 'تحليل فيديو لفريق تحت 18',
    'WHAT YOU SHOULD KNOW': 'ما يجب أن تعرفه', 'What you should know': 'ما يجب أن تعرفه',
    'WHAT YOU': 'ما يجب أن', 'SHOULD KNOW': 'تعرفه', 'What you': 'ما يجب أن', 'Should know': 'تعرفه',
    'U13 barely used the app': 'فريق U13 بالكاد استخدم التطبيق',
    '#4, #6 and #8 across two teams, 4+ times each.': '#4 و#6 و#8 في فريقين، 4+ مرات لكل منهم.',
    'MR': 'مراجعة',
    'RE:PLAY Default': 'افتراضي RE:PLAY', 'RE:PLAY DEFAULT': 'افتراضي RE:PLAY',
    'Nile FC (Emerald)': 'الأهلي (زمردي)', 'NILE FC (EMERALD)': 'الأهلي (زمردي)',
    'El Zohour (Crimson)': 'الزهور (قرمزي)', 'EL ZOHOUR (CRIMSON)': 'الزهور (قرمزي)',
    'El Shams': 'الشمس', 'EL SHAMS': 'الشمس', 'Delta Academy': 'أكاديمية دلتا',
    'Pyramids': 'بيراميدز', 'PYRAMIDS': 'بيراميدز', 'ENPPI': 'إنبي', 'Smouha': 'سموحة',
    'SENIOR · Active today': 'الكبار · نشط اليوم', 'SENIOR · ACTIVE TODAY': 'الكبار · نشط اليوم',
    'YOUTH · ACTIVE YESTERDAY': 'شباب · نشط أمس', 'YOUTH · Active yesterday': 'شباب · نشط أمس',
    'YOUTH · ACTIVE 3 DAYS AGO': 'شباب · نشط منذ 3 أيام', 'YOUTH · Active 3 days ago': 'شباب · نشط منذ 3 أيام',
    'YOUTH · IDLE 6 DAYS': 'شباب · متوقف 6 أيام', 'YOUTH · Idle 6 days': 'شباب · متوقف 6 أيام',
    'YOUTH · ACTIVE TODAY': 'شباب · نشط اليوم',

  };
  /* admin screens and the club pages: the words that were still English */
  Object.assign(AR, {
    'MY': 'كل', 'MY TEAMS': 'كل الفرق', 'MY PLAYERS': 'كل اللاعبين',
    'SOURCE COVERAGE': 'تغطية المصدر',
    'COACH WORKSPACE': 'مساحة المدرب',
    'Coach Home, Analysis and Player, plus the player app home. Same sample data as the rest of the workspace.':
      'شاشة المدرب، التحليل، واللاعب، بالإضافة إلى تطبيق اللاعب. نفس البيانات التجريبية كباقي المساحة.',
    '4 teams · 86 players · 112h logged in 30 days · Demo workspace':
      '4 فرق · 86 لاعباً · 112 ساعة خلال 30 يوماً · مساحة تجريبية',
    'Observed across 750 source frames': 'مرصودة عبر 750 إطار من المصدر',
  });


  /* the club names are not translated, they are two names for one club */
  const AR_NAMES = {
    'Al Ahly SC': 'الأهلي', 'AL AHLY SC': 'الأهلي',
    'El Zohour SC': 'الزهور', 'EL ZOHOUR SC': 'الزهور',
    'Club': 'النادي', 'CLUB': 'النادي',
  };

  const PATTERNS = [
    [/^ASKED (\d{1,2}) (\w{3}) · (\d{1,2}:\d{2})$/, (m) => `طُلب ${m[1]} ${AR_MONTH[m[2]] || m[2]} · ${m[3]}`],
    [/^(\d+) to (\d+) seconds: (\d+) observed frames$/, (m) => `من ${m[1]} إلى ${m[2]} ثانية: ${m[3]} إطاراً مرصوداً`],
    [/^(\d+) s–(\d+) s · (\d+) observed · (\d+) inferred · (\d+) missing$/, (m) => `${m[1]}–${m[2]} ث · ${m[3]} مرصود · ${m[4]} مستنتج · ${m[5]} مفقود`],
    [/^(\d+) days to kick off\. Prep session and 3D match review ready\.$/, (m) => `باقي ${m[1]} أيام على المباراة. جلسة التحضير ومراجعة ثلاثية الأبعاد جاهزة.`],
    [/^(\d+)% observed$/, (m) => `${m[1]}% مرصود`],
    [/^(\d+) players · Idle (\d+) days ago · Demo team$/, (m) => `${m[1]} لاعباً · متوقف منذ ${m[2]} أيام · فريق تجريبي`],
    [/^(\d+) teams · (\d+) active players$/, (m) => `${m[1]} فرق · ${m[2]} لاعباً نشطاً`],
    [/^(\d+) teams · (\d+) players · (\d+)h worked this month$/, (m) => `${m[1]} فرق · ${m[2]} لاعباً · ${m[3]} ساعة هذا الشهر`],
    [/^Signed in as (.+)$/, (m) => `مسجّل الدخول باسم ${m[1]}`],
    [/^AI FLAGGED A MISTAKE · (.+)$/, (m) => `الذكاء الاصطناعي رصد خطأ · ${m[1]}`],
    [/^(\d+)h logged across (\d+) players\.$/, (m) => `${m[1]} ساعة مسجّلة عبر ${m[2]} لاعباً`],
    [/^(\d+)h this month vs (\d+)h for (U\d+)\.$/, (m) => `${m[1]} ساعة هذا الشهر مقابل ${m[2]} ساعة لـ ${m[3]}`],
    [/^(\d+) DAYS$/, (m) => `${m[1]} أيام`],
    [/^(.+?) vs (.+)$/, (m) => {
      const a = AR_NAMES[m[1]] || AR[m[1]] || m[1];
      const b = AR_NAMES[m[2]] || AR[m[2]] || m[2];
      if (a === m[1] && b === m[2]) return null;
      return `${a} ضد ${b}`;
    }],
    [/^(.{1,60}?) · (.+)$/, (m) => {
      const a = AR[m[1]] || AR_NAMES[m[1]] || m[1];
      const b = AR[m[2]] || AR_NAMES[m[2]] || m[2];
      if (a === m[1] && b === m[2]) return null;
      return `${a} · ${b}`;
    }],

  ];
  /* UI A. Its screens are built from templates, so a sentence sometimes reaches
     the DOM in pieces (a title and its accent word are separate elements): both
     pieces are here and they keep their order. */
  Object.assign(AR, {
    /* shell, sign-in */
    'Skip to content': 'تخطَّ إلى المحتوى',
    'Connected': 'متصل', 'Offline': 'غير متصل', 'Bundled match': 'المباراة المرفقة',
    'Serving from this machine': 'يعمل من هذا الجهاز', 'Switch language': 'تغيير اللغة',
    'WELCOME BACK': 'أهلاً بعودتك', 'Sign in': 'تسجيل الدخول',
    'Sign in to manage users, or continue with the matches on this computer.':
      'سجّل الدخول لإدارة المستخدمين، أو تابع بالمباريات الموجودة على هذا الجهاز.',
    'Continue without an account': 'المتابعة بدون حساب',
    'Email or password is wrong.': 'البريد الإلكتروني أو كلمة المرور غير صحيحة.',
    'Your request is still under review.': 'طلبك لا يزال قيد المراجعة.',
    'This request was not approved.': 'لم تتم الموافقة على هذا الطلب.',
    'No review session open': 'لا توجد جلسة مراجعة مفتوحة',
    'Review session': 'جلسة مراجعة', 'saved': 'محفوظة', 'saving…': 'جارٍ الحفظ…',
    'not saved, retrying': 'لم تُحفظ، إعادة المحاولة', 'not saved': 'لم تُحفظ',
    'Alerts': 'التنبيهات', 'waiting': 'بالانتظار', 'Users': 'المستخدمون',
    'Help': 'المساعدة', 'Settings': 'الإعدادات', 'Billing': 'الفواتير', 'Audit': 'السجل',
    'Profile': 'الملف', 'Sessions': 'الجلسات', 'More': 'المزيد',
    'Home': 'الرئيسية', 'Teams': 'الفرق', 'Matches': 'المباريات', 'Analysis': 'التحليل',

    /* home */
    'Every mistake is a': 'كل خطأ', 'lesson': 'درس',
    'Flagged decisions': 'قرارات مرصودة', 'Review sessions': 'جلسات المراجعة',
    'Flagged moment': 'اللحظة المرصودة', 'carry chosen': 'الاختيار: الاستحواذ',
    'best option': 'الخيار الأفضل', 'pass to P': 'تمريرة إلى P',
    'open this moment': 'افتح هذه اللحظة', 'review': 'مراجعة',
    'Positioning candidates': 'مرشحو التمركز', 'the clip': 'المقطع',
    'Off-ball positions the model scored as clear mistakes. Not yet validated by a person.':
      'تمركزات بدون كرة صنّفها النموذج كأخطاء واضحة. لم يتحقق منها إنسان بعد.',
    'Positioning candidates per five seconds': 'مرشحو التمركز لكل خمس ثوانٍ',
    'To do': 'المطلوب', 'To review': 'للمراجعة', 'Processing': 'قيد المعالجة', 'Ready': 'جاهزة',
    'Candidate mistake': 'خطأ مرشح', 'Sample match': 'مباراة العينة',
    'Sample match review': 'مراجعة مباراة العينة', 'Demo activity': 'نشاط تجريبي',

    /* teams */
    'All teams': 'كل الفرق', 'by time logged': 'بحسب الوقت المسجل', 'time logged': 'الوقت المسجل',
    'Level': 'المستوى', 'Players': 'اللاعبون', 'Hours, 30 days': 'الساعات، ٣٠ يوماً',
    'Last active': 'آخر نشاط', 'Activity': 'النشاط', 'Senior': 'الفريق الأول', 'Youth': 'شباب',
    'Active today': 'نشط اليوم', 'Active yesterday': 'نشط أمس', 'days ago': 'أيام مضت',
    'Idle': 'متوقف', 'Active': 'نشط', 'Needs attention': 'يحتاج انتباه',
    'has gone quiet': 'توقف عن النشاط', 'against': 'مقابل',
    'in 30 days': 'في ٣٠ يوماً', 'Logged in': 'مسجل', 'Add a': 'أضف', 'club': 'نادياً',
    'Add club': 'إضافة نادٍ', 'players': 'لاعبين', 'Already in your account': 'موجود في حسابك',
    'Time and': 'الوقت', 'progress': 'والتقدم', 'Remove team': 'حذف الفريق',
    'Matches uploaded': 'مباريات مرفوعة', 'Hours per week': 'الساعات أسبوعياً',
    'last': 'آخر', 'weeks': 'أسابيع', 'This week': 'هذا الأسبوع',
    'Minutes per day': 'الدقائق يومياً', 'choose a day to edit it': 'اختر يوماً لتعديله',
    'Save minutes': 'حفظ الدقائق', 'Daily minutes': 'الدقائق اليومية', 'minutes': 'دقيقة',
    'Upload a match': 'ارفع مباراة', 'ago': 'مضت',

    /* matches */
    'Upload and': 'ارفع', 'review.': 'وراجع', 'Uploaded this month': 'مرفوعة هذا الشهر',
    'Processing now': 'قيد المعالجة الآن', 'Failed, needs retry': 'فشلت، تحتاج إعادة محاولة',
    'Upload match video': 'ارفع فيديو مباراة', 'Drag a file here, or pick one': 'اسحب ملفاً هنا، أو اختر ملفاً',
    'Match name': 'اسم المباراة', 'Team': 'الفريق', 'Competition': 'المسابقة',
    'No team': 'بدون فريق', 'Upload': 'رفع', 'Cancel upload': 'إلغاء الرفع',
    'Upload only video you have the right to use. It stays on this computer.':
      'ارفع فقط فيديو تملك حق استخدامه. يبقى على هذا الجهاز.',
    'Uploading needs the RE:PLAY server on a machine with the pipeline. This published copy can review the bundled match.':
      'الرفع يحتاج سيرفر RE:PLAY على جهاز به خط المعالجة. هذه النسخة المنشورة تراجع المباراة المرفقة فقط.',
    'Recent': 'الأحدث', 'All': 'الكل', 'Video only': 'فيديو فقط', 'Failed': 'فشلت',
    'Bundled pipeline run': 'تشغيل خط المعالجة المرفق', 'Rename session': 'تغيير اسم الجلسة',
    'New session': 'جلسة جديدة', 'Cancel': 'إلغاء', 'Retry': 'إعادة المحاولة',
    'Rename': 'تغيير الاسم', 'Delete': 'حذف', 'Archive': 'أرشفة', 'Continue': 'متابعة',
    'Choose a match': 'اختر مباراة', 'Archived': 'مؤرشفة', 'Saved sessions': 'الجلسات المحفوظة',

    /* review */
    'Tactical map': 'الخريطة التكتيكية', 'Boxes': 'الإطارات', 'Numbers': 'الأرقام',
    'Path': 'المسار', 'Heatmap': 'الخريطة الحرارية', 'Broadcast': 'البث',
    'Third person': 'شخص ثالث', 'First person': 'شخص أول', 'Full screen': 'شاشة كاملة',
    'Exit full screen': 'خروج من الشاشة الكاملة', 'seen': 'مرصود', 'estimated': 'مقدّر',
    'Play': 'تشغيل', 'Pause': 'إيقاف', 'Speed': 'السرعة', 'Moments': 'اللحظات',
    'Notes': 'الملاحظات', 'Note at': 'ملاحظة عند', 'Add note': 'أضف ملاحظة',
    'No notes yet.': 'لا ملاحظات بعد.', 'Decision': 'القرار', 'Coach verdict': 'حكم المدرب',
    'Confirm': 'تأكيد', 'Reject': 'رفض', 'Needs evidence': 'يحتاج دليلاً', 'Clear': 'مسح',
    'This stays a candidate until a coach decides.': 'يبقى مرشحاً حتى يقرر المدرب.',
    'What should the player see here?': 'ماذا يرى اللاعب هنا؟',
    'Not enough evidence': 'دليل غير كافٍ', 'Not assessed': 'لم يُقيَّم',
    'Drive': 'استحواذ', 'Pass': 'تمريرة', 'High pass': 'تمريرة طويلة', 'drive': 'استحواذ',
    'pass': 'تمريرة', 'Reconstruction view': 'عرض إعادة البناء', 'Overlays': 'الطبقات',
    'Broadcast video': 'فيديو البث', 'Previous frame': 'الإطار السابق', 'Next frame': 'الإطار التالي',
    'Choose a moment to see what the analysis found.': 'اختر لحظة لعرض ما وجده التحليل.',
    'tracker IDs': 'معرّفات التتبع', 'not names': 'وليست أسماء',

    /* analysis */
    'Space': 'مساحة', 'Support': 'دعم', 'Lane': 'ممر', 'Press': 'ضغط',
    'Compact': 'تقارب', 'Cover': 'تغطية',
    'Positioning candidates by type': 'مرشحو التمركز بحسب النوع',
    'Positioning episodes': 'حالات التمركز', 'clear candidates': 'مرشح واضح',
    'waiting for validation': 'بانتظار التحقق', 'Type': 'النوع', 'All types': 'كل الأنواع',
    'Attacking space occupation': 'شغل المساحات الهجومية', 'Attacking support': 'الدعم الهجومي',
    'Pressure access': 'الوصول تحت الضغط', 'Lane obstruction': 'إعاقة الممر',
    'All players': 'كل اللاعبين', 'When': 'متى', 'Lasted': 'استمرت',
    'Better spot scored': 'البديل الأفضل', 'Watch': 'شاهد', 'Team a': 'الفريق أ', 'Team b': 'الفريق ب',
    'Most positioning was fine': 'أغلب التمركز كان سليماً',
    'Positioning': 'التمركز', 'Match intelligence': 'ذكاء المباراة',
  });

  Object.assign(AR, {
    /* review, split sentences and the add-club flow */
    'Review': 'مراجعة', 'Theme': 'المظهر', 'Not available': 'غير متاح', 'Summary': 'الملخص',
    'best option': 'الخيار الأفضل', 'pass to P': 'تمريرة إلى P', 'the clip': 'المقطع',
    'Pitch at': 'الملعب عند', 'carried the ball': 'استحوذ على الكرة',
    'the best scored option was a pass to P': 'أفضل خيار مسجّل كان تمريرة إلى P',
    'Positioning candidates per five seconds': 'مرشحو التمركز لكل خمس ثوانٍ',
    'has gone quiet': 'توقف عن النشاط', 'against': 'مقابل', 'days ago': 'أيام مضت',
    'for First team. Idle': 'مقابل الفريق الأول. متوقف', 'days ago.': 'أيام مضت.',
    'last': 'آخر', 'weeks': 'أسابيع', 'ago': 'مضت', 'min': 'د', 'minutes': 'دقيقة',
    'matches for this team yet': 'مباريات لهذا الفريق بعد',
    'No matches for this team yet': 'لا مباريات لهذا الفريق بعد',
    'Pick this team when you upload a video and it will show here.':
      'اختر هذا الفريق عند رفع فيديو وسيظهر هنا.',
    'Hours per week': 'الساعات أسبوعياً', 'This week': 'هذا الأسبوع',
    'Dec': 'ديسمبر', 'Nov': 'نوفمبر', 'Jan': 'يناير', 'Feb': 'فبراير', 'Mar': 'مارس',
    'Apr': 'أبريل', 'May': 'مايو', 'Jun': 'يونيو', 'Jul': 'يوليو', 'Aug': 'أغسطس',
    'Sep': 'سبتمبر', 'Oct': 'أكتوبر',
    'Continent': 'القارة', 'Country': 'الدولة', 'League': 'الدوري', 'Club name': 'اسم النادي',
    'Africa': 'أفريقيا', 'Europe': 'أوروبا', 'Asia': 'آسيا', 'South America': 'أمريكا الجنوبية',
    'Egypt': 'مصر', 'Morocco': 'المغرب', 'Tunisia': 'تونس', 'Algeria': 'الجزائر',
    'Premier League': 'الدوري الممتاز', 'Second Division': 'الدوري الثاني',
    'Youth League': 'دوري الشباب', 'Included with RE': 'مشمول مع RE',
    'Main': 'التنقل الرئيسي', 'PLAY needs JavaScript.': 'RE:PLAY يحتاج JavaScript.',
    'PLAY home': 'الصفحة الرئيسية لـ RE:PLAY', 'PLAY': 'RE:PLAY',
    'Logged in': 'مسجل', 'days': 'أيام', 'teams': 'فرق', 'waiting': 'بالانتظار',
  });

  /* Sentences both interfaces build around a number or a name: the pieces never
     reach the DOM on their own. */
  const STATUS_AR = { 'saved': 'محفوظة', 'saving…': 'جارٍ الحفظ…', 'not saved, retrying': 'لم تُحفظ، إعادة المحاولة', 'not saved': 'لم تُحفظ' };
  PATTERNS.push(
    [/^(.+), (saved|saving…|not saved, retrying|not saved)$/, m => `${translateWords(m[1])}، ${STATUS_AR[m[2]]}`],
    [/^(.+), (\d+) waiting$/, m => `${translateWords(m[1])}، ${m[2]} بالانتظار`],
    [/^best option: pass to (P\d+)$/, m => `الخيار الأفضل: تمريرة إلى ${m[1]}`],
    [/^pass to (P\d+)$/, m => `تمريرة إلى ${m[1]}`],
    [/^by (\d+) s of the clip$/, m => `خلال ${m[1]} ث من المقطع`],
    [/^Pitch at ([\d.]+) s\. (.+) carried the ball, the best scored option was a pass to (P\d+)\.$/,
      m => `الملعب عند ${m[1]} ث. ${m[2]} استحوذ على الكرة، وأفضل خيار مسجّل كان تمريرة إلى ${m[3]}.`],
    [/^for (.+)\. Idle (\d+) days ago\.$/, m => `مقابل ${m[1]}. متوقف منذ ${m[2]} أيام.`],
    [/^(Active|Idle) (\d+) days ago$/, m => `${m[1] === 'Active' ? 'نشط' : 'متوقف'} منذ ${m[2]} أيام`],
    [/^Active today$/, () => 'نشط اليوم'],
    [/^Active yesterday$/, () => 'نشط أمس'],
    [/^(\d+) matches? for this team yet$/, m => `${m[1]} مباراة لهذا الفريق حتى الآن`],
    [/^(\d+) of (\d+) frames have an observed ball position\.$/, m => `${m[1]} من ${m[2]} إطار فيها موضع كرة مرصود.`],
    [/^At ([\d.]+) s, (\d+) notes?\. Last used (.+)$/, m => `عند ${m[1]} ث، ${m[2]} ملاحظة. آخر استخدام ${m[3]}`],
    [/^(\d+) min$/, m => `${m[1]} دقيقة`],
    [/^(\d+) players?$/, m => `${m[1]} لاعب`],
    [/^(\d+) teams?$/, m => `${m[1]} فريق`],
    [/^(\d+) days?$/, m => `${m[1]} يوم`],
    [/^(.+) v (.+)$/, m => `${m[1]} ضد ${m[2]}`],
  );

  Object.assign(AR, {
    'Sample match review': 'مراجعة مباراة العينة', 'saved': 'محفوظة',
    'Teams to follow': 'فرق للمتابعة', 'Women': 'نساء', 'Add': 'إضافة',
    'Included with RE': 'مشمول مع RE', 'PLAY': 'RE:PLAY', 'Club name': 'اسم النادي',
    'The club list is the sample from the design. The repository has no clubs database':
      'قائمة الأندية عينة من التصميم. لا توجد قاعدة بيانات أندية في المستودع',
    'type any other club by name.': 'اكتب أي نادٍ آخر بالاسم.',
    'First team v Giza United': 'الفريق الأول ضد جيزة يونايتد',
    'Nile FC': 'نادي النيل', 'Giza United': 'جيزة يونايتد', 'Cairo FC': 'نادي القاهرة', 'Suez SC': 'السويس',
    'Next fixture': 'المباراة القادمة', 'Recent results': 'أحدث النتائج',
    'SportScore does not know this club. The club list is the sample from the design.':
      'SportScore لا يعرف هذا النادي. قائمة الأندية عينة من التصميم.',
    'From SportScore, the same source UI B reads. Times are Cairo time.':
      'من SportScore، نفس المصدر الذي يقرأه UI B. التوقيت بتوقيت القاهرة.',
    'Open a result for the line-up, the table and the head-to-head.':
      'افتح نتيجة لعرض التشكيل والجدول والمواجهات السابقة.',
    'Line-up': 'التشكيل', 'Table': 'الجدول', 'Head to head': 'المواجهات السابقة',
    'Match': 'مباراة', 'Close': 'إغلاق', 'Player': 'اللاعب', 'Pos': 'المركز',
    'No line-up in SportScore for this match.': 'لا تشكيل في SportScore لهذه المباراة.',
    'SportScore has no table for this competition.': 'لا جدول في SportScore لهذه المسابقة.',
    'SportScore has no earlier meetings on file.': 'لا مواجهات سابقة محفوظة في SportScore.',
    'Reading the match from SportScore…': 'جارٍ قراءة المباراة من SportScore…',
  });

  /* The screens past the dashboard: More, Settings, Audit, Users, Billing,
     Profile, Help and Alerts. Titles arrive in two pieces (a plain word and its
     accent word), so both pieces are here. */
  Object.assign(AR, {
    'Your saved place': 'مكانك المحفوظ', 'view and notes': 'العرض والملاحظات',
    'Accounts and access requests': 'الحسابات وطلبات الوصول',
    'playback and alerts': 'التشغيل والتنبيهات',
    'Audit log': 'سجل التغييرات', 'What changed and when': 'ما تغيّر ومتى',
    'Plans and billing': 'الخطط والفواتير', 'Not connected yet': 'غير متصل بعد',
    'Shortcuts and what the colours mean': 'الاختصارات ومعاني الألوان',
    'Switch to UI B': 'التبديل إلى UI B', 'Same matches': 'نفس المباريات',
    'same session': 'ونفس الجلسة', 'other design': 'تصميم آخر',
    'Leave workspace': 'الخروج من مساحة العمل',
    'RE:PLAY needs JavaScript.': 'RE:PLAY يحتاج JavaScript.', 'RE:PLAY home': 'الصفحة الرئيسية لـ RE:PLAY',
    'Security and': 'الأمان', 'Preferences': 'والتفضيلات',
    'Also with the T key': 'أيضاً بالمفتاح T', 'Play when a match opens': 'التشغيل عند فتح مباراة',
    'Start from your saved place': 'البدء من مكانك المحفوظ', 'Animations': 'الحركات',
    'Turn off to keep the screen still': 'أوقفها لتثبيت الشاشة',
    'Count failed uploads as alerts': 'احتساب الرفع الفاشل تنبيهاً', 'Shown on the bell': 'يظهر على الجرس',
    'Language': 'اللغة', 'English. Arabic is available in UI B.': 'الإنجليزية. العربية متاحة في UI B.',
    'Open Arabic': 'افتح العربية', 'Security': 'الأمان',
    'Who can reach this server': 'من يمكنه الوصول إلى هذا السيرفر',
    'Only this computer. It refuses requests from other sites.':
      'هذا الجهاز فقط. يرفض الطلبات من مواقع أخرى.',
    'Match video': 'فيديو المباراة', 'Stored in data': 'محفوظ في data',
    'app on this computer': 'app على هذا الجهاز', 'not encrypted.': 'غير مشفّر.',
    'Two-factor sign-in': 'التحقق بخطوتين', 'the design. Not built.': 'في التصميم. غير مبني.',
    'Automatic sign-out': 'تسجيل خروج تلقائي',
    'log': 'السجل', 'Export log': 'تصدير السجل', 'Session started': 'بدأت الجلسة',
    'today': 'اليوم', 'Who can do': 'من يمكنه', 'what': 'ماذا يفعل',
    'Sign in as an admin to see accounts': 'سجّل الدخول كأدمن لعرض الحسابات',
    'Accounts live in the project’s Supabase database': 'الحسابات في قاعدة Supabase الخاصة بالمشروع',
    'not on this computer.': 'وليست على هذا الجهاز.',
    'Plans and': 'الخطط', 'renewals': 'والتجديدات',
    'Billing is not connected': 'الفواتير غير متصلة', 'RE:PLAY has no payment system yet': 'RE:PLAY ليس به نظام دفع بعد',
    'there is no revenue': 'ولا توجد إيرادات', 'renewal or invoice to show.': 'أو تجديد أو فاتورة لعرضها.',
    'Example plans from the design': 'خطط تجريبية من التصميم', 'Academy': 'أكاديمية',
    'team': 'فريق', 'teams': 'فرق', 'matches': 'مباريات', 'Pro': 'برو',
    'Unlimited teams': 'فرق غير محدودة',
    'Example prices only. Nothing here can be bought.': 'أسعار تجريبية فقط. لا شيء هنا قابل للشراء.',
    'Account': 'الحساب', 'profile': 'والملف', 'Your name': 'اسمك',
    'Shown on your notes and verdicts.': 'يظهر على ملاحظاتك وأحكامك.', 'Name': 'الاسم',
    'Save name': 'حفظ الاسم',
    'You are using this computer’s workspace without an account. Sign in to manage users.':
      'تستخدم مساحة العمل على هذا الجهاز بدون حساب. سجّل الدخول لإدارة المستخدمين.',
    'Need': 'تحتاج', 'help': 'مساعدة؟', 'Reading the pitch': 'قراءة الملعب',
    'Solid circle': 'دائرة ممتلئة', 'The player was seen in that frame.': 'اللاعب رُصد في هذا الإطار.',
    'Hollow circle': 'دائرة مفرغة', 'The position was estimated between two sightings.':
      'الموضع مُقدَّر بين رصدتين.', 'circle': 'دائرة',
    'There was no reliable position': 'لا يوجد موضع موثوق', 'none is drawn.': 'لا يُرسم شيء.',
    'Yellow and red': 'الأصفر والأحمر', 'The two teams': 'الفريقان',
    'grouped by kit colour. P': 'مجمّعون بحسب لون الطقم. P', 'tracker ID': 'معرّف التتبع',
    'not a shirt number.': 'وليس رقم القميص.',
    'The model’s opinion. A coach confirms or rejects it.': 'رأي النموذج. المدرب يؤكده أو يرفضه.',
    'Keyboard': 'لوحة المفاتيح', 'Play or pause': 'تشغيل أو إيقاف',
    'Left and right arrows': 'السهمان الأيمن والأيسر', 'One frame back or forward': 'إطار للخلف أو للأمام',
    'Dark or light theme': 'مظهر داكن أو فاتح', 'This computer': 'هذا الجهاز', 'Server': 'السيرفر',
    'Version': 'الإصدار', 'dev': 'تطوير', 'Running': 'يعمل', 'viewer': 'العارض',
    'Run npm ci and npm run build in viewer': 'شغّل npm ci و npm run build في viewer',
    'tactical-': 'tactical-', 'Not built': 'غير مبني', 'Player tracking': 'تتبع اللاعبين',
    'Model weights are not on this computer': 'أوزان النموذج ليست على هذا الجهاز',
    'alerts': 'التنبيهات', 'drive to review': 'استحواذ للمراجعة',
  });

  const AR_MONTH = { JAN: 'يناير', FEB: 'فبراير', MAR: 'مارس', APR: 'أبريل', MAY: 'مايو', JUN: 'يونيو',
    JUL: 'يوليو', AUG: 'أغسطس', SEP: 'سبتمبر', OCT: 'أكتوبر', NOV: 'نوفمبر', DEC: 'ديسمبر',
    Jan: 'يناير', Feb: 'فبراير', Mar: 'مارس', Apr: 'أبريل', May: 'مايو', Jun: 'يونيو',
    Jul: 'يوليو', Aug: 'أغسطس', Sep: 'سبتمبر', Oct: 'أكتوبر', Nov: 'نوفمبر', Dec: 'ديسمبر' };

  /* every language lives in this map; Arabic is the one that was here first and
     keeps its word-level patterns, the rest are phrase dictionaries registered
     by shared/i18n-langs.js */
  const DICTS = { ar: AR };
  const RTL = { ar: true };
  const META = { en: { name: 'English', english: 'English', flag: 'gb-eng' }, ar: { name: 'العربية', english: 'Arabic', flag: 'eg' } };

  function addDict(code, dict, meta) {
    if (!code || code === 'en') return;
    DICTS[code] = Object.assign(DICTS[code] || {}, dict || {});
    if (meta) META[code] = Object.assign(META[code] || {}, meta);
  }

  let lang = 'en';

  const SHELL_NAMES = ['NILE FC', 'Nile FC'];

  /* numbers, ranges, scores, times and percentages read left to right even
     inside an Arabic line: isolate them so "21 → 92" never mirrors to "92 → 21" */
  const BIDI = /(\d+(?:[.,]\d+)?\s*(?:→|←|↔|—|–|-|to)\s*\d+(?:[.,]\d+)?)|(\d{1,3}:\d{2})|([+-]\d+(?:[.,]\d+)?\s*%)|(\d+(?:[.,]\d+)?\s*%)/g;
  const isolate = (s) => s.replace(BIDI, (m) => `\u2066${m}\u2069`);

  function translate(raw) {
    if (lang === 'en') return raw;
    if (lang === 'ar') return isolate(translateWords(raw));
    const D = DICTS[lang];
    if (!D) return raw;
    const key = String(raw || '').trim();
    if (!key) return raw;
    const hit = D[key] || D[key.toUpperCase()] || D[key.toLowerCase()];
    if (hit) return raw.replace(key, hit);
    /* a label the page builds at runtime - "NEXT MATCH · English Premier League",
       "Their last four results →" - is translated piece by piece, so the words
       around the data still speak the chosen language */
    for (const joiner of [' · ', ' → ', ' — ']) {
      const parts = key.split(joiner);
      if (parts.length < 2) continue;
      const mapped = parts.map(part => {
        const trimmed = part.trim();
        return D[trimmed] || D[trimmed.toUpperCase()] || trimmed;
      });
      if (mapped.some((part, index) => part !== parts[index].trim())) {
        return raw.replace(key, mapped.join(joiner));
      }
    }
    return raw;
  }

  function translateWords(raw) {
    if (lang !== 'ar') return raw;
    const s = raw.trim();
    if (!s) return raw;
    const club = window.replayClub;
    if (club && club.nameAr && SHELL_NAMES.includes(s)) return raw.replace(s, club.nameAr);
    if (club && club.nameAr && s === club.name) return raw.replace(s, club.nameAr);
    if (AR[s]) return raw.replace(s, AR[s]);
    if (AR_NAMES[s]) return raw.replace(s, AR_NAMES[s]);
    if (AR[s.toUpperCase()]) return raw.replace(s, AR[s.toUpperCase()]);
    if (AR_NAMES[s.toUpperCase()]) return raw.replace(s, AR_NAMES[s.toUpperCase()]);
    for (const [re, fn] of PATTERNS) {
      const m = s.match(re);
      if (!m) continue;
      const out = fn(m);
      if (out == null) continue;
      return raw.replace(s, out);
    }
    return raw;
  }

  const ATTRS = ['placeholder', 'title', 'aria-label'];
  const ATTR_EN = new WeakMap();

  function apply(root) {
    const host = root || document.body;
    if (!host) return;
    const walker = document.createTreeWalker(host, NodeFilter.SHOW_TEXT, {
      acceptNode: (n) => {
        if (!n.nodeValue || !/[A-Za-z0-9]/.test(n.nodeValue)) return NodeFilter.FILTER_REJECT;
        const p = n.parentElement;
        if (!p || p.closest('script,style,svg,[data-no-i18n]')) return NodeFilter.FILTER_REJECT;
        return NodeFilter.FILTER_ACCEPT;
      },
    });
    const nodes = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);
    for (const n of nodes) {
      if (n.__en === undefined) n.__en = n.nodeValue;
      n.nodeValue = lang === 'en' ? n.__en : translate(n.__en);
    }
    host.querySelectorAll('[placeholder],[title],[aria-label]').forEach((el) => {
      ATTRS.forEach((a) => {
        const v = el.getAttribute(a);
        if (!v || !/[A-Za-z]/.test(v)) return;
        let store = ATTR_EN.get(el);
        if (!store) { store = {}; ATTR_EN.set(el, store); }
        if (store[a] === undefined) store[a] = v;
        el.setAttribute(a, lang === 'en' ? store[a] : translate(store[a]));
      });
    });
  }

  /* Screens that redraw themselves (UI A renders a page as HTML on every route)
     are translated as they land: the observer watches for new nodes only, so
     writing Arabic back into a text node cannot set it off again. */
  let watching = false;
  let queued = 0;
  function watch() {
    if (watching || typeof MutationObserver === 'undefined') return;
    watching = true;
    const observer = new MutationObserver(records => {
      if (lang === 'en') return;
      if (!records.some(record => record.addedNodes.length || record.type === 'childList')) return;
      cancelAnimationFrame(queued);
      queued = requestAnimationFrame(() => { try { apply(document.body); } catch { /* next render */ } });
    });
    observer.observe(document.body, { childList: true, subtree: true });
  }

  function setLang(next, keep) {
    lang = (next && (next === 'en' || DICTS[next])) ? next : 'en';
    document.documentElement.lang = lang;
    document.documentElement.dir = RTL[lang] ? 'rtl' : 'ltr';
    document.body.dataset.lang = lang;
    if (!keep) { try { localStorage.setItem('replay.lang', lang); } catch { /* this visit */ } }
    try { apply(document.body); } catch (err) { if (window.console) console.warn('i18n apply', err); }
    watch();
    window.dispatchEvent(new CustomEvent('replay-lang', { detail: lang }));
  }

  function stored() {
    try {
      const saved = localStorage.getItem('replay.lang');
      return saved && (saved === 'en' || DICTS[saved]) ? saved : 'en';
    } catch { return 'en'; }
  }

  window.ReplayI18n = {
    get lang() { return lang; },
    get langs() { return Object.keys(DICTS).concat('en').filter((c, i, all) => all.indexOf(c) === i); },
    get meta() { return META; },
    addDict, has: code => Boolean(code === 'en' || DICTS[code]),
    setLang, apply, translate, watch,
    toggle: () => setLang(lang === 'ar' ? 'en' : 'ar'),
    name: (latin, arabic) => (lang === 'ar' ? (arabic || latin) : latin),
  };

  const boot = stored();
  if (boot !== 'en') {
    const start = () => setLang(boot, true);
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
    else start();
  }
})();
