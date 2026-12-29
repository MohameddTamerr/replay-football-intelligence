/* The languages RE:PLAY ships beyond English and Arabic.

   The engine in shared/i18n.js walks the rendered DOM and looks each text node
   and each placeholder / title / aria-label up in the dictionary for the current
   language, so a screen added later is translated the moment its words exist
   here. Arabic keeps its own word-level patterns in i18n.js; these six are
   straight phrase dictionaries keyed by the English the interface actually
   prints, which is also what makes a missing phrase fall back to English instead
   of to a blank.

   Ordered by the clubs the product targets: French, Spanish, Portuguese, German,
   Italian, Turkish. The flag on each row is the one the language picker shows. */
(function () {
  const i18n = window.ReplayI18n;
  if (!i18n || !i18n.addDict) return;

  const FR = {
    'HOME': 'ACCUEIL', 'TEAMS': 'ÉQUIPES', 'MATCHES': 'MATCHS', 'ANALYSIS': 'ANALYSE',
    'COACH': 'ENTRAÎNEUR', 'PLAYERS': 'JOUEURS', 'TRAIN': 'ENTRAÎNEMENT', 'CLIPS': 'CLIPS',
    'MORE': 'PLUS', 'SETTINGS': 'PARAMÈTRES', 'DEMO': 'DÉMO', 'LIVE': 'DIRECT',
    'Settings': 'Paramètres', 'Theme': 'Thème', 'Language': 'Langue', 'Light': 'Clair',
    'Dark': 'Sombre', 'Club theme': 'Thème du club', 'Close': 'Fermer', 'Search': 'Rechercher',
    'NEXT MATCH': 'PROCHAIN MATCH', 'LEAGUE TABLE': 'CLASSEMENT', 'POS': 'PLACE', 'PTS': 'PTS',
    'AWAY': 'EXTÉRIEUR', 'HOME': 'DOMICILE', 'RECENT FORM': 'FORME RÉCENTE',
    'THEIR FORM': 'LEUR FORME', 'OUR FORM': 'NOTRE FORME', 'CLOSE': 'FERMER', 'Team': 'Équipe',
    'Full name': 'Nom complet', 'Work email': 'E-mail professionnel', 'Password': 'Mot de passe',
    'Your role': 'Votre rôle', 'Country': 'Pays', 'League': 'Championnat', 'Club': 'Club',
    'Why do you need access?': 'Pourquoi avez-vous besoin d\u2019un accès ?',
    'SEND REQUEST': 'ENVOYER LA DEMANDE', 'REQUEST AN ACCOUNT': 'DEMANDER UN COMPTE',
    'SIGN IN': 'SE CONNECTER', 'LOG IN': 'SE CONNECTER', 'Email': 'E-mail',
    'Forgot Password?': 'Mot de passe oublié ?', 'TODAY': 'AUJOURD\u2019HUI',
    'MISTAKES THIS WEEK': 'ERREURS CETTE SEMAINE', 'LIVE FEED': 'FLUX EN DIRECT',
    'Clips queued': 'Clips en attente', 'Unwatched': 'Non vus', 'Completed': 'Terminés',
    'No fixture in the next 14 days': 'Aucun match dans les 14 prochains jours',
    'Choose a country': 'Choisissez un pays', 'Choose a league': 'Choisissez un championnat',
    'Choose a club': 'Choisissez un club', 'Choose your role': 'Choisissez votre rôle',
  };

  const ES = {
    'HOME': 'INICIO', 'TEAMS': 'EQUIPOS', 'MATCHES': 'PARTIDOS', 'ANALYSIS': 'ANÁLISIS',
    'COACH': 'ENTRENADOR', 'PLAYERS': 'JUGADORES', 'TRAIN': 'ENTRENO', 'CLIPS': 'CLIPS',
    'MORE': 'MÁS', 'SETTINGS': 'AJUSTES', 'DEMO': 'DEMO', 'LIVE': 'EN VIVO',
    'Settings': 'Ajustes', 'Theme': 'Tema', 'Language': 'Idioma', 'Light': 'Claro',
    'Dark': 'Oscuro', 'Club theme': 'Tema del club', 'Close': 'Cerrar', 'Search': 'Buscar',
    'NEXT MATCH': 'PRÓXIMO PARTIDO', 'LEAGUE TABLE': 'CLASIFICACIÓN', 'POS': 'POS', 'PTS': 'PTS',
    'AWAY': 'FUERA', 'HOME': 'CASA', 'RECENT FORM': 'FORMA RECIENTE',
    'THEIR FORM': 'SU FORMA', 'OUR FORM': 'NUESTRA FORMA', 'CLOSE': 'CERRAR', 'Team': 'Equipo',
    'Full name': 'Nombre completo', 'Work email': 'Correo de trabajo', 'Password': 'Contraseña',
    'Your role': 'Tu rol', 'Country': 'País', 'League': 'Liga', 'Club': 'Club',
    'Why do you need access?': '¿Por qué necesitas acceso?',
    'SEND REQUEST': 'ENVIAR SOLICITUD', 'REQUEST AN ACCOUNT': 'SOLICITAR UNA CUENTA',
    'SIGN IN': 'INICIAR SESIÓN', 'LOG IN': 'ENTRAR', 'Email': 'Correo',
    'Forgot Password?': '¿Olvidaste la contraseña?', 'TODAY': 'HOY',
    'MISTAKES THIS WEEK': 'ERRORES ESTA SEMANA', 'LIVE FEED': 'EN DIRECTO',
    'Clips queued': 'Clips en cola', 'Unwatched': 'Sin ver', 'Completed': 'Completados',
    'No fixture in the next 14 days': 'Sin partidos en los próximos 14 días',
    'Choose a country': 'Elige un país', 'Choose a league': 'Elige una liga',
    'Choose a club': 'Elige un club', 'Choose your role': 'Elige tu rol',
  };

  const PT = {
    'HOME': 'INÍCIO', 'TEAMS': 'EQUIPAS', 'MATCHES': 'JOGOS', 'ANALYSIS': 'ANÁLISE',
    'COACH': 'TREINADOR', 'PLAYERS': 'JOGADORES', 'TRAIN': 'TREINO', 'CLIPS': 'CLIPES',
    'MORE': 'MAIS', 'SETTINGS': 'DEFINIÇÕES', 'DEMO': 'DEMO', 'LIVE': 'AO VIVO',
    'Settings': 'Definições', 'Theme': 'Tema', 'Language': 'Idioma', 'Light': 'Claro',
    'Dark': 'Escuro', 'Club theme': 'Tema do clube', 'Close': 'Fechar', 'Search': 'Pesquisar',
    'NEXT MATCH': 'PRÓXIMO JOGO', 'LEAGUE TABLE': 'CLASSIFICAÇÃO', 'POS': 'POS', 'PTS': 'PTS',
    'AWAY': 'FORA', 'HOME': 'CASA', 'RECENT FORM': 'FORMA RECENTE',
    'THEIR FORM': 'A FORMA DELES', 'OUR FORM': 'A NOSSA FORMA', 'CLOSE': 'FECHAR', 'Team': 'Equipa',
    'Full name': 'Nome completo', 'Work email': 'E-mail profissional', 'Password': 'Palavra-passe',
    'Your role': 'O seu papel', 'Country': 'País', 'League': 'Liga', 'Club': 'Clube',
    'Why do you need access?': 'Porque precisa de acesso?',
    'SEND REQUEST': 'ENVIAR PEDIDO', 'REQUEST AN ACCOUNT': 'PEDIR UMA CONTA',
    'SIGN IN': 'ENTRAR', 'LOG IN': 'ENTRAR', 'Email': 'E-mail',
    'Forgot Password?': 'Esqueceu a palavra-passe?', 'TODAY': 'HOJE',
    'MISTAKES THIS WEEK': 'ERROS ESTA SEMANA', 'LIVE FEED': 'EM DIRETO',
    'Clips queued': 'Clipes em fila', 'Unwatched': 'Por ver', 'Completed': 'Concluídos',
    'No fixture in the next 14 days': 'Sem jogos nos próximos 14 dias',
    'Choose a country': 'Escolha um país', 'Choose a league': 'Escolha uma liga',
    'Choose a club': 'Escolha um clube', 'Choose your role': 'Escolha o seu papel',
  };

  /* German runs long: these are the short forms a UI can carry, not the
     dictionary ones ("Einstellungen" is what fits the bar) */
  const DE = {
    'HOME': 'START', 'TEAMS': 'TEAMS', 'MATCHES': 'SPIELE', 'ANALYSIS': 'ANALYSE',
    'COACH': 'TRAINER', 'PLAYERS': 'SPIELER', 'TRAIN': 'TRAINING', 'CLIPS': 'CLIPS',
    'MORE': 'MEHR', 'SETTINGS': 'EINSTELLUNGEN', 'DEMO': 'DEMO', 'LIVE': 'LIVE',
    'Settings': 'Einstellungen', 'Theme': 'Design', 'Language': 'Sprache', 'Light': 'Hell',
    'Dark': 'Dunkel', 'Club theme': 'Vereinsdesign', 'Close': 'Schließen', 'Search': 'Suchen',
    'NEXT MATCH': 'NÄCHSTES SPIEL', 'LEAGUE TABLE': 'TABELLE', 'POS': 'POS', 'PTS': 'PKT',
    'AWAY': 'AUSWÄRTS', 'HOME': 'HEIM', 'RECENT FORM': 'LETZTE FORM',
    'THEIR FORM': 'DEREN FORM', 'OUR FORM': 'UNSERE FORM', 'CLOSE': 'SCHLIESSEN', 'Team': 'Team',
    'Full name': 'Vollständiger Name', 'Work email': 'Geschäftliche E-Mail',
    'Password': 'Passwort', 'Your role': 'Ihre Rolle', 'Country': 'Land', 'League': 'Liga',
    'Club': 'Verein', 'Why do you need access?': 'Warum brauchen Sie Zugang?',
    'SEND REQUEST': 'ANFRAGE SENDEN', 'REQUEST AN ACCOUNT': 'KONTO ANFRAGEN',
    'SIGN IN': 'ANMELDEN', 'LOG IN': 'EINLOGGEN', 'Email': 'E-Mail',
    'Forgot Password?': 'Passwort vergessen?', 'TODAY': 'HEUTE',
    'MISTAKES THIS WEEK': 'FEHLER DIESE WOCHE', 'LIVE FEED': 'LIVE-TICKER',
    'Clips queued': 'Clips in Warteschlange', 'Unwatched': 'Ungesehen', 'Completed': 'Abgeschlossen',
    'No fixture in the next 14 days': 'Kein Spiel in den nächsten 14 Tagen',
    'Choose a country': 'Land wählen', 'Choose a league': 'Liga wählen',
    'Choose a club': 'Verein wählen', 'Choose your role': 'Rolle wählen',
  };

  const IT = {
    'HOME': 'HOME', 'TEAMS': 'SQUADRE', 'MATCHES': 'PARTITE', 'ANALYSIS': 'ANALISI',
    'COACH': 'ALLENATORE', 'PLAYERS': 'GIOCATORI', 'TRAIN': 'ALLENAMENTO', 'CLIPS': 'CLIP',
    'MORE': 'ALTRO', 'SETTINGS': 'IMPOSTAZIONI', 'DEMO': 'DEMO', 'LIVE': 'LIVE',
    'Settings': 'Impostazioni', 'Theme': 'Tema', 'Language': 'Lingua', 'Light': 'Chiaro',
    'Dark': 'Scuro', 'Club theme': 'Tema del club', 'Close': 'Chiudi', 'Search': 'Cerca',
    'NEXT MATCH': 'PROSSIMA PARTITA', 'LEAGUE TABLE': 'CLASSIFICA', 'POS': 'POS', 'PTS': 'PTI',
    'AWAY': 'TRASFERTA', 'HOME': 'CASA', 'RECENT FORM': 'FORMA RECENTE',
    'THEIR FORM': 'LA LORO FORMA', 'OUR FORM': 'LA NOSTRA FORMA', 'CLOSE': 'CHIUDI', 'Team': 'Squadra',
    'Full name': 'Nome completo', 'Work email': 'Email di lavoro', 'Password': 'Password',
    'Your role': 'Il tuo ruolo', 'Country': 'Paese', 'League': 'Campionato', 'Club': 'Club',
    'Why do you need access?': 'Perché ti serve l\u2019accesso?',
    'SEND REQUEST': 'INVIA RICHIESTA', 'REQUEST AN ACCOUNT': 'RICHIEDI UN ACCOUNT',
    'SIGN IN': 'ACCEDI', 'LOG IN': 'ENTRA', 'Email': 'Email',
    'Forgot Password?': 'Password dimenticata?', 'TODAY': 'OGGI',
    'MISTAKES THIS WEEK': 'ERRORI QUESTA SETTIMANA', 'LIVE FEED': 'IN DIRETTA',
    'Clips queued': 'Clip in coda', 'Unwatched': 'Non visti', 'Completed': 'Completati',
    'No fixture in the next 14 days': 'Nessuna partita nei prossimi 14 giorni',
    'Choose a country': 'Scegli un paese', 'Choose a league': 'Scegli un campionato',
    'Choose a club': 'Scegli un club', 'Choose your role': 'Scegli il tuo ruolo',
  };

  const TR = {
    'HOME': 'ANA SAYFA', 'TEAMS': 'TAKIMLAR', 'MATCHES': 'MAÇLAR', 'ANALYSIS': 'ANALİZ',
    'COACH': 'ANTRENÖR', 'PLAYERS': 'OYUNCULAR', 'TRAIN': 'ANTRENMAN', 'CLIPS': 'KLİPLER',
    'MORE': 'DAHA FAZLA', 'SETTINGS': 'AYARLAR', 'DEMO': 'DEMO', 'LIVE': 'CANLI',
    'Settings': 'Ayarlar', 'Theme': 'Tema', 'Language': 'Dil', 'Light': 'Açık',
    'Dark': 'Koyu', 'Club theme': 'Kulüp teması', 'Close': 'Kapat', 'Search': 'Ara',
    'NEXT MATCH': 'SIRADAKİ MAÇ', 'LEAGUE TABLE': 'PUAN DURUMU', 'POS': 'SIRA', 'PTS': 'P',
    'AWAY': 'DEPLASMAN', 'HOME': 'EV SAHİBİ', 'RECENT FORM': 'SON FORM',
    'THEIR FORM': 'RAKİBİN FORMU', 'OUR FORM': 'BİZİM FORMUMUZ', 'CLOSE': 'KAPAT', 'Team': 'Takım',
    'Full name': 'Ad soyad', 'Work email': 'İş e-postası', 'Password': 'Parola',
    'Your role': 'Rolünüz', 'Country': 'Ülke', 'League': 'Lig', 'Club': 'Kulüp',
    'Why do you need access?': 'Neden erişim istiyorsunuz?',
    'SEND REQUEST': 'TALEP GÖNDER', 'REQUEST AN ACCOUNT': 'HESAP TALEP ET',
    'SIGN IN': 'GİRİŞ YAP', 'LOG IN': 'GİRİŞ', 'Email': 'E-posta',
    'Forgot Password?': 'Parolanızı mı unuttunuz?', 'TODAY': 'BUGÜN',
    'MISTAKES THIS WEEK': 'BU HAFTAKİ HATALAR', 'LIVE FEED': 'CANLI AKIŞ',
    'Clips queued': 'Kuyrukta klip', 'Unwatched': 'İzlenmemiş', 'Completed': 'Tamamlandı',
    'No fixture in the next 14 days': 'Önümüzdeki 14 günde maç yok',
    'Choose a country': 'Ülke seçin', 'Choose a league': 'Lig seçin',
    'Choose a club': 'Kulüp seçin', 'Choose your role': 'Rolünüzü seçin',
  };

  i18n.addDict('fr', FR, { name: 'Français', english: 'French', flag: 'fr' });
  i18n.addDict('es', ES, { name: 'Español', english: 'Spanish', flag: 'es' });
  i18n.addDict('pt', PT, { name: 'Português', english: 'Portuguese', flag: 'pt' });
  i18n.addDict('de', DE, { name: 'Deutsch', english: 'German', flag: 'de' });
  i18n.addDict('it', IT, { name: 'Italiano', english: 'Italian', flag: 'it' });
  i18n.addDict('tr', TR, { name: 'Türkçe', english: 'Turkish', flag: 'tr' });
})();
