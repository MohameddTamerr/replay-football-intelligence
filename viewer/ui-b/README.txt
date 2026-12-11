RE:PLAY · UI B, all screens
===========================

Open it
  Unzip, then double-click index.html. It opens in the browser: no server,
  no install, no internet. The index lists the 10 screens from the Figma
  file; each one opens as a live page.

  Web pages    web.html#home  #teams  #analysis      (add ?theme=dark)
  Mobile pages mobile.html#home #teams #analysis     (add ?theme=dark)
  Or press T inside a page to flip light and dark.

What is interactive
  - The top nav and the mobile tab bar switch between the three screens.
  - Teams: clicking a club updates the detail panel (hours, state, chart label).
  - Analysis and Home are static readings of the same sample data.
  - Everything is plain HTML, CSS and one small JS file. No frameworks,
    no CDN, no external requests.

Publish it free
  Netlify Drop      https://app.netlify.com/drop     drag the folder, get an https link
  Cloudflare Pages  https://pages.cloudflare.com     Create project > Upload assets

Files
  index.html          all 10 screens, with the design frames as thumbnails
  web.html            the three desktop screens
  mobile.html         the three mobile screens
  assets/ui.css       the whole design system, both themes
  assets/ui.js        routing, theme, club selection
  fonts/inter-latin.woff2
  img/logo-light.png  img/logo-dark.png
  img/frames/         the exported Figma frames (used as thumbnails)

Design source
  Colours and type come from the exported frames: accent red #E8112D,
  yellow #FFD200, green #00C46A, blue #4C9BFF, pitch #0D7743, dark page
  #070C20, dark card #111B3E. Type is Inter.
