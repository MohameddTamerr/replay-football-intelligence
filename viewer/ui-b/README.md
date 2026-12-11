# RE:PLAY UI B

A desktop and mobile prototype for exploring the club and analysis screens. Open `index.html` locally to see the gallery of ten live pages built from the exported Figma frames. The sample data, font, and images are bundled, so the pages run offline in your browser.

<p align="center">
  <img src="img/frames/web-analysis-dark.png" width="560" alt="Dark desktop Analysis screen">
  <img src="img/frames/mobile-teams-dark.png" width="150" alt="Dark mobile Teams screen">
</p>

## Try a two-minute walkthrough

1. Open the gallery and choose **Web · Teams (light)**. Pick a club to update the hours, club state, and chart label in the detail panel.
2. Use the navigation to open **Analysis** and compare the layout with the **Home** screen. Both display bundled sample data.
3. Open **Mobile · Teams (dark)** from the gallery. Use the tab bar to move between the pages, then press **T** to switch themes.

## Find your way around the files

| File | What it controls |
| --- | --- |
| [index.html](index.html) | Gallery and links to the live pages |
| [web.html](web.html) and [mobile.html](mobile.html) | Desktop and mobile layouts |
| [assets/ui.js](assets/ui.js) | Navigation, theme switching, and club selection |
| [assets/ui.css](assets/ui.css) | Layout, typography, and both themes |
| [img/frames](img/frames/) | Exported Figma frames used in the gallery |

To link to a specific view on a static host, use `web.html?theme=dark#analysis` or `mobile.html?theme=dark#teams`.

[Original package notes](README.txt) · [Project overview](../../README.md)
