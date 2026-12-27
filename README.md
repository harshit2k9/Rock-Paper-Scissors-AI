# Rock Paper Scissors — Arena

A responsive, browser-based Rock Paper Scissors game built with semantic HTML, CSS and vanilla JavaScript.

## Features

- Play against a randomized computer opponent.
- Clear win, loss and draw feedback.
- Live player and computer score.
- Current win streak and personal-best streak saved in the browser.
- Resettable score and responsive touch-friendly controls.
- No build step, package manager or backend required.

## Run locally

```bash
git clone https://github.com/harshit2k9/RockPaperScissors.git
cd RockPaperScissors
python -m http.server 8000
```

Open http://localhost:8000.

## GitHub Pages

The GitHub Actions workflow deploys the repository root on pushes to `main`. Set Settings → Pages → Build and deployment source to **GitHub Actions**.

## Files

- `index.html` — game structure.
- `style.css` — responsive arena interface.
- `script.js` — round logic, scoring and streak persistence.
- `rock.png`, `paper.png`, `scissors.png` — choice artwork.

## Privacy

No account or server is used. The personal-best streak is stored locally in the browser.

## License

No license is declared.
