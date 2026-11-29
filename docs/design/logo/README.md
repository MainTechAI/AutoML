# Logo

The app icon is **K · Constellation** (chosen 30 Nov 2026): points of a search space joined into a path that ends
at the brightest star, the best model.

- `desktop/make_icons.py` draws it and writes every icon file: `desktop/icon.png` (1024 px, also the tray icon),
  `desktop/icon.ico` (16-256 px), `desktop/icon.icns` and `docs/images/logo.svg` (README and the web favicon).
  Edit the coordinates and colours there, then run `python desktop/make_icons.py`.
- 16 and 24 px get their own simpler drawing (fewer points, thicker lines), so the small icons stay sharp. The
  old icon was downscaled from one 1024 px picture, and its thin rings blurred at those sizes.
- Brand colours: background gradient `#15909a` → `#0b5a63`, points `#e8f6f7`, best model `#7cf2c9`.

`concepts-a-d.html` and `concepts-e-l.html` are the concept boards (A-L) the choice was made from. Open them in a
browser; each concept is an inline SVG symbol, drawn at 96, 48, 32, 24 and 16 px on dark and light backgrounds.
