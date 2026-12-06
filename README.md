# Zhengyang (Steven) Su — Personal Website

Static personal website built for GitHub Pages (`HTML` / `CSS` / vanilla `JS`, zero build steps or third-party JavaScript dependencies). Defaults to light mode (`#f9f9f8` porcelain with warm-bronze `#7d5d2b` accents) with an optional dark obsidian theme (`#09090b` with champagne `#d6b98c` accents) persisted via `localStorage.theme`. Features a kinetic hero spline field canvas (`#atelier-field`), expandable publication abstracts and BibTeX entries with one-click copy, and the interactive **STATIC** (*Vectorizing the Trie*) constrained-decoding walkthrough.

## File Structure

```text
.
├── index.html          # Main page & Schema.org JSON-LD metadata
├── styles.css          # Layout, typography, and light/dark Atelier theme tokens
├── main.js             # Theme toggle, mobile nav, scroll-spy, drawers, copy, hero canvas
├── static-demo.js      # Interactive STATIC constrained-decoding walkthrough
├── static-demo.css     # Scoped styles for the STATIC walkthrough (`sd-` prefix)
├── 404.html            # Custom GitHub Pages 404 page
├── robots.txt          # Crawler directives
├── sitemap.xml         # XML sitemap (`https://susuzheng.github.io/sitemap.xml`)
└── assets/
    ├── favicon.svg     # Monogram icon
    └── portrait.jpg    # EXIF-stripped 600×600 portrait photo
```

## Local Preview

```bash
python3 -m http.server 8000
```

Open `http://localhost:8000`.

## Deploying to GitHub Pages (`susuzheng.github.io`)

1. Publish this repository on `github.com/susuzheng/susuzheng.github.io`.
2. In **Settings → Pages**, deploy from the `main` branch (`/ (root)`).
3. If using a custom domain later, add a `CNAME` file and update canonical URLs in `index.html`, `robots.txt`, and `sitemap.xml`.

## Notes

- Zero tracking scripts, analytics, or external JavaScript frameworks.
- Fonts (`Plus Jakarta Sans`, `Inter`, `JetBrains Mono`, and the `Noto Sans SC` subset for `苏政阳`) load from Google Fonts with clean system-font fallbacks when offline.
- Animations pause off-screen via `IntersectionObserver` and automatically simplify when `prefers-reduced-motion: reduce` is enabled.
- Portrait stored at `assets/portrait.jpg` (`600×600` progressive JPEG, zero EXIF metadata).
