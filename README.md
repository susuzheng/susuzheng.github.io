# Zhengyang (Steven) Su — Personal Website

Minimal static personal website built for GitHub Pages (`HTML` / `CSS` / vanilla `JS`, zero build dependencies). Includes persistent light/dark themes respecting `prefers-color-scheme`, publication abstract & BibTeX disclosures with one-click copy, and an interactive **STATIC** (*Vectorizing the Trie*) constrained-decoding walkthrough.

## File Structure

```text
.
├── index.html          # Main page & Schema.org JSON-LD metadata
├── styles.css          # Swiss editorial layout, typography, and light/dark tokens
├── main.js             # Theme toggle, mobile nav, scroll-spy, Abstract/BibTeX disclosures, copy
├── static-demo.js      # Interactive STATIC constrained-decoding widget
├── static-demo.css     # Scoped styles for the STATIC widget (`sd-` prefix)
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

1. Create a public GitHub repository named **`susuzheng.github.io`**.
2. Push this directory to `main`:
   ```bash
   git init -b main
   git add .
   git commit -m "Initial personal website"
   git remote add origin git@github.com:susuzheng/susuzheng.github.io.git
   git push -u origin main
   ```
3. In **Settings → Pages**, deploy from the `main` branch (`/ (root)`).
4. If using a custom domain later, add a `CNAME` file and update canonical URLs in `index.html`, `robots.txt`, and `sitemap.xml`.

## Notes

- Zero tracking scripts, analytics, or external JavaScript frameworks.
- Fonts (`Inter`, `JetBrains Mono`, and the `Noto Sans SC` subset for `苏政阳`) load from Google Fonts with clean system-font fallbacks when offline.
- Portrait stored at `assets/portrait.jpg` (`600×600` progressive JPEG, zero EXIF metadata).
