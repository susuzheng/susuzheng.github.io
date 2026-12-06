/* ==========================================================================
   Zhengyang (Steven) Su — Site Interactions & Generative Light-Field Canvas
   Light-first theme persistence (`localStorage.theme`), mobile drawer,
   scroll-spy, publication disclosures, author expansion, BibTeX copy, and
   the zero-label branching spline canopy hero canvas. Zero dependencies.
   ========================================================================== */
(function () {
  'use strict';

  var THEME_KEY = 'theme';
  var MOBILE_BREAKPOINT = 720;
  var root = document.documentElement;

  function announce(message) {
    var live = document.getElementById('live-status');
    if (!live) return;
    live.textContent = '';
    window.setTimeout(function () {
      live.textContent = message;
    }, 20);
  }

  /* ---------- Theme Toggle (light-first default) ---------- */

  function getSavedTheme() {
    try {
      var saved = window.localStorage.getItem(THEME_KEY);
      if (saved === 'dark' || saved === 'light') {
        return saved;
      }
    } catch (_) {
      /* ignore storage restrictions */
    }
    return 'light';
  }

  function applyTheme(theme, persist) {
    var next = theme === 'dark' ? 'dark' : 'light';
    var isDark = next === 'dark';
    root.dataset.theme = next;

    var toggle = document.getElementById('theme-toggle');
    if (toggle) {
      toggle.setAttribute('aria-pressed', String(isDark));
      toggle.setAttribute(
        'aria-label',
        isDark ? 'Switch to light theme' : 'Switch to dark theme'
      );
      toggle.setAttribute(
        'title',
        isDark ? 'Switch to light mode' : 'Switch to dark mode'
      );
    }

    var metaTheme = document.querySelector('meta[name="theme-color"]');
    if (metaTheme) {
      metaTheme.setAttribute('content', isDark ? '#09090b' : '#f9f9f8');
    }

    if (persist) {
      try {
        window.localStorage.setItem(THEME_KEY, next);
      } catch (_) {
        /* ignore storage restrictions */
      }
    }
  }

  function initTheme() {
    var initial = root.dataset.theme === 'dark' ? 'dark' : getSavedTheme();
    applyTheme(initial, false);

    var toggle = document.getElementById('theme-toggle');
    if (toggle) {
      toggle.addEventListener('click', function () {
        var current = root.dataset.theme === 'dark' ? 'dark' : 'light';
        var next = current === 'dark' ? 'light' : 'dark';
        applyTheme(next, true);
        announce('Switched to ' + next + ' mode');
      });
    }
  }

  /* ---------- Mobile Drawer ---------- */

  function initMobileNav() {
    var btn = document.getElementById('menu-toggle');
    var drawer = document.getElementById('mobile-drawer');
    if (!btn || !drawer) return;

    function setOpen(open) {
      btn.setAttribute('aria-expanded', String(open));
      btn.setAttribute('aria-label', open ? 'Close navigation menu' : 'Open navigation menu');
      drawer.classList.toggle('is-open', open);
      drawer.hidden = !open;
    }

    btn.addEventListener('click', function () {
      var isOpen = btn.getAttribute('aria-expanded') === 'true';
      setOpen(!isOpen);
    });

    drawer.addEventListener('click', function (evt) {
      if (evt.target && evt.target.closest('a')) {
        setOpen(false);
      }
    });

    document.addEventListener('keydown', function (evt) {
      if (evt.key === 'Escape' && btn.getAttribute('aria-expanded') === 'true') {
        setOpen(false);
        btn.focus();
      }
    });

    window.addEventListener('resize', function () {
      if (window.innerWidth > MOBILE_BREAKPOINT && btn.getAttribute('aria-expanded') === 'true') {
        setOpen(false);
      }
    });
  }

  /* ---------- Publication Drawers (Abstract / BibTeX) ---------- */

  function closeDrawer(button, panel) {
    button.setAttribute('aria-expanded', 'false');
    panel.classList.remove('is-open');
    panel.hidden = true;
  }

  function openDrawer(button, panel) {
    button.setAttribute('aria-expanded', 'true');
    panel.hidden = false;
    void panel.offsetHeight;
    panel.classList.add('is-open');
  }

  function initPublicationDrawers() {
    var buttons = document.querySelectorAll('[data-drawer-toggle]');
    buttons.forEach(function (btn) {
      btn.addEventListener('click', function () {
        var targetId = btn.getAttribute('aria-controls');
        if (!targetId) return;
        var target = document.getElementById(targetId);
        if (!target) return;

        var isExpanded = btn.getAttribute('aria-expanded') === 'true';
        var item = btn.closest('.pub-item');

        if (item && !isExpanded) {
          var siblings = item.querySelectorAll('[data-drawer-toggle]');
          siblings.forEach(function (otherBtn) {
            if (otherBtn === btn) return;
            var otherId = otherBtn.getAttribute('aria-controls');
            var otherPanel = otherId ? document.getElementById(otherId) : null;
            if (otherPanel && otherBtn.getAttribute('aria-expanded') === 'true') {
              closeDrawer(otherBtn, otherPanel);
            }
          });
        }

        if (isExpanded) {
          closeDrawer(btn, target);
        } else {
          openDrawer(btn, target);
        }
      });
    });
  }

  /* ---------- Author List Expander ---------- */

  function initAuthorExpanders() {
    var toggles = document.querySelectorAll('[data-authors-toggle]');
    toggles.forEach(function (btn) {
      btn.addEventListener('click', function () {
        var container = btn.closest('.pub-authors');
        if (!container) return;
        var extra = container.querySelector('.authors-extra');
        var compact = container.querySelector('.authors-compact');
        var expanded = btn.getAttribute('aria-expanded') === 'true';
        if (!extra) return;

        if (expanded) {
          extra.hidden = true;
          if (compact) compact.hidden = false;
          btn.setAttribute('aria-expanded', 'false');
          btn.textContent = btn.dataset.labelExpand || '(+12 authors)';
        } else {
          extra.hidden = false;
          if (compact) compact.hidden = true;
          btn.setAttribute('aria-expanded', 'true');
          btn.textContent = btn.dataset.labelCollapse || '(show fewer)';
        }
      });
    });
  }

  /* ---------- BibTeX Copy ---------- */

  function fallbackCopy(text) {
    var area = document.createElement('textarea');
    area.value = text;
    area.setAttribute('readonly', '');
    area.style.position = 'fixed';
    area.style.top = '-9999px';
    area.style.left = '-9999px';
    document.body.appendChild(area);
    area.select();
    var ok = false;
    try {
      ok = document.execCommand('copy');
    } catch (_) {
      ok = false;
    }
    document.body.removeChild(area);
    return ok;
  }

  function copyText(text) {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function' && window.isSecureContext) {
      return navigator.clipboard.writeText(text).then(
        function () { return true; },
        function () { return fallbackCopy(text); }
      );
    }
    return Promise.resolve(fallbackCopy(text));
  }

  function initCopyButtons() {
    var buttons = document.querySelectorAll('[data-copy-target]');
    buttons.forEach(function (btn) {
      var resetTimer = null;
      var defaultLabel = btn.textContent.trim() || 'Copy';

      btn.addEventListener('click', function () {
        var targetId = btn.dataset.copyTarget;
        var source = targetId ? document.getElementById(targetId) : null;
        if (!source) return;
        var text = source.textContent.trim();

        copyText(text).then(function (ok) {
          window.clearTimeout(resetTimer);
          if (ok) {
            btn.classList.add('is-copied');
            btn.textContent = 'Copied';
            announce('BibTeX copied to clipboard');
          } else {
            btn.textContent = 'Select & copy';
            announce('Select the text to copy BibTeX');
          }
          resetTimer = window.setTimeout(function () {
            btn.classList.remove('is-copied');
            btn.textContent = defaultLabel;
          }, 1800);
        });
      });
    });
  }

  /* ---------- Scroll Spy ---------- */

  function initScrollSpy() {
    var links = Array.prototype.slice.call(document.querySelectorAll('.nav-links .nav-link[href^="#"]'));
    if (!links.length) return;

    var targets = links
      .map(function (link) {
        var id = link.getAttribute('href').slice(1);
        var section = id ? document.getElementById(id) : null;
        return section ? { link: link, section: section } : null;
      })
      .filter(Boolean);

    if (!targets.length) return;

    function setActive(activeLink) {
      links.forEach(function (l) {
        var active = l === activeLink;
        l.classList.toggle('is-active', active);
        if (active) {
          l.setAttribute('aria-current', 'location');
        } else {
          l.removeAttribute('aria-current');
        }
      });
    }

    function syncActive() {
      var threshold = Math.min(300, Math.round(window.innerHeight * 0.36));
      var firstTop = targets[0].section.getBoundingClientRect().top;

      if (window.scrollY <= 40 || firstTop > threshold + 60) {
        setActive(null);
        return;
      }

      var docHeight = Math.max(
        document.documentElement.scrollHeight,
        document.body ? document.body.scrollHeight : 0
      );
      if (window.scrollY + window.innerHeight >= docHeight - 24) {
        setActive(targets[targets.length - 1].link);
        return;
      }

      var current = null;
      for (var i = 0; i < targets.length; i++) {
        if (targets[i].section.getBoundingClientRect().top <= threshold) {
          current = targets[i].link;
        }
      }
      setActive(current);
    }

    var rafId = null;
    function scheduleSync() {
      if (rafId !== null) return;
      rafId = window.requestAnimationFrame(function () {
        rafId = null;
        syncActive();
      });
    }

    window.addEventListener('scroll', scheduleSync, { passive: true });
    window.addEventListener('resize', scheduleSync, { passive: true });
    window.addEventListener('hashchange', syncActive);
    syncActive();
  }

  /* ---------- Hero Generative Light-Field Sculpture ----------
     Pure kinetic art (zero labels, zero controls, zero text).
     Organic branching spline fan gently crystallizing into taut
     parallel tensor waves; breathes at rest and responds subtly to cursor.
     ---------------------------------------------------------------- */

  function initAtelierField() {
    var canvas = document.getElementById('atelier-field');
    if (!canvas) return;
    var ctx = canvas.getContext('2d');
    if (!ctx) return;

    var host = canvas.parentElement;
    var prefersReduced = window.matchMedia &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    var width = 460;
    var height = 380;
    var dpr = 1;
    var isVisible = true;
    var rafId = null;
    var startTime = window.performance ? window.performance.now() : Date.now();
    var lastTime = startTime;

    // Tactile damped pointer state (normalized 0..1 across artwork host)
    var pointer = {
      active: false,
      tx: 0.5,
      ty: 0.5,
      x: 0.5,
      y: 0.5,
      influence: 0,
      targetInfluence: 0
    };

    // Deterministic hierarchical strands: 3 trunks -> 3 stems -> 3 leaves (27 lanes)
    var STRAND_COUNT = 27;
    var STATIONS = 48;
    var strands = [];
    for (var i = 0; i < STRAND_COUNT; i++) {
      var trunkIdx = Math.floor(i / 9);
      var midIdx = Math.floor((i % 9) / 3);
      var leafIdx = i % 3;
      var normLane = i / (STRAND_COUNT - 1);

      var yTrunk = (trunkIdx - 1) * 0.255;
      var yMid = yTrunk + (midIdx - 1) * 0.088;
      var yLeaf = yMid + (leafIdx - 1) * 0.032;
      var yLane = (normLane - 0.5) * 0.78;

      var isAccent = (i === 6 || i === 13 || i === 20);
      var isSecondaryGlow = (i === 5 || i === 7 || i === 12 || i === 14 || i === 19 || i === 21);

      strands.push({
        index: i,
        trunk: trunkIdx,
        mid: trunkIdx * 3 + midIdx,
        yTrunk: yTrunk,
        yMid: yMid,
        yLeaf: yLeaf,
        yLane: yLane,
        phase: (i * 0.6180339887) % 1,
        speed: 0.095 + ((i * 7) % 5) * 0.012,
        amp: 0.008 + ((i * 3) % 4) * 0.0025,
        isAccent: isAccent,
        isSecondary: isSecondaryGlow
      });
    }

    var midAnchors = [];
    for (var t = 0; t < 3; t++) {
      for (var m = 0; m < 3; m++) {
        midAnchors.push({
          trunk: t,
          yTrunk: (t - 1) * 0.255,
          yMid: (t - 1) * 0.255 + (m - 1) * 0.088,
          laneY: (((t * 3 + m) * 3 + 1) / (STRAND_COUNT - 1) - 0.5) * 0.78,
          accent: (t === 0 && m === 2) || (t === 1 && m === 1) || (t === 2 && m === 0)
        });
      }
    }

    function smoothstep(a, b, x) {
      var u = (x - a) / (b - a);
      if (u <= 0) return 0;
      if (u >= 1) return 1;
      return u * u * (3 - 2 * u);
    }

    function lerp(a, b, u) {
      return a + (b - a) * u;
    }

    function isLightMode() {
      return root.dataset.theme !== 'dark';
    }

    function resize() {
      if (!host) return;
      var rect = host.getBoundingClientRect();
      width = Math.max(180, rect.width || host.clientWidth || 440);
      height = Math.max(140, rect.height || host.clientHeight || 360);
      dpr = Math.min(window.devicePixelRatio || 1, 2.25);
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    function evalStrandY(s, u, morph, tSec) {
      var b1 = smoothstep(0.06, 0.36, u);
      var b2 = smoothstep(0.32, 0.64, u);
      var b3 = smoothstep(0.58, 0.90, u);
      var yTree = s.yTrunk * b1
        + (s.yMid - s.yTrunk) * b2
        + (s.yLeaf - s.yMid) * b3;

      var harmonic = Math.sin(u * Math.PI * 2.4 - tSec * 0.62 + s.index * 0.31)
        * s.amp * (0.28 + 0.72 * Math.sin(u * Math.PI));

      var yWave = s.yLane + harmonic * 0.55;

      // Graceful ribbon unwinding: keep u=0 anchored cleanly at origin when low morph
      var localMorph = smoothstep(0, 1, morph * 1.15 - (1 - u) * 0.12);
      var base = lerp(yTree + harmonic * 0.42, yWave, localMorph);

      // Smooth C-infinity Gaussian lens refraction near pointer (zero kink at dv=0)
      if (pointer.influence > 0.002) {
        var du = u - pointer.x;
        var dv = (base + 0.5) - pointer.y;
        var distSq = du * du + dv * dv;
        var envelope = Math.exp(-distSq * 11.0) * pointer.influence;
        base += dv * envelope * 0.24 * Math.sin(u * Math.PI);
      }

      return base;
    }

    function render(nowMs) {
      var dt = Math.min(0.06, Math.max(0.001, (nowMs - lastTime) / 1000));
      lastTime = nowMs;
      var tSec = prefersReduced ? 2.4 : (nowMs - startTime) / 1000;

      var ease = 1 - Math.exp(-dt * 5.2);
      pointer.x += (pointer.tx - pointer.x) * ease;
      pointer.y += (pointer.ty - pointer.y) * ease;
      pointer.influence += (pointer.targetInfluence - pointer.influence) * (1 - Math.exp(-dt * 4.5));

      // Iconic branching canopy at rest (0.12 -> 0.78 smooth cosine breath)
      var idleMorph = 0.12 + 0.66 * (0.5 - 0.5 * Math.cos(tSec * 0.34));
      var morph = prefersReduced
        ? 0.22
        : lerp(idleMorph, smoothstep(0.08, 0.92, pointer.x), pointer.influence * 0.88);

      var light = isLightMode();
      ctx.clearRect(0, 0, width, height);

      var padX = Math.max(16, width * 0.06);
      var spanX = width - padX * 2;
      var midY = height * 0.5;
      var scaleY = height * (height < 230 ? 0.78 : 0.88);

      // Layer 0: Soft ambient radial depth wash (zero rectangle border)
      var glowX = lerp(width * 0.38, width * 0.58, morph);
      var rad = ctx.createRadialGradient(
        glowX, midY, width * 0.02,
        glowX, midY, Math.max(width, height) * 0.62
      );
      if (light) {
        rad.addColorStop(0, 'rgba(125, 93, 43, 0.07)');
        rad.addColorStop(0.5, 'rgba(18, 18, 20, 0.018)');
        rad.addColorStop(1, 'rgba(249, 249, 248, 0)');
      } else {
        rad.addColorStop(0, 'rgba(214, 185, 140, 0.065)');
        rad.addColorStop(0.45, 'rgba(244, 244, 242, 0.02)');
        rad.addColorStop(1, 'rgba(9, 9, 11, 0)');
      }
      ctx.fillStyle = rad;
      ctx.fillRect(0, 0, width, height);

      // Layer 1: Architectural vertical wave meridians
      var meridianStops = [0.0, 0.33, 0.63, 0.92];
      ctx.lineWidth = 0.75;
      for (var m = 0; m < meridianStops.length; m++) {
        var mx = padX + meridianStops[m] * spanX;
        var mGrad = ctx.createLinearGradient(0, height * 0.08, 0, height * 0.92);
        var mAlpha = light ? (0.065 + morph * 0.035) : (0.04 + morph * 0.035);
        var mRgb = light ? '18, 18, 20' : '255, 255, 255';
        mGrad.addColorStop(0, 'rgba(' + mRgb + ', 0)');
        mGrad.addColorStop(0.22, 'rgba(' + mRgb + ', ' + mAlpha.toFixed(3) + ')');
        mGrad.addColorStop(0.78, 'rgba(' + mRgb + ', ' + mAlpha.toFixed(3) + ')');
        mGrad.addColorStop(1, 'rgba(' + mRgb + ', 0)');
        ctx.strokeStyle = mGrad;
        ctx.beginPath();
        ctx.moveTo(mx, height * 0.08);
        ctx.lineTo(mx, height * 0.92);
        ctx.stroke();
      }

      // Faint concentric phase arcs rooted at the origin focus
      var ringAlpha = (1 - morph * 0.65) * (light ? 0.085 : 0.052);
      if (ringAlpha > 0.005) {
        var rRgb = light ? '125, 93, 43' : '214, 185, 140';
        ctx.strokeStyle = 'rgba(' + rRgb + ', ' + ringAlpha.toFixed(3) + ')';
        ctx.lineWidth = 0.75;
        var originX = padX;
        var radii = [spanX * 0.34, spanX * 0.64, spanX * 0.92];
        for (var r = 0; r < radii.length; r++) {
          var maxA = Math.min(0.44, Math.asin(Math.min(0.96, (height * 0.43) / Math.max(1, radii[r]))));
          ctx.beginPath();
          ctx.arc(originX, midY, radii[r], -maxA, maxA);
          ctx.stroke();
        }
      }

      // Layer 2: Neutral hairlines first, then warm-bronze / champagne hero filaments
      var neutralRgb = light ? '24, 24, 28' : '244, 244, 242';
      var accentRgb = light ? '125, 93, 43' : '214, 185, 140';
      var accentRichRgb = light ? '99, 71, 29' : '236, 214, 174';

      var passOrder = [0, 1];
      for (var pass = 0; pass < passOrder.length; pass++) {
        for (var i = 0; i < STRAND_COUNT; i++) {
          var s = strands[i];
          if (pass === 0 && s.isAccent) continue;
          if (pass === 1 && !s.isAccent) continue;

          var grad = ctx.createLinearGradient(padX, 0, padX + spanX, 0);
          if (s.isAccent) {
            var ca = light ? 0.80 : 0.72;
            grad.addColorStop(0, 'rgba(' + accentRgb + ', ' + (ca * 0.40).toFixed(3) + ')');
            grad.addColorStop(0.18, 'rgba(' + accentRgb + ', ' + (ca * 0.92).toFixed(3) + ')');
            grad.addColorStop(0.65, 'rgba(' + accentRichRgb + ', ' + ca.toFixed(3) + ')');
            grad.addColorStop(0.92, 'rgba(' + accentRgb + ', ' + (ca * 0.72).toFixed(3) + ')');
            grad.addColorStop(1, 'rgba(' + accentRgb + ', ' + (ca * 0.16).toFixed(3) + ')');
          } else {
            var baseA = s.isSecondary
              ? (light ? 0.34 : 0.31)
              : (light ? 0.21 : 0.185);
            grad.addColorStop(0, 'rgba(' + neutralRgb + ', ' + (baseA * 0.34).toFixed(3) + ')');
            grad.addColorStop(0.24, 'rgba(' + neutralRgb + ', ' + baseA.toFixed(3) + ')');
            grad.addColorStop(0.76, 'rgba(' + neutralRgb + ', ' + (baseA * 0.94).toFixed(3) + ')');
            grad.addColorStop(1, 'rgba(' + neutralRgb + ', ' + (baseA * 0.22).toFixed(3) + ')');
          }

          ctx.beginPath();
          for (var k = 0; k <= STATIONS; k++) {
            var u = k / STATIONS;
            var px = padX + u * spanX;
            var py = midY + evalStrandY(s, u, morph, tSec) * scaleY;
            if (k === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          }

          if (s.isAccent) {
            ctx.save();
            ctx.lineWidth = light ? 3.8 : 4.2;
            ctx.strokeStyle = 'rgba(' + accentRgb + ', ' + (light ? 0.10 : 0.11) + ')';
            ctx.stroke();
            ctx.restore();

            ctx.lineWidth = light ? 1.25 : 1.15;
            ctx.strokeStyle = grad;
            ctx.stroke();
          } else {
            ctx.lineWidth = s.isSecondary ? 0.88 : 0.68;
            ctx.strokeStyle = grad;
            ctx.stroke();
          }
        }
      }

      // Layer 3: Coherent phase pulses gliding smoothly across lanes
      for (var p = 0; p < STRAND_COUNT; p++) {
        var sp = strands[p];
        if (!sp.isAccent && (p % 3 !== 1)) continue;
        var headU = (sp.phase + tSec * sp.speed) % 1.16 - 0.08;
        if (headU < 0.02 || headU > 0.99) continue;

        var tailSpan = sp.isAccent ? 0.12 : 0.075;
        var u0 = Math.max(0, headU - tailSpan);
        var u1 = Math.min(1, headU);
        var hx = padX + u1 * spanX;
        var hy = midY + evalStrandY(sp, u1, morph, tSec) * scaleY;
        var tx = padX + u0 * spanX;
        var fadeEdge = smoothstep(0.02, 0.14, u1) * (1 - smoothstep(0.84, 0.99, u1));
        if (fadeEdge <= 0.01) continue;

        var tGrad = ctx.createLinearGradient(tx, 0, hx, 0);
        var pRgb = sp.isAccent ? accentRichRgb : neutralRgb;
        var peakA = (sp.isAccent ? (light ? 0.90 : 0.92) : (light ? 0.44 : 0.44)) * fadeEdge;
        tGrad.addColorStop(0, 'rgba(' + pRgb + ', 0)');
        tGrad.addColorStop(1, 'rgba(' + pRgb + ', ' + peakA.toFixed(3) + ')');

        ctx.beginPath();
        var segs = 10;
        for (var j = 0; j <= segs; j++) {
          var su = lerp(u0, u1, j / segs);
          var sx = padX + su * spanX;
          var sy = midY + evalStrandY(sp, su, morph, tSec) * scaleY;
          if (j === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        }
        ctx.strokeStyle = tGrad;
        ctx.lineWidth = sp.isAccent ? 1.85 : 1.15;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(hx, hy, sp.isAccent ? 1.85 : 1.15, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(' + pRgb + ', ' + peakA.toFixed(3) + ')';
        ctx.fill();
      }

      // Layer 4: Precision micro-nodes at branching/stratum depths
      var rootVis = 1 - smoothstep(0.38, 0.88, morph) * 0.82;
      if (rootVis > 0.05) {
        ctx.beginPath();
        ctx.arc(padX, midY, 10, 0, Math.PI * 2);
        ctx.strokeStyle = 'rgba(' + accentRgb + ', ' + ((light ? 0.38 : 0.28) * rootVis).toFixed(3) + ')';
        ctx.lineWidth = 0.85;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(padX, midY, 2.8, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(' + accentRichRgb + ', ' + (0.94 * rootVis).toFixed(3) + ')';
        ctx.fill();
      }

      var emitVis = smoothstep(0.32, 0.78, morph);
      if (emitVis > 0.02) {
        for (var e = 0; e < STRAND_COUNT; e++) {
          var se = strands[e];
          var ey = midY + evalStrandY(se, 0, morph, tSec) * scaleY;
          ctx.beginPath();
          ctx.arc(padX, ey, se.isAccent ? 1.8 : 0.95, 0, Math.PI * 2);
          ctx.fillStyle = se.isAccent
            ? 'rgba(' + accentRichRgb + ', ' + (0.88 * emitVis).toFixed(3) + ')'
            : 'rgba(' + neutralRgb + ', ' + ((light ? 0.32 : 0.26) * emitVis).toFixed(3) + ')';
          ctx.fill();
        }
      }

      // Depth 1 trunk nodes (u = 0.33)
      var uTrunk = 0.33;
      var trunkX = padX + uTrunk * spanX;
      for (var tIdx = 0; tIdx < 3; tIdx++) {
        var rep = strands[tIdx * 9 + 4];
        var ty = midY + evalStrandY(rep, uTrunk, morph, tSec) * scaleY;
        var isCenter = tIdx === 1;
        ctx.beginPath();
        ctx.arc(trunkX, ty, isCenter ? 5.2 : 4.2, 0, Math.PI * 2);
        ctx.strokeStyle = isCenter
          ? 'rgba(' + accentRgb + ', ' + (light ? 0.48 : 0.42) + ')'
          : 'rgba(' + neutralRgb + ', ' + (light ? 0.28 : 0.22) + ')';
        ctx.lineWidth = 0.8;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(trunkX, ty, 1.9, 0, Math.PI * 2);
        ctx.fillStyle = isCenter
          ? 'rgba(' + accentRichRgb + ', 0.95)'
          : 'rgba(' + neutralRgb + ', ' + (light ? 0.62 : 0.64) + ')';
        ctx.fill();
      }

      // Depth 2 mid-junction nodes (u = 0.63)
      var uMid = 0.63;
      var midX = padX + uMid * spanX;
      for (var a = 0; a < midAnchors.length; a++) {
        var anc = midAnchors[a];
        var strandRef = strands[a * 3 + 1];
        var ay = midY + evalStrandY(strandRef, uMid, morph, tSec) * scaleY;
        if (anc.accent) {
          ctx.beginPath();
          ctx.arc(midX, ay, 4.4, 0, Math.PI * 2);
          ctx.strokeStyle = 'rgba(' + accentRgb + ', ' + (light ? 0.46 : 0.40) + ')';
          ctx.lineWidth = 0.75;
          ctx.stroke();
        }
        ctx.beginPath();
        ctx.arc(midX, ay, anc.accent ? 1.85 : 1.2, 0, Math.PI * 2);
        ctx.fillStyle = anc.accent
          ? 'rgba(' + accentRichRgb + ', 0.94)'
          : 'rgba(' + neutralRgb + ', ' + (light ? 0.38 : 0.36) + ')';
        ctx.fill();
      }

      // Terminal wavefront markers (u = 0.92)
      var uTerm = 0.92;
      var termX = padX + uTerm * spanX;
      for (var f = 0; f < STRAND_COUNT; f++) {
        var sf = strands[f];
        var fy = midY + evalStrandY(sf, uTerm, morph, tSec) * scaleY;
        ctx.beginPath();
        ctx.arc(termX, fy, sf.isAccent ? 2.15 : 1.05, 0, Math.PI * 2);
        ctx.fillStyle = sf.isAccent
          ? 'rgba(' + accentRichRgb + ', ' + (light ? 0.92 : 0.95) + ')'
          : 'rgba(' + neutralRgb + ', ' + (light ? 0.30 : 0.28) + ')';
        ctx.fill();
      }
    }

    function loop(nowMs) {
      if (!isVisible || document.hidden || prefersReduced) {
        rafId = null;
        return;
      }
      render(nowMs);
      rafId = window.requestAnimationFrame(loop);
    }

    function start() {
      if (prefersReduced) {
        render(startTime);
        return;
      }
      if (rafId === null && isVisible && !document.hidden) {
        lastTime = window.performance ? window.performance.now() : Date.now();
        rafId = window.requestAnimationFrame(loop);
      }
    }

    function stop() {
      if (rafId !== null) {
        window.cancelAnimationFrame(rafId);
        rafId = null;
      }
    }

    if (host) {
      host.addEventListener('pointermove', function (evt) {
        var rect = host.getBoundingClientRect();
        if (!rect.width || !rect.height) return;
        pointer.active = true;
        pointer.tx = Math.min(1, Math.max(0, (evt.clientX - rect.left) / rect.width));
        pointer.ty = Math.min(1, Math.max(0, (evt.clientY - rect.top) / rect.height));
        pointer.targetInfluence = 1;
      });

      host.addEventListener('pointerleave', function () {
        pointer.active = false;
        pointer.targetInfluence = 0;
      });
    }

    if (typeof IntersectionObserver === 'function' && host) {
      var io = new IntersectionObserver(function (entries) {
        var visible = entries.some(function (e) { return e.isIntersecting; });
        isVisible = visible;
        if (visible) start();
        else stop();
      }, { threshold: 0.02 });
      io.observe(host);
    }

    document.addEventListener('visibilitychange', function () {
      if (document.hidden) stop();
      else start();
    });

    if (typeof ResizeObserver === 'function' && host) {
      var ro = new ResizeObserver(function () {
        resize();
        render(window.performance ? window.performance.now() : Date.now());
      });
      ro.observe(host);
    } else {
      window.addEventListener('resize', function () {
        resize();
        render(window.performance ? window.performance.now() : Date.now());
      });
    }

    if (typeof MutationObserver === 'function') {
      var mo = new MutationObserver(function () {
        render(window.performance ? window.performance.now() : Date.now());
      });
      mo.observe(root, { attributes: true, attributeFilter: ['data-theme'] });
    }

    resize();
    render(startTime);
    start();
  }

  function init() {
    initTheme();
    initMobileNav();
    initPublicationDrawers();
    initAuthorExpanders();
    initCopyButtons();
    initScrollSpy();
    initAtelierField();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
