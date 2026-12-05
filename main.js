/* ==========================================================================
   Zhengyang (Steven) Su — Site Interactions (Zero dependencies)
   Theme persistence, mobile drawer, scroll-spy, publication disclosures,
   author expansion, and BibTeX clipboard copy.
   ========================================================================== */
(function () {
  'use strict';

  var THEME_KEY = 'theme';
  var MOBILE_BREAKPOINT = 720;
  var root = document.documentElement;

  function announce(message) {
    var live = document.getElementById('live-status');
    if (!live) {
      return;
    }
    live.textContent = '';
    window.setTimeout(function () {
      live.textContent = message;
    }, 20);
  }

  /* ---------- Theme Toggle ---------- */

  function getPreferredTheme() {
    try {
      var saved = window.localStorage.getItem(THEME_KEY);
      if (saved === 'light' || saved === 'dark') {
        return saved;
      }
    } catch (_) {
      /* ignore storage restrictions */
    }
    if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) {
      return 'dark';
    }
    return 'light';
  }

  function applyTheme(theme, persist) {
    var next = theme === 'dark' ? 'dark' : 'light';
    root.dataset.theme = next;

    var toggle = document.getElementById('theme-toggle');
    if (toggle) {
      var isDark = next === 'dark';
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
      metaTheme.setAttribute('content', next === 'dark' ? '#0e1011' : '#fafaf8');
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
    applyTheme(root.dataset.theme || getPreferredTheme(), false);

    var toggle = document.getElementById('theme-toggle');
    if (toggle) {
      toggle.addEventListener('click', function () {
        var current = root.dataset.theme === 'dark' ? 'dark' : 'light';
        var next = current === 'dark' ? 'light' : 'dark';
        applyTheme(next, true);
        announce('Switched to ' + next + ' mode');
      });
    }

    if (window.matchMedia) {
      var mql = window.matchMedia('(prefers-color-scheme: dark)');
      var onChange = function (evt) {
        var saved = null;
        try {
          saved = window.localStorage.getItem(THEME_KEY);
        } catch (_) {
          saved = null;
        }
        if (saved !== 'light' && saved !== 'dark') {
          applyTheme(evt.matches ? 'dark' : 'light', false);
        }
      };
      if (typeof mql.addEventListener === 'function') {
        mql.addEventListener('change', onChange);
      } else if (typeof mql.addListener === 'function') {
        mql.addListener(onChange);
      }
    }
  }

  /* ---------- Mobile Drawer ---------- */

  function initMobileNav() {
    var btn = document.getElementById('menu-toggle');
    var drawer = document.getElementById('mobile-drawer');
    if (!btn || !drawer) {
      return;
    }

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
        if (!targetId) {
          return;
        }
        var target = document.getElementById(targetId);
        if (!target) {
          return;
        }

        var isExpanded = btn.getAttribute('aria-expanded') === 'true';
        var item = btn.closest('.pub-item');

        if (item && !isExpanded) {
          var siblings = item.querySelectorAll('[data-drawer-toggle]');
          siblings.forEach(function (otherBtn) {
            if (otherBtn === btn) {
              return;
            }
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
        if (!container) {
          return;
        }
        var extra = container.querySelector('.authors-extra');
        var compact = container.querySelector('.authors-compact');
        var expanded = btn.getAttribute('aria-expanded') === 'true';

        if (!extra) {
          return;
        }

        if (expanded) {
          extra.hidden = true;
          if (compact) {
            compact.hidden = false;
          }
          btn.setAttribute('aria-expanded', 'false');
          btn.textContent = btn.dataset.labelExpand || '(+12 authors)';
        } else {
          extra.hidden = false;
          if (compact) {
            compact.hidden = true;
          }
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
        if (!source) {
          return;
        }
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
    if (!links.length) {
      return;
    }

    var targets = links
      .map(function (link) {
        var id = link.getAttribute('href').slice(1);
        var section = id ? document.getElementById(id) : null;
        return section ? { link: link, section: section } : null;
      })
      .filter(Boolean);

    if (!targets.length) {
      return;
    }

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
      var threshold = Math.min(200, Math.round(window.innerHeight * 0.28));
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
      if (rafId !== null) {
        return;
      }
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

  function init() {
    initTheme();
    initMobileNav();
    initPublicationDrawers();
    initAuthorExpanders();
    initCopyButtons();
    initScrollSpy();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
