/**
 * KawanPaw Drop-In Embed Widget v1.0 (Shadow DOM + Sandboxed iframe)
 * Zero CSS bleed, zero live scraping, zero server inference cost.
 *
 * Usage on PetFinder.my or any shelter site:
 *   <div data-kawanpaw-widget data-pet-id="demo" data-shelter="SPCA Selangor" data-mode="card"></div>
 *   <script src="https://YOUR-DOMAIN/embed.v1.js" async></script>
 */
(function () {
  const scriptEl = document.currentScript;
  const baseUrl = scriptEl
    ? new URL('./', scriptEl.src).href
    : window.location.origin + '/';

  const nodes = document.querySelectorAll('[data-kawanpaw-widget]');
  nodes.forEach((host) => {
    if (host.dataset.kpMounted) return;
    host.dataset.kpMounted = '1';

    const petId = host.dataset.petId || '';
    const shelter = host.dataset.shelter || 'Verified Rescue';
    const mode = host.dataset.mode || 'card';
    const shadow = host.attachShadow({ mode: 'open' });

    const style = document.createElement('style');
    style.textContent = `
      :host { all: initial; display: block; font-family: system-ui, -apple-system, sans-serif; }
      .kp-box {
        border: 1px solid #d5e5e3; border-radius: 14px; background: #faf7f2;
        padding: 14px 16px; color: #102a2e; box-shadow: 0 4px 18px rgba(16,42,46,0.06);
      }
      .kp-top { display: flex; align-items: center; justify-content: space-between; gap: 10px; }
      .kp-brand { font-weight: 700; font-size: 13px; color: #0d9488; letter-spacing: .02em; }
      .kp-badge { font-size: 11px; background: #e6f2f0; color: #0f766e; padding: 3px 8px; border-radius: 999px; font-weight: 600; }
      .kp-title { font-weight: 700; font-size: 15px; margin: 8px 0 4px; }
      .kp-sub { font-size: 12.5px; color: #466064; margin: 0 0 12px; line-height: 1.4; }
      .kp-btn {
        appearance: none; border: 0; border-radius: 10px; padding: 9px 14px;
        background: #0d9488; color: #fff; font-weight: 600; font-size: 13px; cursor: pointer;
      }
      .kp-btn:hover { background: #0f766e; }
      iframe { width: 100%; height: 420px; border: 1px solid #d5e5e3; border-radius: 12px; margin-top: 10px; background: #faf7f2; }
    `;
    shadow.appendChild(style);

    const box = document.createElement('div');
    box.className = 'kp-box';
    box.innerHTML = `
      <div class="kp-top">
        <span class="kp-brand">🐾 KawanPaw · ${escapeHtml(shelter)}</span>
        <span class="kp-badge">$0/mo Edge AI</span>
      </div>
      <div class="kp-title">Turn this pet profile into a Care-Runway campaign</div>
      <p class="kp-sub">Calibrated care-days reserve, DuitNow micro-pledge card & anti-bot sponsor match — runs 100% locally in your browser.</p>
      <button class="kp-btn" type="button">Launch KawanPaw Studio</button>
    `;
    shadow.appendChild(box);

    const btn = box.querySelector('.kp-btn');
    const mountFrame = () => {
      if (box.querySelector('iframe')) return;
      const iframe = document.createElement('iframe');
      iframe.title = 'KawanPaw Embed Studio';
      iframe.sandbox = 'allow-scripts allow-same-origin allow-forms allow-downloads';
      const qs = new URLSearchParams({ embed: '1', petId, shelter });
      iframe.src = baseUrl + '?' + qs.toString();
      box.appendChild(iframe);
      btn.textContent = 'Hide Studio';
    };

    btn.addEventListener('click', () => {
      const f = box.querySelector('iframe');
      if (f) {
        f.remove();
        btn.textContent = 'Launch KawanPaw Studio';
      } else {
        mountFrame();
      }
    });

    if (mode === 'full') mountFrame();
  });

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    }[c]));
  }
})();
