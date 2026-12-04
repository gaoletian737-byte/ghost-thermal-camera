"""Record the demo video (about 2.5 min, 1280 x 720, captions, no sound) with Playwright + Edge.

Needs the app running:  python -m uvicorn app.main:app --host 127.0.0.1 --port 8077
Output: data/demo_video/ghost_thermal_camera_demo.webm (YouTube accepts webm).
Captions are drawn into the page by this script only; the app itself is unchanged.

Run:  python scripts/record_demo_video.py
"""
import shutil
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "demo_video"
URL = "http://127.0.0.1:8077/"
W, H = 1280, 720

CAPTION_JS = """
(text) => {
  let c = document.getElementById('demo-caption');
  if (!c) {
    c = document.createElement('div'); c.id = 'demo-caption';
    Object.assign(c.style, {position: 'fixed', left: '50%', bottom: '28px', transform: 'translateX(-50%)',
      maxWidth: '1100px', padding: '12px 22px', borderRadius: '14px', background: 'rgba(0,0,0,.82)',
      color: '#fff', font: '600 26px/1.35 system-ui, Segoe UI, sans-serif', textAlign: 'center',
      zIndex: 9999, boxShadow: '0 0 24px rgba(180,140,255,.35)', border: '1px solid rgba(180,140,255,.6)'});
    document.body.appendChild(c);
  }
  c.style.display = text ? 'block' : 'none';
  c.textContent = text;
}
"""
CARD_JS = """
([title, sub]) => {
  let c = document.getElementById('demo-card');
  if (!c) {
    c = document.createElement('div'); c.id = 'demo-card';
    Object.assign(c.style, {position: 'fixed', inset: '0', display: 'grid', placeItems: 'center',
      background: 'radial-gradient(900px 500px at 50% 40%, #2a1d45, #0a0a12)', zIndex: 10000,
      color: '#ece8f4', textAlign: 'center', font: '600 30px/1.4 system-ui, Segoe UI, sans-serif'});
    document.body.appendChild(c);
  }
  if (!title) { c.remove(); return; }
  c.innerHTML = '<div><div style="font-size:64px;text-shadow:0 0 30px rgba(180,140,255,.6)">' + title +
    '</div><div style="margin-top:18px;color:#ff8a1f;font-size:30px">' + sub + '</div></div>';
}
"""


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "raw"
    tmp.mkdir(exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge", headless=True)
        ctx = b.new_context(viewport={"width": W, "height": H}, record_video_dir=str(tmp),
                            record_video_size={"width": W, "height": H})
        pg = ctx.new_page()
        cap = lambda t: pg.evaluate(CAPTION_JS, t)  # noqa: E731
        card = lambda t, s="": pg.evaluate(CARD_JS, [t, s])  # noqa: E731
        hold = time.sleep

        def scroll_to(sel, offset=-70):
            pg.evaluate("([s, o]) => { const e = document.querySelector(s);"
                        " window.scrollTo({top: e.getBoundingClientRect().top + window.scrollY + o,"
                        " behavior: 'smooth'}); }", [sel, offset])
            hold(1.2)

        pg.goto(URL)
        card("👻 Ghost Thermal Camera", "One snapshot. Twelve colours of heat.")
        pg.wait_for_function("document.querySelectorAll('.scene img[src]').length >= 2", timeout=90000)
        hold(4)
        card("A thermal camera sees how bright.", "It never sees what colour the heat is.")
        hold(4)
        card(None)
        cap("Kiroween 2026 · Frankenstein: metasurface optics + compressive imaging + a neural net + physics")
        hold(5)
        cap("A random metasurface in front of ONE infrared detector mixes 12 bands (3.3–5.1 µm) into one shot")
        hold(5)
        scroll_to("#pick")
        cap("Pick a haunted night. This one was never used to train anything.")
        pg.click(".scene[data-id='demo']")
        hold(3.5)
        pg.click("#capture")
        pg.wait_for_selector("#img-snapshot[src]", timeout=60000)
        hold(1.2)
        scroll_to("#compare", -10)
        cap("Left: an ordinary thermal camera. Two hot spots, exactly as bright. Which one is a real fire?")
        hold(5.5)
        cap("Middle: what the ghost camera records, one coded 'ghost image'.")
        hold(4.5)
        cap("Hold the séance: least squares + SRNet decode all 12 bands from that single snapshot…")
        pg.click("#seance")
        pg.wait_for_selector("#score:not([hidden])", timeout=180000)
        hold(1.6)
        cap("The colours of heat: an open flame at ~1200 K, embers at ~900 K, a hot chimney that is NOT a fire…")
        hold(6)
        cap("…and the ghost fire: swamp gas (methane) that the thermal camera could not see at all.")
        hold(5.5)
        scroll_to("#indices")
        cap("Flame index: hot CO₂ in a real flame sticks out at 4.18 µm. Embers and chimneys don't.")
        hold(6)
        cap("Colour temperature from 3.90 / 4.97 µm: no emissivity needed.")
        hold(5)
        cap("Ghost-fire score: only 3.28 and 3.44 µm brighten. Broadband changes by just 0.1%.")
        hold(6)
        scroll_to("#bands")
        cap("All 12 decoded bands, each stretched to 0–255…")
        hold(4.5)
        pg.click("#show-true")
        cap("…and the truth of the simulation, for comparison.")
        hold(4.5)
        pg.click("#show-decoded")
        scroll_to("#compare", -10)
        box = pg.locator("#frame-decoded").bounding_box()
        bw, bh = box["width"], box["height"]
        cap("Click the fire: decoded spectrum (orange) vs truth (white).")
        pg.locator("#frame-decoded").click(position={"x": bw * 250 / 512, "y": bh * 292 / 512})
        hold(0.8)
        scroll_to("#spectrum")
        hold(4.5)
        scroll_to("#compare", -10)
        cap("Now the embers: same brightness, but no CO₂ bump and a cooler slope.")
        pg.locator("#frame-decoded").click(position={"x": bw * 360 / 512, "y": bh * 292 / 512})
        hold(0.8)
        scroll_to("#spectrum")
        hold(5)
        scroll_to("#score")
        cap("Scored against the simulation's truth: every check passes, on scenes never seen in training.")
        hold(6)
        scroll_to("#pick")
        cap("Summon a brand-new random night…")
        pg.click("#new-night")
        pg.wait_for_function("document.querySelectorAll('.scene').length >= 6 && "
                             "document.querySelector('.scene:last-child img').src", timeout=90000)
        hold(2)
        pg.click("#capture")
        pg.wait_for_selector("#img-snapshot[src]", timeout=60000)
        scroll_to("#compare", -10)
        pg.click("#seance")
        pg.wait_for_selector("#score:not([hidden])", timeout=180000)
        hold(1.6)
        cap("…and the ghost camera reads it again from one snapshot.")
        hold(6)
        scroll_to("#how")
        cap("Honest notes: simulated scenes with assumed values, noise-free snapshots. All code and tests are on GitHub.")
        hold(6)
        cap(None)
        card("Built with Kiro", "spec · steering · hooks · property tests · Kiro Crew<br>github.com/gaoletian737-byte/ghost-thermal-camera")
        hold(6)
        video = pg.video.path()
        ctx.close()
        b.close()
    dst = OUT / "ghost_thermal_camera_demo.webm"
    shutil.move(video, dst)
    print("saved", dst, f"{dst.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
