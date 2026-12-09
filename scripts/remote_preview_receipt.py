"""Public HTTPS preview receipt; no trained-model or scientific claims."""
import io
import json
import os
from pathlib import Path
from datetime import datetime, timezone
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright, expect

APP = "https://scenefocus-ai.onrender.com"
PROTOTYPE = "https://scenefocus-ai-prototype.onrender.com"
out = Path("preview-receipt")
out.mkdir(exist_ok=True)
report = {"scope":"preview-only", "timestamp_utc":datetime.now(timezone.utc).isoformat(),
          "synthetic_fixture":True, "checks":[]}
pages = [("Vue générale","État opérationnel"),("Analyse d'images","Nouvelle inspection"),
         ("Robustesse","Laboratoire de perturbations"),("Laboratoire","Résultats expérimentaux"),
         ("Historique","Historique privé des inspections"),("Configuration","Configuration et traçabilité")]
try:
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width":1440,"height":1000}, device_scale_factor=1)
        response = page.goto(APP, timeout=120000)
        assert response and response.ok and page.url.startswith("https://")
        report["checks"].append({"check":"app_https","status":response.status})
        expect(page.get_by_text("Intelligent Field Inspection", exact=True).first).to_be_visible(timeout=120000)
        expected = os.getenv("EXPECTED_PREVIEW_COMMIT","")
        if expected:
            expect(page.get_by_text("Version : "+expected[:7], exact=True)).to_be_visible(timeout=120000)
        for i,(name,heading) in enumerate(pages):
            page.get_by_test_id("stSidebar").get_by_text(name,exact=True).click()
            expect(page.get_by_text(heading,exact=True)).to_be_visible(timeout=30000)
            page.screenshot(path=str(out / f"app-{i+1}.png"),full_page=True)
            report["checks"].append({"check":name,"status":"passed"})
        page.get_by_test_id("stSidebar").get_by_text("Robustesse",exact=True).click()
        expect(page.get_by_text("Laboratoire de perturbations",exact=True)).to_be_visible()
        image = Image.new("RGB",(320,200),"skyblue")
        ImageDraw.Draw(image).polygon([(0,180),(130,25),(250,180)],fill="slategray")
        buf = io.BytesIO()
        image.save(buf,format="PNG")
        page.locator('input[type="file"]').set_input_files({"name":"fixture-synthetique.png","mimeType":"image/png","buffer":buf.getvalue()})
        expect(page.get_by_text("Original",exact=True)).to_be_visible(timeout=30000)
        expect(page.get_by_text("Flou · 2/5",exact=True)).to_be_visible(timeout=30000)
        page.screenshot(path=str(out/"perturbation-synthetique.png"),full_page=True)
        report["checks"].append({"check":"synthetic_upload_blur","status":"passed"})
        response = page.goto(PROTOTYPE,timeout=90000)
        assert response and response.ok and page.url.startswith("https://")
        expect(page.get_by_text("MAQUETTE — sans inférence",exact=True)).to_be_visible()
        page.get_by_role("button",name="Analyse d’images",exact=True).click()
        expect(page.get_by_text("Nouvelle inspection",exact=True)).to_be_visible()
        page.screenshot(path=str(out/"prototype.png"),full_page=True)
        report["checks"].append({"check":"prototype_https_navigation","status":"passed"})
        browser.close()
    report["complete"]=True
finally:
    (out/"receipt.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
