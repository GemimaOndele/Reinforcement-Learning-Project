"""Verify production PostgreSQL through the public application's own UI.
The recovery key remains in browser-process memory; never record it or the DSN.
One isolated QA record is retained, no user data is changed.
"""
import csv, io, json, time, urllib.request
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright, expect
URL="https://scenefocus-ai-trained-candidate.onrender.com"
out=Path("postgres-production-receipt");out.mkdir(exist_ok=True)
report={"scope":"production-postgres","url":URL,"timestamp_utc":datetime.now(timezone.utc).isoformat(),"fixture":"synthetic QA image, not scientific accuracy evidence","checks":{}}
def navigate(page,name):
    page.get_by_test_id("stSidebar").get_by_text(name,exact=True).click()
def csv_rows(page,path):
    with page.expect_download() as dl:
        page.get_by_role("button",name="Exporter le CSV").click()
    dl.value.save_as(path)
    with path.open(encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f))
try:
    with sync_playwright() as pw:
        browser=pw.chromium.launch()
        context=browser.new_context(viewport={"width":1440,"height":1080},accept_downloads=True)
        page=context.new_page()
        for attempt in range(12):
            try:
                response=page.goto(URL,timeout=90000)
                assert response and response.ok and page.url.startswith("https://")
                expect(page.get_by_text("Moteurs vérifiés par empreintes",exact=True)).to_be_visible(timeout=60000)
                navigate(page,"Configuration")
                expect(page.get_by_text("Connexion PostgreSQL et table d'historique disponibles.",exact=True)).to_be_visible(timeout=20000)
                break
            except Exception:
                if attempt==11: raise
                time.sleep(15)
        report["checks"]["production_connection"]="passed"
        page.screenshot(path=str(out/"configuration.png"),full_page=True)
        navigate(page,"Analyse d'images")
        img=Image.new("RGB",(320,200),"skyblue")
        ImageDraw.Draw(img).polygon([(0,180),(130,25),(250,180)],fill="slategray")
        buf=io.BytesIO();img.save(buf,format="PNG")
        page.locator('input[type="file"]').set_input_files({"name":"qa-persistence-synthetic.png","mimeType":"image/png","buffer":buf.getvalue()})
        page.get_by_role("button",name="Analyser les photos").click(timeout=120000)
        expect(page.get_by_text("ROI finale retenue",exact=True)).to_be_visible(timeout=120000)
        expect(page.get_by_text("Sauvegarde distante indisponible : analyse conservée dans la session uniquement.",exact=True)).to_have_count(0)
        navigate(page,"Historique")
        original=csv_rows(page,out/"session.csv")
        assert len(original)==1 and original[0]["image"]=="qa-persistence-synthetic.png"
        assert original[0]["cnn_sha256"]=="9791a7b19d3af9bd3c59a8de924cae43b73d9485d2e8887fb6f1a036192fd6ca"
        assert original[0]["policy_sha256"]=="e9251e76955b0d49adb0a8a6b18dc7903a2bb2a6b6fc7ecf90b2b1d87ad0e219"
        page.get_by_text("Clé privée de récupération",exact=True).click()
        key=page.get_by_test_id("stCode").locator("code").inner_text().strip()
        assert len(key)==43
        context.close()
        # A new browser context has a different private key and no local history.
        context=browser.new_context(viewport={"width":1440,"height":1080},accept_downloads=True)
        page=context.new_page();page.goto(URL,timeout=120000)
        navigate(page,"Historique")
        expect(page.get_by_text("Aucune analyse.",exact=True)).to_be_visible(timeout=30000)
        report["checks"]["session_isolation"]="passed"
        page.get_by_text("Clé privée de récupération",exact=True).click()
        page.get_by_label("Retrouver un historique",exact=True).fill(key)
        page.get_by_role("button",name="Restaurer",exact=True).click()
        expect(page.get_by_text("1 enregistrements restaurés.",exact=True)).to_be_visible(timeout=30000)
        # Close expander BEFORE any capture. No trace, video or key in artifacts.
        page.get_by_text("Clé privée de récupération",exact=True).click()
        restored=csv_rows(page,out/"restored.csv")
        assert len(restored)==1 and "image" not in restored[0]
        assert all(restored[0].get(k)==v for k,v in original[0].items() if k!="image")
        report["checks"]["postgres_write"]="passed"
        report["checks"]["history_recovery_new_session"]="passed"
        report["checks"]["filename_not_persisted"]="passed"
        # Capture only the data frame: private recovery widget is excluded.
        page.get_by_test_id("stDataFrame").screenshot(path=str(out/"restored-history.png"))
        context.close();browser.close()
    report["complete"]=True
finally:
    (out/"receipt.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
