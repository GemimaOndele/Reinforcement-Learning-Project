"""Exercise trained candidate via actual Streamlit UI and record real-image evidence."""
import csv, json, os, time
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
import kagglehub
from src.scenefocus.inference import CLASSES
from scripts.verify_scientific_candidate import verify
root=Path(os.environ["CANDIDATE_ROOT"]).resolve()
verify(root)
data=Path(kagglehub.dataset_download("puneet6060/intel-image-classification",path=None)).resolve()
with (root/"results/data_manifest.csv").open(newline="",encoding="utf-8") as f:
    rows=[r for r in csv.DictReader(f) if r["split"]=="test"]
out=Path("trained-receipt");out.mkdir(exist_ok=True)
report={"scope":"trained-candidate-ci-browser","scientific_run":48353560936,"checks":{},"images":[]}
try:
    with sync_playwright() as pw:
        browser=pw.chromium.launch()
        page=browser.new_page(viewport={"width":1440,"height":1080},accept_downloads=True)
        page.goto("http://127.0.0.1:8501",timeout=120000)
        expect(page.get_by_text("Moteurs vérifiés par empreintes",exact=True)).to_be_visible(timeout=120000)
        page.get_by_test_id("stSidebar").get_by_text("Analyse d'images",exact=True).click()
        expect(page.get_by_text("Nouvelle inspection",exact=True)).to_be_visible()
        for label in CLASSES:
            row=next(r for r in rows if r["label"]==label)
            image=data/row["filepath"]
            page.locator('input[type="file"]').set_input_files(str(image))
            page.get_by_role("button",name="Analyser les photos").click()
            expect(page.get_by_text("ROI finale retenue",exact=True)).to_be_visible(timeout=120000)
            with page.expect_download() as dl:
                page.get_by_role("button",name="Exporter cette analyse (JSON)").click()
            path=out/f"{label}.json";dl.value.save_as(path)
            result=json.loads(path.read_text())
            assert set(result["baseline"]["probabilities"])==set(CLASSES)
            assert set(result["focused"]["probabilities"])==set(CLASSES)
            assert result["steps"]>=1 and result["trajectory"] and len(result["final_window"])==4
            assert result["provenance"]["cnn_sha256"]=="9791a7b19d3af9bd3c59a8de924cae43b73d9485d2e8887fb6f1a036192fd6ca"
            assert result["provenance"]["policy_sha256"]=="e9251e76955b0d49adb0a8a6b18dc7903a2bb2a6b6fc7ecf90b2b1d87ad0e219"
            page.screenshot(path=str(out/f"analysis-{label}.png"),full_page=True)
            report["images"].append({"true_label":label,"baseline":result["baseline"]["label"],"focused":result["focused"]["label"],"actions":result["steps"],"stop_reason":result["stop_reason"]})
        report["checks"]["six_real_images_and_json"]="passed"
        page.get_by_test_id("stSidebar").get_by_text("Historique",exact=True).click()
        with page.expect_download() as dl:
            page.get_by_role("button",name="Exporter le CSV").click()
        dl.value.save_as(out/"history.csv")
        with (out/"history.csv").open(encoding="utf-8-sig",newline="") as f: assert len(list(csv.DictReader(f)))>=6
        page.screenshot(path=str(out/"history.png"),full_page=True)
        report["checks"]["csv"]="passed"
        page.get_by_test_id("stSidebar").get_by_text("Robustesse",exact=True).click()
        page.locator('input[type="file"]').set_input_files(str(image))
        page.get_by_role("button",name="Comparer les prédictions").click()
        expect(page.get_by_text("Dernière comparaison réussie : Flou · 2/5",exact=True)).to_be_visible(timeout=120000)
        page.screenshot(path=str(out/"robustesse-flou.png"),full_page=True)
        report["checks"]["blur"]="passed"
        page.get_by_test_id("stSidebar").get_by_text("Laboratoire",exact=True).click()
        expect(page.get_by_text("CNN — test officiel",exact=True)).to_be_visible(timeout=30000)
        page.screenshot(path=str(out/"laboratoire.png"),full_page=True)
        report["checks"]["laboratory"]="passed"
        browser.close()
    report["complete"]=True
finally:
    (out/"receipt.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
