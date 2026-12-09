"""HTTPS receipt for the trained candidate. No production DB claims."""
import csv, json, os, time, urllib.request
from pathlib import Path
import kagglehub
import numpy as np
from playwright.sync_api import sync_playwright, expect
from scripts.verify_scientific_candidate import verify
from src.scenefocus.inference import CLASSES
root=Path("candidate").resolve()
verify(root)
data=Path(kagglehub.dataset_download("puneet6060/intel-image-classification/versions/2")).resolve()
comparison=json.loads((root/"results/final_comparison.json").read_text())
evidence={r["filepath"]:r for r in comparison["episodes"]}
with (root/"results/data_manifest.csv").open(newline="",encoding="utf-8") as f:
    rows=[r for r in csv.DictReader(f) if r["split"]=="test"]
url=os.environ.get("SCENEFOCUS_RECEIPT_URL","https://scenefocus-ai-trained-candidate.onrender.com")
out=Path(os.environ.get("SCENEFOCUS_RECEIPT_DIR","trained-https-receipt"));out.mkdir(exist_ok=True)
report={"scope":"trained-candidate-https" if url.startswith("https://") else "trained-candidate-ci-browser","url":url,"scientific_run":48353560936,"checks":{},"images":[]}
try:
    for attempt in range(24):
        try:
            with urllib.request.urlopen(url+"/_stcore/health",timeout=30) as r:
                if r.status==200: break
        except Exception:
            pass
        time.sleep(20)
    else:
        raise RuntimeError("HTTPS service did not become ready")
    with sync_playwright() as pw:
        browser=pw.chromium.launch()
        for label in CLASSES:
            row=next(r for r in rows if r["label"]==label)
            image=data/row["filepath"]
            page=browser.new_page(viewport={"width":1440,"height":1080},accept_downloads=True)
            response=page.goto(url,timeout=120000)
            assert response and response.ok and page.url.startswith(url)
            expect(page.get_by_text("Moteurs vérifiés par empreintes",exact=True)).to_be_visible(timeout=120000)
            page.get_by_test_id("stSidebar").get_by_text("Analyse d'images",exact=True).click()
            page.locator('input[type="file"]').set_input_files(str(image))
            page.get_by_role("button",name="Analyser les photos").click(timeout=120000)
            expect(page.get_by_text("ROI finale retenue",exact=True)).to_be_visible(timeout=120000)
            with page.expect_download() as dl:
                page.get_by_role("button",name="Exporter cette analyse (JSON)").click()
            path=out/f"{label}.json";dl.value.save_as(path)
            result=json.loads(path.read_text())
            reference=evidence[row["filepath"]]
            assert set(result["baseline"]["probabilities"])==set(CLASSES)
            assert set(result["focused"]["probabilities"])==set(CLASSES)
            assert result["steps"]==reference["steps"]
            assert result["final_window"]==reference["best_window_xyxy"]
            assert np.allclose([result["focused"]["probabilities"][c] for c in CLASSES],reference["probabilities"],atol=2e-5,rtol=2e-4)
            assert result["provenance"]["cnn_sha256"]==comparison["cnn_sha256"]
            assert result["provenance"]["policy_sha256"]==comparison["policy_sha256"]
            page.screenshot(path=str(out/f"analysis-{label}.png"),full_page=True)
            report["images"].append({"true_label":label,"baseline":result["baseline"]["label"],"focused":result["focused"]["label"],"actions":result["steps"],"matches_offline":True})
            page.get_by_test_id("stSidebar").get_by_text("Historique",exact=True).click()
            with page.expect_download() as dl:
                page.get_by_role("button",name="Exporter le CSV").click()
            csvpath=out/f"history-{label}.csv";dl.value.save_as(csvpath)
            with csvpath.open(encoding="utf-8-sig",newline="") as f:
                exported=list(csv.DictReader(f));assert len(exported)==1 and exported[0]["image"]==image.name
            if label==CLASSES[-1]:
                page.screenshot(path=str(out/"history.png"),full_page=True)
                page.get_by_test_id("stSidebar").get_by_text("Laboratoire",exact=True).click()
                expect(page.get_by_text("CNN — test officiel",exact=True)).to_be_visible(timeout=30000)
                page.screenshot(path=str(out/"laboratoire.png"),full_page=True)
            page.close()
        report["checks"]["six_real_photos_offline_parity_roi_json_csv"]="passed"
        page=browser.new_page(viewport={"width":1440,"height":1080},accept_downloads=True)
        page.goto(url,timeout=120000)
        page.get_by_test_id("stSidebar").get_by_text("Analyse d'images",exact=True).click()
        selected=[data/next(r for r in rows if r["label"]==label)["filepath"] for label in CLASSES]
        page.locator('input[type="file"]').set_input_files([str(p) for p in selected])
        page.get_by_role("button",name="Analyser les photos").click(timeout=120000)
        expect(page.get_by_text("ROI finale retenue",exact=True)).to_be_visible(timeout=120000)
        page.get_by_test_id("stSidebar").get_by_text("Historique",exact=True).click()
        with page.expect_download() as dl:
            page.get_by_role("button",name="Exporter le CSV").click()
        dl.value.save_as(out/"history-batch.csv")
        with (out/"history-batch.csv").open(encoding="utf-8-sig",newline="") as f:
            exported=list(csv.DictReader(f));assert len(exported)==6 and sorted(r["image"] for r in exported)==sorted(p.name for p in selected)
        page.screenshot(path=str(out/"history-batch.png"),full_page=True)
        page.close()
        report["checks"]["six_image_batch_csv"]="passed"
        for kind,name in [("Flou","blur"),("Bruit","noise"),("Occultation","occlusion")]:
            page=browser.new_page(viewport={"width":1440,"height":1080})
            page.goto(url,timeout=120000)
            page.get_by_test_id("stSidebar").get_by_text("Robustesse",exact=True).click()
            if kind!="Flou":
                page.get_by_role("combobox").click()
                page.get_by_text(kind,exact=True).last.click()
            page.locator('input[type="file"]').set_input_files(str(image))
            page.get_by_role("button",name="Comparer les prédictions").click(timeout=120000)
            expect(page.get_by_text(f"Dernière comparaison réussie : {kind} · 2/5",exact=True)).to_be_visible(timeout=120000)
            page.screenshot(path=str(out/f"robustesse-{name}.png"),full_page=True)
            report["checks"][name]="passed"
            page.close()
        browser.close()
    report["complete"]=True
finally:
    (out/"receipt.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
