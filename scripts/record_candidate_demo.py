"""Record actual candidate HTTPS UI. Never open the recovery-key expander."""
import csv, json, subprocess
from pathlib import Path
import kagglehub
from playwright.sync_api import sync_playwright,expect
url="https://scenefocus-ai-trained-candidate.onrender.com"
root=Path("delivery/candidate")
data=Path(kagglehub.dataset_download("puneet6060/intel-image-classification/versions/2")).resolve()
with (root/"results/data_manifest.csv").open(newline="",encoding="utf-8") as f:
    row=next(r for r in csv.DictReader(f) if r["split"]=="test" and r["label"]=="forest")
image=data/row["filepath"]
out=Path("delivery/demo");out.mkdir(parents=True,exist_ok=True)
with sync_playwright() as pw:
    browser=pw.chromium.launch()
    ctx=browser.new_context(viewport={"width":1440,"height":1080},record_video_dir="demo-recording",record_video_size={"width":1440,"height":1080},accept_downloads=True)
    page=ctx.new_page()
    page.goto(url,timeout=120000)
    expect(page.get_by_text("Moteurs vérifiés par empreintes",exact=True)).to_be_visible(timeout=120000)
    page.wait_for_timeout(2500)
    def nav(name, heading):
        page.get_by_test_id("stSidebar").get_by_text(name,exact=True).click()
        expect(page.get_by_text(heading,exact=True)).to_be_visible(timeout=60000)
    nav("Configuration","Configuration et traçabilité")
    expect(page.get_by_text("Connexion PostgreSQL et table d'historique disponibles.",exact=True)).to_be_visible(timeout=30000)
    page.get_by_text("Stockage",exact=True).scroll_into_view_if_needed()
    page.wait_for_timeout(3500)
    nav("Analyse d'images","Nouvelle inspection")
    page.locator('input[type="file"]').set_input_files(str(image))
    page.wait_for_timeout(2000)
    page.get_by_role("button",name="Analyser les photos").click(timeout=120000)
    expect(page.get_by_text("ROI finale retenue",exact=True)).to_be_visible(timeout=120000)
    page.get_by_text("CNN · image entière",exact=True).scroll_into_view_if_needed()
    page.wait_for_timeout(5000)
    page.get_by_text("Probabilités par classe",exact=True).scroll_into_view_if_needed()
    page.wait_for_timeout(3500)
    page.get_by_text("ROI finale retenue",exact=True).scroll_into_view_if_needed()
    page.wait_for_timeout(5000)
    with page.expect_download() as dl:
        page.get_by_role("button",name="Exporter cette analyse (JSON)").click()
    dl.value.save_as(out/"demo-analysis.json")
    result=json.loads((out/"demo-analysis.json").read_text())
    assert result["provenance"]["cnn_sha256"]=="9791a7b19d3af9bd3c59a8de924cae43b73d9485d2e8887fb6f1a036192fd6ca"
    assert result["provenance"]["policy_sha256"]=="e9251e76955b0d49adb0a8a6b18dc7903a2bb2a6b6fc7ecf90b2b1d87ad0e219"
    nav("Historique","Historique privé des inspections")
    expect(page.get_by_role("button",name="Exporter le CSV")).to_be_visible(timeout=30000)
    with page.expect_download() as dl:
        page.get_by_role("button",name="Exporter le CSV").click()
    dl.value.save_as(out/"demo-history.csv")
    page.wait_for_timeout(4000)
    nav("Laboratoire","Résultats expérimentaux")
    expect(page.get_by_text("CNN — test officiel",exact=True)).to_be_visible(timeout=30000)
    page.get_by_text("CNN — test officiel",exact=True).scroll_into_view_if_needed()
    page.wait_for_timeout(4000)
    video=page.video
    ctx.close()
    raw=Path(video.path())
    # Robustness gets a fresh browser session, as in the passing HTTPS receipt.
    # This avoids reusing the analysis uploader during a Streamlit page rerun.
    ctx=browser.new_context(viewport={"width":1440,"height":1080},record_video_dir="demo-recording",record_video_size={"width":1440,"height":1080})
    page=ctx.new_page()
    page.goto(url,timeout=120000)
    expect(page.get_by_text("Moteurs vérifiés par empreintes",exact=True)).to_be_visible(timeout=120000)
    nav("Robustesse","Laboratoire de perturbations")
    uploader=page.locator('input[type="file"]')
    expect(uploader).to_have_count(1,timeout=30000)
    uploader.set_input_files(str(image))
    expect(page.get_by_text("Original",exact=True)).to_be_visible(timeout=60000)
    expect(page.get_by_text("Flou · 2/5",exact=True)).to_be_visible(timeout=60000)
    compare=page.get_by_role("button",name="Comparer les prédictions")
    expect(compare).to_be_enabled(timeout=60000)
    compare.click(timeout=120000)
    expect(page.get_by_text("Dernière comparaison réussie : Flou · 2/5",exact=True)).to_be_visible(timeout=120000)
    page.get_by_text("Dernière comparaison réussie : Flou · 2/5",exact=True).scroll_into_view_if_needed()
    page.wait_for_timeout(4500)
    second=page.video
    ctx.close()
    raw_robust=Path(second.path())
    browser.close()
# Combine two actual browser recordings, without fabricated screens.
subprocess.run(["ffmpeg","-y","-i",str(raw),"-i",str(raw_robust),"-filter_complex","[0:v]setsar=1[v0];[1:v]setsar=1[v1];[v0][v1]concat=n=2:v=1:a=0[v]","-map","[v]","-c:v","libx264","-pix_fmt","yuv420p","-crf","23","-movflags","+faststart",str(out/"SceneFocus_AI_Demonstration.mp4")],check=True)
duration=float(subprocess.check_output(["ffprobe","-v","error","-show_entries","format=duration","-of","default=nw=1:nk=1",str(out/"SceneFocus_AI_Demonstration.mp4")],text=True))
assert duration>=20
(out/"video_provenance.json").write_text(json.dumps({"scope":"actual HTTPS browser recording","url":url,"audio":"none","duration_seconds":duration,"fixture":"official test photo","key_not_opened":True,"recorded_segments":["configuration_analysis_history_laboratory","robustness_fresh_session"]},indent=2))
