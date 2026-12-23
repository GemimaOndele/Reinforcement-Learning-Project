"""Add verified post-release evidence to the exact, immutable application delivery.
Run from the V2 repository checkout; never replace the frozen models.
"""
import csv
import hashlib
import json
import math
import os
import shutil
import stat
import zipfile
from pathlib import Path
from pypdf import PdfReader, PdfWriter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

ROOT = Path.cwd()
CONFIGS = ("baseline", "lower_lr", "lower_gamma", "confidence_reward", "legacy_window075", "legacy_window100")
LABELS = ("V2 baseline", "V2 LR 5e-5", "V2 gamma 0,95", "V2 confidence", "Historique 75 %", "Historique 100 %")
def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()
def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))
def unique(root, name):
    found = list(root.rglob(name))
    assert len(found) == 1, (name, found)
    return found[0]
def extract(zpath, target):
    target.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(zpath) as z:
        assert z.testzip() is None
        seen = set()
        for item in z.infolist():
            p = (target / item.filename).resolve()
            assert p.is_relative_to(target.resolve()) and not stat.S_ISLNK(item.external_attr >> 16)
            assert p not in seen, item.filename
            seen.add(p)
        z.extractall(target)
def validate_base(stage, expected_code_commit):
    entries = load(stage/"FILE_MANIFEST.json")
    assert len(entries) > 20
    paths = set()
    for e in entries:
        p = stage/e["path"]
        assert p.resolve().is_relative_to(stage.resolve()) and p.is_file()
        assert p.stat().st_size == e["bytes"] and sha(p) == e["sha256"], e["path"]
        assert e["path"] not in paths
        paths.add(e["path"])
    assert paths == {p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file() and p != stage/"FILE_MANIFEST.json"}
    assert (stage/"CODE_COMMIT.txt").read_text(encoding="utf-8-sig").strip() == expected_code_commit
    assert (stage/"Rapport.pdf").is_file() and (stage/"Demonstration.mp4").is_file()

def appendix(path, summary, r2, base_code_commit):
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="BodySmall", parent=styles["BodyText"], fontSize=9.4, leading=13, spaceAfter=6))
    styles["Title"].textColor=colors.HexColor("#183B49")
    styles["Heading2"].textColor=colors.HexColor("#167D79")
    story = [Paragraph("Annexe F - Validations complémentaires", styles["Title"]),
             Paragraph("SceneFocus AI | 21 décembre 2026 | Expériences indépendantes du modèle déployé", styles["BodySmall"]),
             Paragraph("F.1 REINFORCE et Gymnasium", styles["Heading2"]),
             Paragraph("18 expériences sur Intel, 1 000 épisodes chacune, seeds 42/43/44, validation seule. CNN gelé. Les fenêtres 75/100 % sont comparées dans le protocole historique, distinct du protocole V2 plein cadre.", styles["BodySmall"])]
    def tbl(rows,widths):
        t=Table(rows,colWidths=widths,repeatRows=1,hAlign="LEFT")
        t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#183B49")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTNAME",(0,1),(-1,-1),"Helvetica"),("FONTSIZE",(0,0),(-1,-1),9),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#F0F6F5"),colors.white]),("ALIGN",(1,1),(-1,-1),"RIGHT"),("BOTTOMPADDING",(0,0),(-1,-1),6),("TOPPADDING",(0,0),(-1,-1),6)]))
        return t
    g={x["config"]:x for x in summary["groups"]}
    fmt=lambda f:f"{100*f:.4f}".replace(".",",")
    rows=[["Configuration","F1 (%)","ET (pt)","Accuracy (%)","Pas moy."]]
    for k,label in zip(CONFIGS,LABELS):
        x=g[k]; rows.append([label,fmt(x["macro_f1_mean"]),fmt(x["macro_f1_std"]),fmt(x["accuracy_mean"]),f'{x["mean_steps_mean"]:.3f}'])
    story.extend([tbl(rows,[160,75,75,85,65]),Spacer(1,8),
        Paragraph("Écart-type population sur trois seeds, non intervalle de confiance. La meilleure moyenne LR reste proche de la baseline (+0,087 point) ; aucune supériorité statistique n'est démontrée. Les configurations historiques s'arrêtent en un pas moyen. Aucun choix sur test, aucun changement de politique en production.", styles["BodySmall"]),
        Paragraph("F.2 Ablation ResNet18 (R2)",styles["Heading2"]),
        Paragraph("Reproduction CPU de secours, seed 42, 10 epochs, batch 32, LR 10^-4, même manifeste Intel v2. Sélection sur validation, évaluation officielle de 3 000 images par configuration.",styles["BodySmall"])])
    rows=[["Augmentation","F1 validation (%)","Accuracy test (%)","F1 test (%)"]]
    for k,label in (("region_aware","Region-aware"),("full_image_only","Full-image-only")):
        x=r2[k]; rows.append([label,fmt(x["validation_macro_f1"]),fmt(x["accuracy"]),fmt(x["macro_f1"])])
    story.extend([tbl(rows,[130,110,110,110]),Spacer(1,8),
        Paragraph("Les nouveaux checkpoints CPU sont archivés et ne sont pas les anciens checkpoints T4. Les résultats GPU observés le 20/12 (macro-F1 test 92,9014 % et 92,8187 %) ne sont pas utilisés pour remplacer le modèle gelé. Ablation mono-seed, pas de test statistique de supériorité.",styles["BodySmall"]),
        Paragraph("F.3 Traçabilité et EDA",styles["Heading2"]),
        Paragraph(f"GitHub Actions : R1/R3 50728203445 ; R2 50728266384 ; galerie 50728747945 (24 images train, six classes, SHA-256 vérifiés). Les photos sources ne sont pas redistribuées. Le dossier complementary contient les JSON/CSV, checkpoints R2, provenance, sources et liens des artefacts. La recette principale du contrôleur visuel correspond au SHA {base_code_commit[:7]}. Approbations de l'équipe et remise officielle restent distinctes.",styles["BodySmall"])])
    SimpleDocTemplate(str(path),pagesize=A4,leftMargin=48,rightMargin=48,topMargin=36,bottomMargin=36).build(story)
    assert len(PdfReader(path).pages)==1

def verify_base_provenance(metadata):
    """Require the immutable run, code and artifact pinned by the workflow."""
    run_id = int(os.environ["BASE_RUN_ID"])
    code_commit = os.environ["BASE_CODE_COMMIT"]
    artifact_id = int(os.environ["BASE_ARTIFACT_ID"])
    artifact_digest = os.environ["BASE_ARTIFACT_DIGEST"]
    run = metadata[str(run_id)]
    assert run["head_sha"] == code_commit and run["conclusion"] == "success"
    artifacts = run["artifacts"]
    assert len(artifacts) == 1
    artifact = artifacts[0]
    assert artifact["id"] == artifact_id and artifact["name"] == "SceneFocus-AI-final-submission"
    assert artifact["digest"] == artifact_digest
    return run_id, code_commit, artifact_id, artifact_digest

def main():
    base_run, base_code_commit, base_artifact_id, base_artifact_digest = verify_base_provenance(load(ROOT/"complementary_artifacts.json"))
    base=unique(ROOT/"base","SceneFocus_AI_Submission.zip")
    r2zip=unique(ROOT/"r2","SceneFocus-R2-results.zip")
    stage=ROOT/"complete"; extract(base,stage); validate_base(stage, base_code_commit)
    comp=stage/"complementary"; comp.mkdir()
    shutil.copy2(stage/"FILE_MANIFEST.json",comp/"ORIGINAL_FILE_MANIFEST.json")
    shutil.copy2(stage/"Rapport.pdf",comp/"Rapport_original.pdf")
    shutil.copy2(r2zip,comp/"SceneFocus-R2-results.zip")
    r2root=ROOT/"r2-check"; extract(r2zip,r2root)
    inventory=load(r2root/"SHA256SUMS.json")
    for name,digest in inventory.items():
        p=r2root/name
        assert p.resolve().is_relative_to(r2root.resolve()) and p.is_file() and sha(p)==digest
    assert set(inventory)=={p.relative_to(r2root).as_posix() for p in r2root.rglob("*") if p.is_file() and p.name!="SHA256SUMS.json"}
    r2=load(r2root/"ablation_summary.json")
    assert set(r2)=={"region_aware","full_image_only"}
    for mode,x in r2.items():
        d=r2root/f"r2-evaluated-{mode}"
        assert x["test_images"]==3000 and x["checkpoint_sha256"]==sha(d/"resnet18_best.pt") and x["manifest_sha256"]==sha(d/"data_manifest.csv")
        assert x["manifest_sha256"]==r2["region_aware"]["manifest_sha256"]
    summaryfile=unique(ROOT/"r1r3","complementary_results.json"); summary=load(summaryfile)
    assert summary["complete"] is True and not summary["missing"]
    assert {(r["config"],r["seed"]) for r in summary["runs"]}=={(k,s) for k in CONFIGS for s in (42,43,44)} and len(summary["runs"])==18
    assert all(x["n"]==3 for x in summary["groups"])
    for filename in ("complementary_results.json","complementary_results.csv"):
        shutil.copy2(unique(ROOT/"r1r3",filename),comp/filename)
    shutil.copy2(r2root/"ablation_summary.json",comp/"ablation_summary.json")
    gallery=unique(ROOT/"gallery-input","gallery_provenance.json"); assert len(load(gallery)["images"])==24
    shutil.copy2(gallery,comp/"gallery_provenance.json")
    for name in ("docs/COMPLEMENTARY_RESULTS_2026-12-21.md","docs/generate_eda_gallery.py",".github/workflows/complementary-validation.yml",".github/workflows/r2-ablation-fallback.yml",".github/workflows/eda-gallery.yml",".github/workflows/final-enriched-delivery.yml","webapp/release/enrich_delivery.py"):
        src=ROOT/name; assert src.is_file(),name
        dst=comp/"source"/name; dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
    shutil.copy2(ROOT/"complementary_artifacts.json",comp/"complementary_artifacts.json")
    appendix(comp/"Annexe_F.pdf",summary,r2,base_code_commit)
    original=PdfReader(comp/"Rapport_original.pdf"); writer=PdfWriter()
    writer.append(original); writer.append(comp/"Annexe_F.pdf")
    with (stage/"Rapport.pdf").open("wb") as f: writer.write(f)
    reader=PdfReader(stage/"Rapport.pdf"); assert len(reader.pages)==len(original.pages)+1 and "Validations complémentaires" in reader.pages[-1].extract_text()
    provenance={"base_code_commit":base_code_commit,"base_run":base_run,"base_artifact_id":base_artifact_id,"base_artifact_digest":base_artifact_digest,"base_zip_sha256":sha(base),"r1r3_run":50728203445,"r2_run":50728266384,"gallery_run":50728747945,"model_replaced":False,"submission_confirmed":False}
    (comp/"PROVENANCE.json").write_text(json.dumps(provenance,indent=2))
    (stage/"FILE_MANIFEST.json").unlink()
    files=sorted(p for p in stage.rglob("*") if p.is_file())
    manifest=[{"path":p.relative_to(stage).as_posix(),"bytes":p.stat().st_size,"sha256":sha(p)} for p in files]
    (stage/"FILE_MANIFEST.json").write_text(json.dumps(manifest,indent=2))
    out=ROOT/"SceneFocus_AI_Submission_Complete.zip"
    with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(stage.rglob("*")):
            if p.is_file(): z.write(p,p.relative_to(stage))
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None and set(z.namelist())=={e["path"] for e in manifest}|{"FILE_MANIFEST.json"}
        for e in manifest:
            h=hashlib.sha256()
            with z.open(e["path"]) as f:
                for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
            assert h.hexdigest()==e["sha256"],e["path"]
    print("Verified enriched ZIP",out.stat().st_size,sha(out))
if __name__=="__main__": main()
