"""Generate candidate scientific supplement from verified receipts and source."""
import json, hashlib, subprocess, shutil, zipfile
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, Preformatted
from PIL import Image as PILImage
from xml.sax.saxutils import escape
root=Path("delivery")
candidate=root/"candidate"
proof=root/"proof"
db=root/"postgres"
def find(folder,name):
    matches=list(folder.rglob(name))
    assert len(matches)==1,(str(folder),name,matches)
    return matches[0]
for scope,folder,required in [
    ("trained-candidate-https",proof/"https",["six_real_photos_offline_parity_roi_json_csv","blur","noise","occlusion"]),
    ("trained-candidate-ci-browser",proof/"ci",["six_real_photos_offline_parity_roi_json_csv","six_image_batch_csv","blur","noise","occlusion"]),
    ("production-postgres",db,["production_connection","postgres_write","history_recovery_new_session","session_isolation","filename_not_persisted"])]:
    receipt=json.loads(find(folder,"receipt.json").read_text())
    assert receipt["scope"]==scope and receipt["complete"] is True
    assert all(receipt["checks"].get(k)=="passed" for k in required)
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name="SFBody",fontName="Helvetica",fontSize=10.5,leading=15,spaceAfter=9,textColor=colors.HexColor("#24354a")))
styles.add(ParagraphStyle(name="SFTitle",fontName="Helvetica-Bold",fontSize=26,leading=30,spaceAfter=16,textColor=colors.HexColor("#102b43")))
styles.add(ParagraphStyle(name="SFHead",fontName="Helvetica-Bold",fontSize=17,leading=21,spaceAfter=12,textColor=colors.HexColor("#0c756c")))
styles.add(ParagraphStyle(name="SFCaption",fontName="Helvetica",fontSize=8,leading=11,spaceAfter=9,textColor=colors.HexColor("#43566a")))
styles.add(ParagraphStyle(name="SFCode",fontName="Courier",fontSize=7.1,leading=9,textColor=colors.HexColor("#24354a")))
story=[]
def p(t,style="SFBody"):story.append(Paragraph(escape(t),styles[style]))
def head(t):p(t,"SFHead")
def table(data,widths):
    t=Table(data,colWidths=widths,repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#102b43")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,-1),9),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#eef4f7"),colors.white]),("VALIGN",(0,0),(-1,-1),"TOP"),("BOTTOMPADDING",(0,0),(-1,-1),8),("TOPPADDING",(0,0),(-1,-1),8)]))
    story.append(t);story.append(Spacer(1,12))
def pic(path,caption,maxh=260):
    with PILImage.open(path) as im: w,h=im.size
    scale=min(490/w,maxh/h)
    story.append(Image(str(path),width=w*scale,height=h*scale));p(caption,"SFCaption")
def page():story.append(PageBreak())
p("SceneFocus AI","SFTitle")
p("Sujet 2 - Reinforcement Learning / REINFORCE","SFHead")
p("Complément scientifique et technique du rapport collectif | 10 décembre 2026")
p("Équipe : Gémima, Yaye Aminata, Elias et Omar. Version candidate, à valider par le groupe. Ce document complète le rapport partagé ; il ne prétend pas remplacer la trame collective non accessible pendant cette génération.")
head("1. Objectif et protocole")
p("Comparer un classificateur ResNet18 appliqué à l'image entière à un agent REINFORCE qui sélectionne une région d'observation avant classification. Six classes Intel : buildings, forest, glacier, mountain, sea, street. L'application web permet de comparer les prédictions, visualiser la région et exporter les résultats. Elle ne constitue pas un détecteur de défauts.")
table([["Partition","Effectif candidat"],["Train","11 219"],["Validation","2 807"],["Test officiel","3 000"]],[250,240])
p("Le manifeste candidat seed 42 est reconstruit selon le split 80/20. Huit copies exactes ont été retirées du train pour éviter les doublons inter-splits. Le test officiel est intact. L'audit ne détecte pas nécessairement les quasi-doublons visuels. Le manifeste exact d'Aminata reste à comparer avant adoption par l'équipe.")
p("ResNet18 : 10 epochs, meilleur checkpoint epoch 4, accuracy validation 93,55 %. REINFORCE : 1 000 épisodes, sélection sur validation du checkpoint épisode 200 ; le test n'a pas été utilisé pour la sélection.")
page();head("2. Architecture et algorithme")
p("Image RGB -> CNN de référence et environnement Gymnasium -> politique REINFORCE -> CNN sur ROI -> comparaison -> interface Streamlit -> export JSON/CSV et PostgreSQL. L'agent observe une image RGB 224 x 224, dispose de six actions (déplacements, réduction de fenêtre, STOP), et ne reçoit pas le label en inférence.")
p("L'entraînement utilise un gradient de politique sur les retours actualisés, avec baseline leave-one-out et normalisation des avantages. Le CNN est figé pendant l'optimisation RL. Le budget d'épisode est de dix actions. La politique de test est déterministe.")
head("Extrait du code réellement utilisé")
source=Path("src/scenefocus/inference.py").read_text(encoding="utf-8").splitlines()
start=next(i for i,l in enumerate(source) if "env = self.env_factory" in l)
end=next(i for i,l in enumerate(source[start:],start) if "if not (terminated or truncated)" in l)
story.append(Preformatted("\n".join(l[8:] for l in source[start:end+2]),styles["SFCode"]))
p("Source : src/scenefocus/inference.py, copie intégrée des modules R1/R2/R3/R4. Le code complet et les scripts sont inclus dans le dossier candidat.")
head("3. Résultats sur le test officiel")
table([["Méthode","Accuracy","Macro F1","CPU / image"],["CNN entier","93,03 %","93,15 %","13,75 ms"],["Crop central","90,97 %","91,13 %","13,46 ms"],["Crop aléatoire","90,23 %","90,42 %","13,46 ms"],["CNN + REINFORCE","90,97 %","91,13 %","29,73 ms"]],[196,94,94,106])
p("REINFORCE perd 2,07 points d'accuracy face au CNN. L'action STOP immédiate explique l'égalité avec le crop central. La latence augmente. Une seule seed et une politique qui s'arrête prématurément ne permettent pas de conclure à un gain de généralisation. Ce résultat négatif est conservé sans optimiser sur le test.")
page();head("4. Recette réelle : application et régions")
pic(find(proof/"https","analysis-forest.png"),"Capture authentique de la recette HTTPS : photographie du test, CNN, REINFORCE et région finale.")
pic(find(proof/"https","robustesse-blur.png"),"Capture authentique de la comparaison avec flou. La recette vérifie aussi bruit et occultation.")
p("Six photographies du test, une par classe, ont été analysées à distance. Les probabilités et la ROI REINFORCE correspondent aux références hors ligne dans les tolérances du test. La recette CI a également vérifié un lot de six fichiers et son CSV.")
page();head("5. Persistance et validation technique")
pic(find(db,"configuration.png"),"Configuration de production : connexion PostgreSQL disponible.")
pic(find(db,"restored-history.png"),"Historique restauré dans une nouvelle session. La clé privée ne figure pas sur cette capture.",maxh=170)
p("Le scénario PostgreSQL a enregistré une analyse synthétique de recette, fermé le contexte navigateur, puis restauré les métadonnées dans un contexte indépendant. Ni photo ni nom de fichier n'est stocké à distance. La clé de récupération et le secret de connexion ne sont pas inclus dans le dossier.")
p("CI intégrée : 114 tests réussis, aucun ignoré, un avertissement. Recettes distinctes : scientifique HTTPS, navigateur CI et PostgreSQL de production.")
page();head("6. Reproduction, preuves et limites")
p("Sources et exécution : branche integration-candidate. Entraînement 48353560936 ; recette HTTPS 48382145497 ; recette CI 48382363918 ; CI intégrée 48481310017 ; PostgreSQL 48481310119. Les liens complets figurent dans README_CANDIDAT.md.")
story.append(Preformatted("python -m pip install -r requirements.txt\npython scripts/verify_scientific_candidate.py candidate\npython scripts/prepare_candidate_render.py\npython -m streamlit run app/streamlit_app.py",styles["SFCode"]))
p("Configurer SCENEFOCUS_CNN, SCENEFOCUS_POLICY et SCENEFOCUS_SELECTION vers les fichiers candidate/models et candidate/results, selon README_CANDIDAT.md. DATABASE_URL doit être injectée par un canal sécurisé, jamais par un fichier distribué.")
p("Limites : six classes seulement, confiance non calibrée, politique STOP, un seul seed, absence de qualification pour la détection de défauts, et comparaison du manifeste candidat avec le travail R2 non finalisée. La vidéo est un enregistrement réel de navigateur sans narration. Les PR #34-37 et le choix du protocole doivent être approuvés par les membres de l'équipe avant le rendu définitif.")
p("Références : dataset Intel Image Classification (Kaggle, puneet6060), Williams (1992), Simple statistical gradient-following algorithms for connectionist reinforcement learning, Gymnasium, PyTorch/torchvision. Les métriques et les fichiers de preuve accompagnent cette archive.")
def foot(c,d):
    c.setStrokeColor(colors.HexColor("#c1d5dc"));c.line(50,42,545,42)
    c.setFont("Helvetica",8);c.setFillColor(colors.HexColor("#43566a"));c.drawString(50,28,"SceneFocus AI | Complément candidat | 10.12.2026");c.drawRightString(545,28,str(d.page))
pdf=root/"Complement_Scientifique_SceneFocus_AI.pdf"
SimpleDocTemplate(str(pdf),pagesize=A4,rightMargin=50,leftMargin=50,topMargin=48,bottomMargin=50).build(story,onFirstPage=foot,onLaterPages=foot)
print("PDF:",pdf)
