"""Build the French scientific PDF from verified V2 artifacts."""
import argparse,json,statistics,subprocess,textwrap
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image,LongTable,Preformatted
p=argparse.ArgumentParser()
p.add_argument("--artifacts",type=Path,required=True); p.add_argument("--output",type=Path,required=True)
p.add_argument("--screenshots",type=Path,required=True); p.add_argument("--run-id",required=True); p.add_argument("--source-sha",required=True); a=p.parse_args()
root=a.artifacts.resolve()
def load(p): return json.loads(p.read_text(encoding="utf-8"))
freeze=load(root/"v2-validation-freeze/frozen_selection.json")
summaries={s:load(root/f"v2-r4-test-seed-{s}/r4_summary.json") for s in (42,43,44)}
selections={s:load(root/f"v2-policy-seed-{s}/validation_selection.json") for s in (42,43,44)}
conditions=list(summaries[42]["conditions"])
def ms(v): return statistics.mean(v),statistics.stdev(v) if len(v)>1 else 0
def pct(v):
 m,s=ms(v); return f"{m*100:.2f} ± {s*100:.2f} %"
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name="SFTitle",parent=styles["Title"],fontSize=25,leading=30,textColor=colors.HexColor("#15324b"),alignment=1,spaceAfter=12))
styles.add(ParagraphStyle(name="SFSub",parent=styles["Heading2"],fontSize=14,textColor=colors.HexColor("#087f78"),alignment=1,spaceAfter=16))
styles.add(ParagraphStyle(name="SFH",parent=styles["Heading1"],fontSize=16,textColor=colors.HexColor("#087f78"),spaceBefore=7,spaceAfter=8))
styles.add(ParagraphStyle(name="SFBody",parent=styles["BodyText"],fontSize=9,leading=12.5,spaceAfter=6))
styles.add(ParagraphStyle(name="SFSmall",parent=styles["BodyText"],fontSize=7.5,leading=9.5,spaceAfter=5))
styles.add(ParagraphStyle(name="SFCell",parent=styles["BodyText"],fontSize=7,leading=8.5))
styles.add(ParagraphStyle(name="SFCellHeader",parent=styles["SFCell"],textColor=colors.white,fontName="Helvetica-Bold"))
story=[]
def para(t,style="SFBody"): story.append(Paragraph(t,styles[style]))
def head(t): para(escape(t),"SFH")
def table(rows,widths):
 t=LongTable([[Paragraph(str(c),styles["SFCellHeader" if i==0 else "SFCell"]) for c in r] for i,r in enumerate(rows)],colWidths=widths,repeatRows=1)
 t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#15324b")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#edf3f7"),colors.white]),("GRID",(0,0),(-1,-1),.25,colors.HexColor("#cad6df")),("VALIGN",(0,0),(-1,-1),"MIDDLE"),("LEFTPADDING",(0,0),(-1,-1),4),("RIGHTPADDING",(0,0),(-1,-1),4),("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4)]))
 story.extend([t,Spacer(1,8)])
def figure(name,caption):
 path=root/"v2-r4-test-seed-42"/"figures"/name
 if not path.is_file(): return
 from PIL import Image as PIL
 with PIL.open(path) as im: w,h=im.size
 scale=min(485/w,205/h); story.append(Image(str(path),width=w*scale,height=h*scale)); para(escape(caption),"SFSmall")
para("SCENEFOCUS AI","SFTitle"); para("Rapport scientifique V2 — CNN et sélection de régions par REINFORCE","SFSub")
para("Équipe : Gémima Ondele (R1 et intégration), Yaye Aminata Diagne (R2), Elias Cremniter (R3), Omar Krarti (R4).")
para(f"Run GitHub Actions {escape(a.run_id)} · Commit source {escape(a.source_sha)}")
para("Généré à partir des artefacts vérifiés d'un même run ; les résultats V1 ne sont pas mélangés à la V2.")
head("1. Objectif et protocole")
para("Le projet évalue si une politique REINFORCE peut sélectionner des régions d'image qui améliorent la classification par rapport à un ResNet18 appliqué à l'image entière. Le dataset Intel Image Classification couvre buildings, forest, glacier, mountain, sea et street.")
counts=selections[42]["split_counts"]
table([["Partition","Images","Usage"],["Train",counts["train"],"Apprentissage"],["Validation",counts["validation"],"Sélection des checkpoints et gel du protocole"],["Test officiel",counts["test"],"Évaluation finale V2 uniquement"]],[90,65,310])
para("Un CNN (seed 42) est partagé par trois entraînements REINFORCE indépendants (seeds 42, 43, 44), chacun sur 5 000 épisodes. Les checkpoints sont sélectionnés exclusivement sur validation ; le test officiel n'est pas utilisé pour la sélection V2. Les artefacts sont liés par SHA-256.")
para(f"Seed retenue par le gel validation-only : <b>{freeze['selected_seed']}</b>. SHA-256 CNN : <font size='7'>{freeze['cnn_sha256']}</font>. SHA-256 manifeste : <font size='7'>{freeze['manifest_sha256']}</font>.")
head("2. Environnement et contrôle de diversité")
para("L'environnement Gymnasium observe une image RGB 224 × 224 et autorise UP, DOWN, LEFT, RIGHT, SHRINK et STOP. En V2, les actions directionnelles sélectionnent dès le premier pas une fenêtre de 75 % orientée vers le bord correspondant ; SHRINK sélectionne le centre. La récompense label-based est réservée au train ; validation et test utilisent la confiance sans transmettre les labels à l'environnement.")
for s in (42,43,44):
 v=selections[s]["full_validation"]
 para(f"Seed {s} : accuracy validation {100*v['accuracy']:.2f} %, F1 macro {100*v['macro_f1']:.2f} %, étapes moyennes {v['mean_steps']:.2f}, premières actions directionnelles {100*v['directional_first_action_fraction']:.1f} %, ROI finales distinctes {v['unique_final_roi_count']}.","SFSmall")
para("Chaque politique doit produire au moins 5 % d'actions initiales directionnelles et trois ROI finales distinctes sur validation. Ce seuil exclut certains cas dégénérés, mais ne prouve pas une exploration adaptative.")
for s in (42,43,44):
 v=selections[s]["full_validation"]; hist=v.get("first_action_histogram",{}); total=sum(hist.values())
 if total:
  dominant=max(hist,key=hist.get)
  para(f"Seed {s} : première action dominante {escape(dominant)}, {100*hist[dominant]/total:.1f} % ; {sum(n>0 for n in hist.values())} action(s) initiale(s) distincte(s).", "SFSmall")
para("Plusieurs coordonnées de ROI finales peuvent résulter des dimensions des images et non de décisions différentes. Une action initiale dominante doit être interprétée comme une limite, même lorsque le seuil de diversité est franchi.", "SFSmall")
story.append(PageBreak())
head("3. Résultats sur le test officiel — 3 000 images")
para("Moyenne ± écart-type d'échantillon entre les trois seeds de politique (n = 3). Ce n'est pas un intervalle de confiance entre seeds. Le CNN et les images sont identiques pour les trois comparaisons.")
rows=[["Condition","CNN accuracy","REINFORCE accuracy","Δ accuracy (points)"]]
for c in conditions:
 f=[summaries[s]["conditions"][c]["methods"]["full_image"]["accuracy"] for s in (42,43,44)]
 r=[summaries[s]["conditions"][c]["methods"]["reinforce"]["accuracy"] for s in (42,43,44)]
 rows.append([escape(c),pct(f),pct(r),f"{100*ms([b-x for x,b in zip(f,r)])[0]:+.2f} ± {100*ms([b-x for x,b in zip(f,r)])[1]:.2f}"])
table(rows,[105,120,135,105])
cf=[summaries[s]["conditions"]["clean"]["methods"]["full_image"] for s in (42,43,44)]
cr=[summaries[s]["conditions"]["clean"]["methods"]["reinforce"] for s in (42,43,44)]
para(f"Images propres : accuracy CNN {pct([x['accuracy'] for x in cf])} ; REINFORCE {pct([x['accuracy'] for x in cr])}. F1 macro CNN {pct([x['macro_f1'] for x in cf])} ; REINFORCE {pct([x['macro_f1'] for x in cr])}.")
para(f"Latence CPU moyenne sur images propres : CNN {ms([x['mean_latency_ms'] for x in cf])[0]:.1f} ms ; REINFORCE {ms([x['mean_latency_ms'] for x in cr])[0]:.1f} ms. La latence dépend du matériel et du nombre d'appels CNN.")
story.append(PageBreak())
head("4. Robustesse")
figure("03_robustesse.png","Comparaison sur les perturbations — seed 42, illustration ; le tableau multi-seeds fait foi.")
figure("04_delta_reinforce_vs_cnn.png","Écart d'accuracy REINFORCE moins CNN selon la perturbation — seed 42.")
positive=sum(1 for c in conditions if ms([summaries[s]["conditions"][c]["methods"]["reinforce"]["accuracy"]-summaries[s]["conditions"][c]["methods"]["full_image"]["accuracy"] for s in (42,43,44)])[0]>0)
para(f"REINFORCE dépasse le CNN seul dans {positive} condition(s) sur {len(conditions)}. Les effets sont spécifiques aux perturbations et ne constituent pas un gain universel.")
story.append(PageBreak())
head("5. Résultats par classe")
crs=[["Classe","CNN F1","REINFORCE F1"]]
for name in ("buildings","forest","glacier","mountain","sea","street"):
 f=[summaries[s]["conditions"]["clean"]["methods"]["full_image"]["per_class"][name]["f1"] for s in (42,43,44)]
 r=[summaries[s]["conditions"]["clean"]["methods"]["reinforce"]["per_class"][name]["f1"] for s in (42,43,44)]
 crs.append([name,pct(f),pct(r)])
table(crs,[145,145,145])
head("6. Limites et reproductibilité")
para("Le test officiel a déjà été observé lors de l'expérience V1 ; l'évaluation V2 reste donc exploratoire, même si aucune sélection V2 ne s'appuie sur ces résultats. Le dataset couvre six classes de scènes naturelles et ne valide pas une détection de défauts industriels ni un usage autonome en production. La latence CPU est indicative. Trois seeds donnent une première estimation de dispersion, pas une preuve de robustesse générale.")
para("Pour reproduire : télécharger Intel Image Classification version 2, réutiliser le manifeste et les checkpoints identifiés par SHA-256, puis exécuter les scripts du dépôt. Les configurations, historiques, matrices et enregistrements par image sont fournis dans les artefacts scientifiques.")
para("Références : Williams (1992), Simple statistical gradient-following algorithms for connectionist reinforcement learning ; He et al. (2016), Deep Residual Learning for Image Recognition ; Gymnasium ; PyTorch/torchvision ; Intel Image Classification (Kaggle).")
para("Ce rapport décrit les résultats observés sans masquer les conditions où REINFORCE n'améliore pas le CNN. La validation pédagogique et toute décision de déploiement appartiennent à l'équipe.","SFSmall")
story.append(PageBreak())
head("7. Application React / FastAPI — recette réelle")
para("Captures du navigateur réalisées avec les checkpoints gelés et PostgreSQL dans la CI, sans maquette ni résultats simulés.")
for filename, caption in (("01-dashboard.png","Tableau de bord"),("02-analysis.png","Comparaison visuelle synchronisée : image entière et véritable région REINFORCE"),("03-history.png","Historique privé et export"),("04-science.png","Laboratoire R4")):
 path=a.screenshots/filename
 if not path.is_file(): raise FileNotFoundError(path)
 from PIL import Image as PIL
 with PIL.open(path) as im: w,h=im.size
 scale=min(485/w,265/h)
 story.append(Image(str(path),width=w*scale,height=h*scale))
 para(escape(caption),"SFSmall")
 if filename=="02-analysis.png": story.append(PageBreak())
head("8. Code et traçabilité")
para('Dépôt : <link href="https://github.com/GemimaOndele/Reinforcement-Learning-Project">GitHub Code</link> · <link href="https://github.com/users/GemimaOndele/projects/10">GitHub Projects #10</link>.')
para(f'Exécution scientifique : <link href="https://github.com/GemimaOndele/Reinforcement-Learning-Project/actions/runs/{escape(a.run_id)}">Actions {escape(a.run_id)}</link>.')
para("Scripts principaux : scripts/train_classifier.py (ResNet18), scripts/run_reinforce_intel.py (REINFORCE), scripts/r4_evaluate.py (robustesse), src/environment/region_selection.py (Gymnasium), webapp/api.py (API), webapp/frontend/src/main.tsx (interface). Le code intégral et les empreintes sont fournis dans le ZIP.")
story.append(PageBreak())
head("Annexe — extraits du code source")
para("Extraits authentiques des scripts : la version scientifique est lue depuis le commit du run ; l’API provient du code de livraison. Les fichiers complets sont dans le ZIP.")
code_style=ParagraphStyle(name="SFCode",fontName="Courier",fontSize=7.5,leading=10,spaceAfter=12,backColor=colors.HexColor("#edf3f7"))
def excerpt(path, marker, count, scientific=True):
 source=subprocess.check_output(["git","show",f"{a.source_sha}:{path}"],text=True) if scientific else Path(path).read_text(encoding="utf-8")
 lines=source.splitlines()
 begin=next(i for i,line in enumerate(lines) if line.startswith(marker))
 para(escape(f"{path} — lignes {begin+1} à {begin+count} (extrait)"),"SFSmall")
 display=[]
 for line in lines[begin:begin+count]:
  display.extend(textwrap.wrap(line,width=100,replace_whitespace=False,drop_whitespace=False,subsequent_indent="    ") or [""])
 story.append(Preformatted("\n".join(display),code_style))
excerpt("src/environment/region_selection.py","class Action",7)
excerpt("scripts/run_reinforce_intel.py","def validation_indices",11)
excerpt("webapp/api.py",'@app.get("/readyz")',11,False)
def footer(canvas,doc):
 canvas.saveState(); canvas.setStrokeColor(colors.HexColor("#c8d6df")); canvas.line(48,40,548,40)
 canvas.setFont("Helvetica",7.5); canvas.setFillColor(colors.HexColor("#43566a")); canvas.drawString(48,27,"SceneFocus AI · Rapport V2 · provenance SHA-256"); canvas.drawRightString(548,27,str(doc.page)); canvas.restoreState()
a.output.parent.mkdir(parents=True,exist_ok=True)
SimpleDocTemplate(str(a.output),pagesize=A4,leftMargin=48,rightMargin=48,topMargin=44,bottomMargin=52).build(story,onFirstPage=footer,onLaterPages=footer)
print(f"Report written: {a.output}")
