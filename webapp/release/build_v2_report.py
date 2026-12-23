"""Build the French scientific PDF from verified V2 artifacts."""
import argparse,json,os,statistics,subprocess,textwrap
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
SEEDS=(42,43,44)
def first_action(s):
 h=selections[s]["full_validation"].get("first_action_histogram",{}); t=sum(h.values())
 if not t: return None,0.0
 k=max(h,key=h.get); return k,h[k]/t
# Diagnostics derived from the artifacts (not hard-coded): a single initial
# action on every validation image, identical across seeds, means the learned
# policy does not depend on the image.
CONSTANT_POLICY=all(first_action(s)[1]>=0.999 for s in SEEDS) and len({first_action(s)[0] for s in SEEDS})==1
def _rl_signature(s):
 return [(c,summaries[s]["conditions"][c]["methods"]["reinforce"]["accuracy"],summaries[s]["conditions"][c]["methods"]["reinforce"]["macro_f1"]) for c in conditions]
IDENTICAL_POLICIES=all(_rl_signature(s)==_rl_signature(SEEDS[0]) for s in SEEDS)
def paired(s,c,method="reinforce"):
 return summaries[s]["conditions"][c].get("paired_vs_full_image",{}).get(method,{})
def max_p(c,method="reinforce"):
 ps=[paired(s,c,method).get("mcnemar_p") for s in SEEDS]
 return None if any(p is None for p in ps) else max(ps)
def fmt_p(p):
 if p is None: return "n.d."
 return f"{p:.3f}".replace(".",",") if p>=0.001 else f"{p:.1e}".replace(".",",")
def significant_gain(c):
 d=ms([summaries[s]["conditions"][c]["methods"]["reinforce"]["accuracy"]-summaries[s]["conditions"][c]["methods"]["full_image"]["accuracy"] for s in SEEDS])[0]
 p=max_p(c); return d>0 and p is not None and p<0.05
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
if CONSTANT_POLICY:
 act=first_action(SEEDS[0])[0]; steps=ms([selections[s]["full_validation"]["mean_steps"] for s in SEEDS])[0]
 para(f"<b>Constat : stratégie constante.</b> Les trois seeds choisissent la même première action, {escape(str(act).upper())}, sur 100 % des images de validation, puis s'arrêtent ({steps:.1f} pas en moyenne). La politique apprise ne dépend donc pas de l'image : le comportement évalué équivaut à une règle fixe qui compare l'image entière à la fenêtre {escape(str(act).upper())} et garde la plus confiante. Le seuil de diversité (5 % d'actions directionnelles, trois ROI finales) est satisfait par cette action constante et ne détecte pas ce cas. Aucune exploration adaptative n'est démontrée.")
story.append(PageBreak())
head("3. Résultats sur le test officiel — 3 000 images")
para("Moyenne ± écart-type d'échantillon entre les trois seeds de politique (n = 3). Ce n'est pas un intervalle de confiance entre seeds. Le CNN et les images sont identiques pour les trois comparaisons. La colonne McNemar donne la p-valeur exacte appariée RL contre CNN (la plus grande des trois seeds).")
if IDENTICAL_POLICIES:
 para("<b>Écart-type nul :</b> les trois politiques obtiennent des métriques identiques dans toutes les conditions. L'écart-type de 0,00 traduit des politiques équivalentes, pas une stabilité mesurée : la dispersion entre seeds n'est pas mesurable avec ces trois entraînements.")
rows=[["Condition","CNN entier","Recadrage centre","Recadrage aléatoire","REINFORCE","Δ RL–CNN (points)","McNemar p"]]
for c in conditions:
 f=[summaries[s]["conditions"][c]["methods"]["full_image"]["accuracy"] for s in (42,43,44)]
 r=[summaries[s]["conditions"][c]["methods"]["reinforce"]["accuracy"] for s in (42,43,44)]
 center=[summaries[s]["conditions"][c]["methods"]["center_crop"]["accuracy"] for s in (42,43,44)]
 random=[summaries[s]["conditions"][c]["methods"]["random_crop"]["accuracy"] for s in (42,43,44)]
 rows.append([escape(c),pct(f),pct(center),pct(random),pct(r),f"{100*ms([b-x for x,b in zip(f,r)])[0]:+.2f} ± {100*ms([b-x for x,b in zip(f,r)])[1]:.2f}",fmt_p(max_p(c))])
table(rows,[70,68,68,68,68,75,58])
max_grid=[summaries[s]["conditions"]["clean"]["methods"]["max_confidence_grid"]["accuracy"] for s in (42,43,44)]
oracle=[summaries[s]["conditions"]["clean"]["methods"]["oracle_grid"]["accuracy"] for s in (42,43,44)]
para(f"Deux comparateurs évalués uniquement sur images propres : grille à confiance maximale {pct(max_grid)} ; oracle de grille {pct(oracle)}. L’oracle connaît le label réel : c’est une borne expérimentale, non un modèle déployable.", "SFSmall")
cf=[summaries[s]["conditions"]["clean"]["methods"]["full_image"] for s in (42,43,44)]
cr=[summaries[s]["conditions"]["clean"]["methods"]["reinforce"] for s in (42,43,44)]
para(f"Images propres : accuracy CNN {pct([x['accuracy'] for x in cf])} ; REINFORCE {pct([x['accuracy'] for x in cr])}. F1 macro CNN {pct([x['macro_f1'] for x in cf])} ; REINFORCE {pct([x['macro_f1'] for x in cr])}.")
pc=[paired(s,"clean") for s in SEEDS]; clean_p=max_p("clean")
net=[x.get("only_b_correct",0)-x.get("only_a_correct",0) for x in pc]
calls=ms([x.get("mean_classifier_calls",0) for x in cr])[0]
net_txt=f"{min(net):+d}" if min(net)==max(net) else f"{min(net):+d} à {max(net):+d}"
ci=pc[0].get("accuracy_delta",{}).get("ci95")
ci_txt=f", IC 95 % bootstrap [{100*ci[0]:+.2f} ; {100*ci[1]:+.2f}] points" if ci else ""
verdict="non significatif" if clean_p is None or clean_p>=0.05 else "significatif"
para(f"Écart RL − CNN sur images propres : {100*ms([b['accuracy']-x['accuracy'] for x,b in zip(cf,cr)])[0]:+.2f} point, soit {net_txt} image(s) nette(s) sur {summaries[42]['conditions']['clean']['images']}{ci_txt} ; McNemar exact p = {fmt_p(clean_p)} : <b>{verdict}</b>. REINFORCE utilise {calls:.0f} appels CNN par image contre 1 pour le CNN seul.")
para(f"Latence CPU moyenne sur images propres : CNN {ms([x['mean_latency_ms'] for x in cf])[0]:.1f} ms ; REINFORCE {ms([x['mean_latency_ms'] for x in cr])[0]:.1f} ms. La latence dépend du matériel et du nombre d'appels CNN.")
story.append(PageBreak())
head("4. Robustesse")
figure("03_robustesse.png","Comparaison sur les perturbations — seed 42, illustration ; le tableau multi-seeds fait foi.")
figure("04_delta_reinforce_vs_cnn.png","Écart d'accuracy REINFORCE moins CNN selon la perturbation — seed 42.")
positive=sum(1 for c in conditions if ms([summaries[s]["conditions"][c]["methods"]["reinforce"]["accuracy"]-summaries[s]["conditions"][c]["methods"]["full_image"]["accuracy"] for s in (42,43,44)])[0]>0)
sig=[c for c in conditions if significant_gain(c)]
para(f"REINFORCE dépasse numériquement le CNN seul dans {positive} condition(s) sur {len(conditions)}, dont {len(sig)} avec un écart significatif pour chaque seed (McNemar p &lt; 0,05{' : '+escape(', '.join(sig)) if sig else ''}). Les effets sont spécifiques aux perturbations et ne constituent pas un gain universel. La conservation de l'image entière lorsqu'aucune région n'est plus confiante limite les pertes face aux recadrages fixes ; c'est une propriété de l'environnement V2, pas une preuve d'apprentissage.")
story.append(PageBreak())
head("5. Résultats par classe")
crs=[["Classe","CNN F1","REINFORCE F1"]]
for name in ("buildings","forest","glacier","mountain","sea","street"):
 f=[summaries[s]["conditions"]["clean"]["methods"]["full_image"]["per_class"][name]["f1"] for s in (42,43,44)]
 r=[summaries[s]["conditions"]["clean"]["methods"]["reinforce"]["per_class"][name]["f1"] for s in (42,43,44)]
 crs.append([name,pct(f),pct(r)])
table(crs,[145,145,145])
head("6. Conclusion, limites et reproductibilité")
clean_gain=significant_gain("clean")
concl=("REINFORCE V2 améliore significativement le CNN sur images propres." if clean_gain else
 "<b>Conclusion :</b> REINFORCE V2 n'améliore pas significativement le CNN sur images propres, pour un coût de calcul plus élevé. C'est un résultat négatif valide, cohérent avec la V1 (run 48547512163 : STOP immédiat sur toutes les images, 90,97 % contre 93,03 % pour le CNN).")
if CONSTANT_POLICY: concl+=" Les trois seeds convergent vers la même action constante : aucune sélection de région dépendante de l'image n'a été apprise."
para(concl)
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
head("Annexe A — Extraits du code source")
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
# Annexes de gouvernance : état du tableau observé lors de la recette du
# 20/12/2026, puis état des 32 issues vérifié indépendamment via GitHub.
# Ce relevé est daté et ne doit pas être interprété comme un statut temps réel.
REPO = "https://github.com/GemimaOndele/Reinforcement-Learning-Project"
PROJECT = "https://github.com/users/GemimaOndele/projects/10"
def link(url, label):
 return f'<link href="{escape(url)}" color="#087f78">{escape(label)}</link>'
def source(path, label=None):
 return link(f"{REPO}/blob/integration-v2-exploration/{path}",label or path)
def issue(n):
 return link(f"{REPO}/issues/{n}",f"RL-{n:02d}")
def run_label(n):
 return link(f"{REPO}/actions/runs/{n}",f"Actions {n}")
def pr(n):
 return link(f"{REPO}/pull/{n}",f"PR #{n}")
def demo_figure(path, max_h=170):
 from PIL import Image as PIL
 with PIL.open(path) as im: w,h=im.size
 scale=min(485/w,max_h/h)
 story.append(Image(str(path),width=w*scale,height=h*scale))

story.append(PageBreak())
head("Annexe B — Pilotage et preuves de livraison")
para(f"Relevé du 20/12/2026 : {link(PROJECT,'GitHub Projects #10')} et contrôle des 32 issues. 21 issues closes, 11 ouvertes ; le tableau observé comptait 21 tâches Terminées, 6 À valider et 5 En cours. Une issue ouverte peut contenir du travail déjà réalisé ; elle n'est pas assimilée à une validation finale.", "SFSmall")
table([
 ["Vue Projects","Fonction et preuves à consulter"],
 ["Kanban","Suivi des statuts (À faire, En cours, À valider, Terminé, Bloqué)."],
 [link(PROJECT+"/views/2","Overview"),"Inventaire RL-01 à RL-32, responsable, priorité, sprint, catégorie et dates."],
 ["Roadmap","Dates de début et échéances planifiées ; ne constituent pas des dates de réalisation."],
 ["Responsables","Répartition R1/R2/R3/R4 et tâches collectives."],
 ["Sprints","Découpage planifié du travail en quatre sprints."],
 ["Scientific Tasks","Recherche, développement et tests : suivi des résultats et validations."],
 ["Livrables","Documentation, PDF, vidéo, ZIP et soumission officielle."]
],[112,353])
para("Les sept vues ont été observées dans le projet ; leurs filtres, regroupements et paramètres internes ne sont pas audités exhaustivement. " + source("scripts/configure_project10.py","Script de configuration") + " ; " + source("scripts/finalize_project10.py","script d'audit") + ".", "SFSmall")
if str(a.run_id) == '50548364859':
 para(f"Artefacts vérifiables : {link(REPO+'/actions/runs/50548364859/artifacts/17338896032','synthèse R4 multi-seeds')}, {link(REPO+'/actions/runs/50548364859/artifacts/17335101175','gel validation')}, {link(REPO+'/actions/runs/50548364859/artifacts/17334037971','CNN gelé')}. Les mêmes résultats sont inclus au ZIP et ne dépendent pas de la durée de conservation GitHub.", "SFSmall")
para(f"Preuves communes : {run_label(a.run_id)} (évaluation scientifique), {run_label(50590497790)} (recette de livraison précédente), {link('https://scenefocus-ai-v2.onrender.com/','V2 publique')}. Les trois PR en brouillon observées ({pr(35)}, {pr(36)}, {pr(41)}) ne sont pas présentées comme fusionnées.", "SFSmall")
if os.getenv("GITHUB_RUN_ID"):
 para(f"Exécution de génération de ce PDF et du ZIP : {run_label(os.environ['GITHUB_RUN_ID'])}. Le statut final est à consulter dans Actions.", "SFSmall")
sim_image=a.screenshots/"05-simulation.png"
sim_json=a.screenshots/"demo-simulation.json"
if sim_image.is_file() and sim_json.is_file():
 demo_figure(a.screenshots/"06-supervision.png" if (a.screenshots/"06-supervision.png").is_file() else sim_image,245)
 para("Recette du scénario automatique : capture réelle et fichier demo-simulation.json fournis avec les preuves de livraison. La console de supervision propose un affichage plein écran, la lecture des événements réels et le zoom sur la région d’intérêt. La section Analyse propose aussi la sélection d’images de la banque ou l’import d’une photo locale. Les perturbations et inférences de démonstration sont des essais sur les images choisies, distincts des 3 000 images du test officiel et de ses métriques d'accuracy.", "SFSmall")
else:
 para("Les preuves de recette de la nouvelle simulation multi-scénarios (supervision plein écran, lecture des événements réels et zoom) sont absentes de ce dossier de génération ; ces fonctionnalités ne sont donc pas déclarées validées dans ce PDF.", "SFSmall")

if (a.screenshots/"09-video-analysis.png").is_file() and (a.screenshots/"demo-video-observations.json").is_file():
 story.append(PageBreak())
 head("Annexe B (suite) — Supervision multimédia")
 para("Extension applicative : le centre de supervision global enchaîne six essais, une analyse d’image et trois images extraites d’un clip. La banque distingue les séquences filmées sous licence des trois clips synthétiques de secours ; l’utilisateur peut importer une vidéo personnelle. Il ne s’agit pas de suivi temporel ni de détection vidéo continue. Le tableau de bord distingue les mesures réelles de session des mesures R4 par seed et propose deux exports CSV pour une importation BI. Un rapport Data Studio externe a été validé sur le run 50548364859 ; voir annexe E.", "SFSmall")
 if (a.screenshots/"08-global-supervision.png").is_file():
  demo_figure(a.screenshots/"08-global-supervision.png",225)
  para("Centre de supervision global : capture de la recette automatisée.", "SFSmall")
 video_observations=json.loads((a.screenshots/"demo-video-observations.json").read_text(encoding="utf-8"))
 video_source=video_observations.get("source",{})
 para("Source effectivement analysée : "+escape(str(video_source.get("label","—")))+" · "+escape(str(video_source.get("provenance","—")))+". Les nouvelles vidéos servent à évaluer la généralisation, sans réentraînement et sans vérité terrain annotée.", "SFSmall")
 demo_figure(a.screenshots/"09-video-analysis.png",205)
 para("Analyse vidéo : résultats des images échantillonnées, avec horodatage.", "SFSmall")
 
# Attribution des responsables selon les issues et le tableau observés ; il ne
# s'agit pas d'une attribution exclusive de chaque ligne de code ou mesure.
# Les preuves du run sont des résultats intégrés de l'équipe.
task_rows = [
 (1,"Gémima – R1","Initialiser GitHub et coordonner","Terminé","Projects #10 ; scripts de configuration et audit."),
 (2,"Gémima – R1","Étudier REINFORCE et comparateurs","À valider","docs/REINFORCE_METHOD.md ; validation documentaire ouverte."),
 (3,"Gémima – R1","Protocole et récompense commune","À valider","docs/EVALUATION_PROTOCOL.md ; environnement V2 testé."),
 (4,"Gémima – R1","Développer le Policy Network","Terminé","src/agents/reinforce.py ; tests/test_reinforce.py."),
 (5,"Gémima – R1","Implémenter REINFORCE","Terminé","src/training/reinforce.py ; PR #34 fusionnée."),
 (6,"Gémima – R1","Entraîner et optimiser REINFORCE","En cours","15 000 épisodes ; trois checkpoints gelés ; balayage LR/gamma/récompenses ouvert."),
 (7,"Gémima – R1","Évaluer REINFORCE et convergence","Terminé","validation_selection.json pour les trois seeds ; section 2."),
 (8,"Gémima – R1","Intégrer les contributions et contrôler ZIP","En cours","Code V2, CI et ZIP ; PR d'intégration ouverte."),
 (9,"Aminata – R2","Télécharger et inventorier Intel","Terminé","data/README.md ; scripts/download_intel_v2.py."),
 (10,"Aminata – R2","Analyse exploratoire des images","En cours","src/data/eda.py ; clôture de l'issue non revendiquée."),
 (11,"Aminata – R2","Splits et prétraitement","Terminé","Manifeste SHA-256 ; tests/test_data_pipeline.py."),
 (12,"Aminata – R2","Adapter le classificateur pré-entraîné","Terminé","src/models/classifier.py ; CNN ResNet18 gelé et testé. PR #35 encore ouverte."),
 (13,"Aminata – R2","Entraîner et valider le classificateur","En cours","CNN ResNet18 gelé ; ablation GPU non attestée ici."),
 (14,"Aminata – R2","Évaluer la baseline CNN","Terminé","Section 3 ; r4_multi_seed_summary.json."),
 (15,"Aminata – R2","Publier modèle et interface de prédiction","Terminé","resnet18_best.pt ; modèle réellement chargé en CI."),
 (16,"Elias – R3","Concevoir l'environnement Gymnasium","À valider","docs/ENVIRONMENT.md ; PR #36 en brouillon."),
 (17,"Elias – R3","Gérer fenêtres et observations","À valider","src/environment/region_selection.py ; tests associés."),
 (18,"Elias – R3","Implémenter les six actions","À valider","Action dans region_selection.py ; évaluation section 2."),
 (19,"Elias – R3","Récompense et terminaison","À valider","region_selection.py ; protocole train/validation/test."),
 (20,"Elias – R3","Tester l'environnement RL","Terminé","tests/test_region_selection_env.py ; CI scientifique."),
 (21,"Elias – R3","Outils d'exploration et visualisation","Terminé","src/environment/visualization.py ; trajectory_metrics.py."),
 (22,"Elias – R3","Valider environnement et trajectoires","Terminé","tests/test_trajectory_metrics.py ; section 2."),
 (23,"Omar – R4","Contrôles CNN contre REINFORCE","Terminé","scripts/r4_evaluate.py ; tests/test_r4_evaluation.py."),
 (24,"Omar – R4","Évaluer données complémentaires","Terminé","13 conditions R4 ; résultats par seed."),
 (25,"Omar – R4","Protocole de comparaison CNN/RL","Terminé","docs/R4_EVALUATION.md ; sections 1 et 3."),
 (26,"Omar – R4","Mesurer performances et coûts","Terminé","Section 3 ; accuracy, F1 macro et latence CPU."),
 (27,"Omar – R4","Visualiser trajectoires et résultats","Terminé","figures R4 ; captures et trajectoire JSON."),
 (28,"Omar – R4","Généralisation et robustesse","Terminé","Section 4 ; r4_multi_seed_summary.csv."),
 (29,"Omar – R4","Développer la démonstration","Terminé","Recette publique de comparaison, preuve dans l’issue et captures de livraison."),
 (30,"Équipe","Rédiger et vérifier le rapport PDF","Terminé","Présent PDF ; script build_v2_report.py et captures."),
 (31,"Équipe","Enregistrer la vidéo de démonstration","Terminé","MP4, video_provenance.json et preuves de recette."),
 (32,"Équipe","Valider le rendu final et soumettre ZIP","En cours","ZIP avec contrôles d'intégrité ; aucune soumission officielle attestée.")
]
for title, rows in (("Annexe C — Répartition R1 / R2",task_rows[:15]),("Annexe D — Répartition R3 / R4 et livrables",task_rows[15:])):
 story.append(PageBreak())
 head(title)
 para("Responsable assigné et statut observé le 20/12/2026. Pour chaque tâche, le lien RL renvoie à l'issue et à ses preuves ; les fichiers cités sont fournis dans le code ou les artefacts du ZIP. Les résultats scientifiques intégrés sont collectifs.", "SFSmall")
 table([["Ticket / responsable","Tâche","Statut","Résultat / référence de preuve"]]+[
  [issue(n)+"<br/>"+escape(owner),escape(t),escape(status),escape(proof)]
  for n,owner,t,status,proof in rows
 ],[91,131,64,179])
 para("Une tâche « Terminé » correspond à une issue close lors du relevé. Une tâche encore ouverte n'est pas déclarée achevée, même lorsqu'un résultat intégré est disponible. La clôture de PR et la soumission officielle restent distinctes de la validation des expériences.", "SFSmall")

story.append(PageBreak())
head("Annexe E — Business intelligence et cloud")
para("Un rapport Google Data Studio a été créé et testé le 20/12/2026 avec les résultats R4 du run 50548364859. La source native BigQuery scenefocus-ai.scenefocus_r4.results_50548364859 est désormais connectée ; le CSV est conservé en secours.")
para('<link href="https://datastudio.google.com/reporting/d5f10850-0603-462a-89d8-0ea1784f7949/page/EmqFG" color="#087f78">Ouvrir SceneFocus AI — Évaluation scientifique R4</link> (accès selon les droits Google du propriétaire).')
table([["Indicateur","Preuve"],["162 observations","13 conditions ; 6 méthodes au total ; 3 seeds. Chaque ligne représente une évaluation sur les mêmes 3 000 images."],["Filtre clean","18 résultats ; réinitialisation : 162 résultats."],["Mesures","Accuracy, F1 macro, latence en ms et nombre moyen d'appels CNN."],["Reproductibilité","docs/bi/export_r4_bi.py ; CSV et schéma BigQuery dans docs/bi/."],["BigQuery","Connexion native vérifiée : 4 KPI et 54 groupes méthode-condition (moyennes accuracy, F1 et latence)."]],[100,365])
para("Les métriques sont des fractions de 0 à 1. Ne pas additionner les effectifs de test répétés ; comparer à condition identique et utiliser des moyennes entre seeds. L'oracle est un plafond théorique, non un modèle de production. Les latences R4 ne sont pas celles de Render.")
para("Le projet dédié scenefocus-ai est distinct de Yadeli. Selon Cloud Shell fourni par la propriétaire, facturation désactivée et expiration de la table le 18/02/2027. Conserver le CSV et les scripts ; aucune facturation n'a été activée lors de cette intervention.")
para("Références : <link href='https://docs.cloud.google.com/data-studio/connect-to-google-bigquery' color='#087f78'>documentation Google du connecteur BigQuery</link> ; <link href='https://github.com/GemimaOndele/Reinforcement-Learning-Project/actions/runs/50548364859' color='#087f78'>exécution scientifique source</link>.")
def footer(canvas,doc):
 canvas.saveState(); canvas.setStrokeColor(colors.HexColor("#c8d6df")); canvas.line(48,40,548,40)
 canvas.setFont("Helvetica",7.5); canvas.setFillColor(colors.HexColor("#43566a")); canvas.drawString(48,27,"SceneFocus AI · Rapport V2 · provenance SHA-256"); canvas.drawRightString(548,27,str(doc.page)); canvas.restoreState()
a.output.parent.mkdir(parents=True,exist_ok=True)
SimpleDocTemplate(str(a.output),pagesize=A4,leftMargin=48,rightMargin=48,topMargin=44,bottomMargin=52,title="SceneFocus AI — Rapport scientifique et annexes",author="Gémima Ondele, Yaye Aminata Diagne, Elias Cremniter, Omar Krarti",subject="REINFORCE, classification de scènes, validation scientifique et recette V2").build(story,onFirstPage=footer,onLaterPages=footer)
print(f"Report written: {a.output}")
