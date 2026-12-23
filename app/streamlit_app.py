"""SceneFocus AI — web application (Streamlit)."""
from __future__ import annotations
import io
import base64
import json
import os
import sys
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.scenefocus.history import HistoryStore, new_key, key_hash
from src.scenefocus.inference import (CLASSES, InferenceService, decode_image,
    annotate, flag_result, perturb, sha256_file)

st.set_page_config(page_title="SceneFocus AI", page_icon="🔎", layout="wide")
st.markdown("""<style>
.stApp {background:#f5f3ee;color:#29251f}
[data-testid="stSidebar"] {background:#eee9df}
[data-testid="stMetric"] {background:#fffdf8;border:1px solid #e1d9ca;border-radius:16px;padding:16px}
h1,h2,h3 {letter-spacing:-.035em}
.sf-head {padding:24px;border:1px solid #e1d9ca;border-radius:20px;background:linear-gradient(115deg,#fffdf8,#f0e2c7)}
.sf-head p {color:#625747;margin:0}
.sf-head small {color:#94600d;font-weight:700;letter-spacing:.13em}
.block-container {padding-top:2rem;padding-bottom:2rem}
</style>""", unsafe_allow_html=True)

CNN = Path(os.environ.get("SCENEFOCUS_CNN", str(ROOT / "outputs/resnet18_best.pt")))
POLICY = Path(os.environ.get("SCENEFOCUS_POLICY", str(ROOT / "results/reinforce/seed42/best_reinforce_checkpoint.pt")))
REPORT = Path(os.environ.get("SCENEFOCUS_SELECTION", str(POLICY.parent / "validation_selection.json")))
RESULTS = Path(os.environ.get("SCENEFOCUS_RESULTS", str(ROOT / "results")))
st.session_state.setdefault("history", [])
st.session_state.setdefault("last", None)
st.session_state.setdefault("robustness", None)
st.session_state.setdefault("history_key", new_key())
dsn = os.environ.get("DATABASE_URL")
store = HistoryStore(dsn) if dsn else None

@st.cache_resource
def load_service(cnn, policy, cnn_stamp, policy_stamp):
    return InferenceService.from_paths(cnn, policy)

@st.cache_data
def digest(path, stamp):
    return sha256_file(path)

def stamp(p):
    stat = p.stat()
    return (stat.st_size, stat.st_mtime_ns)

def model_state():
    if not CNN.is_file():
        return "absent", "Checkpoint CNN manquant."
    if not POLICY.is_file() or not REPORT.is_file():
        return "cnn", "CNN disponible ; politique ou preuve de sélection manquante."
    try:
        meta = json.loads(REPORT.read_text(encoding="utf-8"))
        if meta.get("test_used_for_selection") is not False:
            raise ValueError("Protocole de sélection non confirmé.")
        if meta.get("classifier_sha256") != digest(str(CNN), stamp(CNN)):
            raise ValueError("Le CNN ne correspond pas au CNN utilisé pendant l'entraînement RL.")
        if meta.get("selected_policy_sha256") != digest(str(POLICY), stamp(POLICY)):
            raise ValueError("L'empreinte du checkpoint REINFORCE diffère.")
    except (OSError, ValueError, TypeError) as exc:
        return "cnn", f"Politique bloquée : {exc}"
    return "full", "Les empreintes CNN et REINFORCE correspondent au rapport de sélection."

mode, model_message = model_state()
def service():
    p = str(POLICY) if mode == "full" else None
    return load_service(str(CNN), p, stamp(CNN), stamp(POLICY) if p else None)

def read_upload(file):
    return decode_image(file.getvalue())

def add_record(name, image, result, threshold, expected):
    reasons = flag_result(result, threshold, expected)
    row = {"date_utc": datetime.now(timezone.utc).isoformat(),
           "image": Path(name).name, "width": image.width, "height": image.height,
           "expected": expected, "threshold": threshold, "baseline": result["baseline"]["label"],
           "baseline_confidence": result["baseline"]["confidence"],
           "focused": result["focused"]["label"] if result["focused"] else None,
           "focused_confidence": result["focused"]["confidence"] if result["focused"] else None,
           "steps": result["steps"], "stop_reason": result["stop_reason"],
           "baseline_ms": result["baseline_ms"], "focused_ms": result.get("focused_ms"),
           "review": bool(reasons), "reasons": "; ".join(reasons),
           **result["provenance"]}
    st.session_state.history.append(row)
    if store:
        try:
            store.append(st.session_state.history_key, row)
        except Exception:
            st.warning("Sauvegarde distante indisponible : analyse conservée dans la session uniquement.")
    return reasons

def trajectory_player(image, trajectory):
    """Replay recorded windows without additional inference."""
    from streamlit.components.v1 import html as component_html
    preview = image.copy()
    preview.thumbnail((960, 720))
    buffer = io.BytesIO()
    preview.convert("RGB").save(buffer, format="JPEG", quality=85)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    frames = []
    for item in trajectory:
        x1, y1, x2, y2 = item["window_xyxy"]
        frames.append({"box": [100*x1/image.width, 100*y1/image.height,
                               100*(x2-x1)/image.width, 100*(y2-y1)/image.height],
                       "action": str(item["action"])})
    payload = json.dumps(frames, ensure_ascii=True).replace("<", "\\u003c")
    component_html("""<style>
    body{margin:0;font:14px system-ui;color:#30271c}
    .panel{background:#fffdf8;border:1px solid #e1d9ca;border-radius:16px;padding:12px}
    .stage{position:relative;width:100%;max-width:640px;margin:auto;overflow:hidden;border-radius:10px}
    img{display:block;width:100%;height:280px;object-fit:fill}
    #roi{position:absolute;box-sizing:border-box;border:3px solid #ffbd38;box-shadow:0 0 0 999px #17130b55;transition:all .35s ease}
    .controls{display:flex;align-items:center;gap:12px;margin-top:12px;flex-wrap:wrap}
    button{background:#352a20;color:white;border:0;border-radius:20px;padding:9px 18px;cursor:pointer}
    input{flex:1;accent-color:#b77913}
    @media(prefers-reduced-motion:reduce){#roi{transition:none}}
    </style><div class="panel"><div class="stage"><img alt="Image analysée" src="data:image/jpeg;base64,""" + encoded + """"><div id="roi"></div></div>
    <div class="controls"><button id="play">Lire</button><input id="seek" aria-label="Étape de trajectoire" type="range" min="0" value="0"><strong id="status" aria-live="polite"></strong></div></div>
    <script>const frames=""" + payload + """;
    const roi=document.getElementById('roi'),seek=document.getElementById('seek'),status=document.getElementById('status'),play=document.getElementById('play');
    let i=0,t=null;seek.max=frames.length-1;
    function draw(){const f=frames[i];['left','top','width','height'].forEach((k,j)=>roi.style[k]=f.box[j]+'%');seek.value=i;status.textContent=(i+1)+' / '+frames.length+' · '+f.action;}
    function stop(){clearInterval(t);t=null;play.textContent='Lire';}
    seek.oninput=()=>{stop();i=Number(seek.value);draw();};
    play.onclick=()=>{if(t){stop();return;}if(i===frames.length-1)i=0;draw();play.textContent='Pause';t=setInterval(()=>{if(i>=frames.length-1){stop();return;}i++;draw();},750);};
    draw();</script>""", height=370, scrolling=False)

def show_result(image, result, reasons):
    first, second = st.columns(2)
    with first:
        st.subheader("CNN · image entière")
        st.caption("Prédiction de référence ; aucun gain REINFORCE n’est présumé.")
        st.image(image, use_container_width=True)
        st.metric(result["baseline"]["label"], f'{result["baseline"]["confidence"]:.1%}')
        st.caption(f'Inférence CNN : {result["baseline_ms"]:.1f} ms')
    with second:
        st.subheader("CNN + REINFORCE")
        if result["focused"] is None:
            st.info("Politique indisponible : aucune prédiction REINFORCE affichée.")
        else:
            st.image(annotate(image, result["final_window"]), use_container_width=True)
            st.metric(result["focused"]["label"], f'{result["focused"]["confidence"]:.1%}')
            st.caption(f'{result["steps"]} actions · {result["stop_reason"]} · {result["focused_ms"]:.1f} ms')
    if result.get("focused") and result.get("trajectory") and tuple(result["final_window"]) == tuple(result["trajectory"][0]["window_xyxy"]):
        st.info("ROI finale identique à la fenêtre initiale. La politique peut avoir exploré puis conservé la référence.")
    if reasons:
        st.warning("Contrôle humain conseillé : " + " ; ".join(reasons))
    else:
        st.info("Aucune alerte selon les critères configurés ; cela ne prouve pas l'exactitude.")
    probs = {"CNN": result["baseline"]["probabilities"]}
    if result["focused"]:
        probs["CNN + REINFORCE"] = result["focused"]["probabilities"]
    st.subheader("Probabilités par classe")
    st.bar_chart(pd.DataFrame(probs).reindex(CLASSES))
    if result["trajectory"]:
        st.subheader("Trajectoire de l'agent")
        trajectory_player(image, result["trajectory"])
        index = st.select_slider("Étape visitée", options=list(range(len(result["trajectory"]))),
                                 value=len(result["trajectory"])-1)
        item = result["trajectory"][index]
        a,b = st.columns(2)
        with a:
            st.image(annotate(image, item["window_xyxy"], "#ffbf56"), caption=item["action"],
                     use_container_width=True)
        with b:
            st.image(image.crop(tuple(result["final_window"])), caption="ROI finale retenue",
                     use_container_width=True)
        st.dataframe(pd.DataFrame(result["trajectory"]), use_container_width=True, hide_index=True)
    st.caption("La confiance du modèle n'est pas une mesure d'exactitude. Aucun label ne guide l'agent.")
    st.download_button("Exporter cette analyse (JSON)", json.dumps(result, indent=2, ensure_ascii=False),
                       "scenefocus-analysis.json", "application/json")

with st.sidebar:
    st.title("SceneFocus AI")
    st.caption("INTELLIGENT FIELD INSPECTION")
    page = st.radio("Navigation", ["Vue générale", "Analyse d'images", "Robustesse", "Laboratoire", "Historique", "Configuration"])
    st.divider()
    if mode == "full": st.success("Moteurs vérifiés par empreintes")
    elif mode == "cnn": st.warning("Mode CNN uniquement")
    else: st.info("En attente des modèles")
    st.caption(model_message)
    st.caption("Projet universitaire · Sujet 2 REINFORCE")
    st.caption("Version : " + os.environ.get("RENDER_GIT_COMMIT", "locale")[:7])

st.markdown('<div class="sf-head"><small>VISION INTELLIGENCE / SCENEFOCUS</small><h1>Intelligent Field Inspection</h1><p>Inspection visuelle assistée · classification · exploration de régions · contrôle humain</p></div>', unsafe_allow_html=True)
st.write("")
if page == "Vue générale":
    h = st.session_state.history
    df = pd.DataFrame(h)
    total = len(h)
    reviews = sum(bool(x.get("review")) for x in h)
    paired = [x for x in h if x.get("focused") is not None]
    def average(key, rows):
        values = [float(x[key]) for x in rows if x.get(key) is not None]
        return sum(values) / len(values) if values else None
    def display(value, fmt):
        return format(value, fmt) if value is not None else "—"
    st.caption("PILOTAGE OPÉRATIONNEL · Historique privé chargé dans cette session")
    a,b,c,d = st.columns(4)
    a.metric("Analyses", total)
    b.metric("Taux de revue", display(reviews / total if total else None, ".1%"))
    c.metric("Comparaisons RL", len(paired))
    d.metric("Moteurs disponibles", {"absent":"0/2","cnn":"1/2","full":"2/2"}[mode])
    a,b,c,d = st.columns(4)
    a.metric("Confiance CNN", display(average("baseline_confidence", h), ".1%"))
    b.metric("Confiance RL", display(average("focused_confidence", paired), ".1%"))
    c.metric("Latence CNN (ms)", display(average("baseline_ms", h), ".1f"))
    d.metric("Latence RL (ms)", display(average("focused_ms", paired), ".1f"))
    st.caption("Moyennes descriptives des analyses chargées. La confiance ne mesure pas l'exactitude ; les scores scientifiques sont dans le Laboratoire.")
    if paired:
        a,b,c = st.columns(3)
        a.metric("Actions RL moyennes", display(average("steps", paired), ".1f"))
        b.metric("Accord CNN / RL", display(sum(x["baseline"] == x["focused"] for x in paired)/len(paired), ".1%"))
        delta = [float(x["focused_confidence"])-float(x["baseline_confidence"]) for x in paired if x.get("focused_confidence") is not None and x.get("baseline_confidence") is not None]
        c.metric("Écart de confiance (pts)", display(100*sum(delta)/len(delta) if delta else None, "+.1f"))
    if total:
        left, right = st.columns(2)
        with left:
            st.subheader("Contrôle humain")
            st.bar_chart(pd.Series({"À vérifier": reviews, "Sans alerte": total-reviews}, name="Analyses"))
        with right:
            st.subheader("Activité quotidienne (UTC)")
            dates = pd.to_datetime(df["date_utc"], errors="coerce", utc=True).dropna()
            if not dates.empty:
                st.line_chart(dates.dt.floor("D").value_counts().sort_index().rename("Analyses"))
    else:
        st.info("Les KPI de performance opérationnelle seront calculés après la première analyse. Aucun résultat fictif.")
    st.subheader("État opérationnel")
    x,y,z = st.columns(3)
    x.metric("CNN", "Présent" if CNN.is_file() else "Absent")
    y.metric("Politique RL", "Vérifiée" if mode == "full" else "En attente")
    z.metric("Rapport de sélection", "Présent" if REPORT.is_file() else "Absent")
    if mode != "full":
        st.info("Les analyses IA seront activées à réception des poids entraînés. Le laboratoire de perturbations est déjà utilisable.")
    st.subheader("Flux d'inspection")
    for col, (number, label) in zip(st.columns(5), [("01","Importer"),("02","CNN"),("03","Explorer"),("04","Comparer"),("05","Exporter")]):
        col.metric(label, number)
    st.caption("Étapes du pipeline, et non progression d'une analyse en cours.")
    st.info("L'application trie six catégories de scènes ; elle ne détecte pas les dommages, défauts matériels ou risques physiques.")
    st.subheader("Catégories de scènes")
    names = {"buildings":"Bâtiments","forest":"Forêt","glacier":"Glacier","mountain":"Montagne","sea":"Mer","street":"Rue"}
    for i, col in enumerate(st.columns(3)):
        for name in CLASSES[i*2:i*2+2]:
            col.markdown(f"**{names[name]}** · {name}")
    if h:
        st.subheader("Distribution des prédictions de la session")
        st.bar_chart(pd.Series([x["focused"] or x["baseline"] for x in h]).value_counts().reindex(CLASSES,fill_value=0))
    if h:
        st.dataframe(pd.DataFrame(h).tail(10), hide_index=True, use_container_width=True)
    else:
        st.caption("Aucune analyse réalisée dans cette session.")
elif page == "Analyse d'images":
    st.subheader("Nouvelle inspection")
    if mode == "absent":
        st.warning("Prévisualisation disponible ; le bouton d'analyse est désactivé tant que le checkpoint CNN manque.")
    elif mode == "cnn":
        st.info("Mode CNN uniquement : la comparaison REINFORCE reste indisponible.")
    st.caption("Le seuil sert au contrôle humain et ne modifie pas les prédictions. La scène attendue ne guide pas l'agent.")
    files = st.file_uploader("Photos JPEG, PNG ou WebP (15 Mo par fichier)",
                             type=["jpg","jpeg","png","webp"], accept_multiple_files=True)
    a,b,c = st.columns(3)
    threshold = a.slider("Seuil de revue", 0.0, 1.0, .60, .05)
    expected = b.selectbox("Scène attendue (facultatif)", ["Non renseignée", *CLASSES])
    steps = c.slider("Budget d'actions", 1, 10, 10)
    expected = None if expected == "Non renseignée" else expected
    if files:
        try:
            st.image(read_upload(files[0]), caption=files[0].name, width=320)
        except (ValueError, OSError, Image.DecompressionBombError) as exc:
            st.warning(str(exc))
    if st.button("Analyser les photos", type="primary", disabled=not files or mode=="absent"):
        if len(files) > 20:
            st.error("Maximum 20 photos par analyse.")
        else:
            try:
                engine = service()
                for file in files:
                    try:
                        image = read_upload(file)
                        result = engine.analyze(image, max_steps=steps)
                        reasons = add_record(file.name, image, result, threshold, expected)
                        st.session_state.last = (image, result, reasons)
                    except (ValueError, OSError, RuntimeError) as exc:
                        st.error(f"{file.name} : {exc}")
            except Exception as exc:
                st.error(f"Chargement des modèles impossible : {exc}")
    if st.session_state.last:
        st.caption("Dernière analyse réussie de la session")
        show_result(*st.session_state.last)
elif page == "Robustesse":
    st.subheader("Laboratoire de perturbations")
    st.caption("Importe une image pour visualiser une transformation réelle, même sans modèle. La comparaison IA nécessite le CNN.")
    file = st.file_uploader("Image de référence", type=["jpg","jpeg","png","webp"], key="robust_file")
    from src.evaluation.perturbations import DEFAULT_SEVERITIES, apply_perturbation
    from PIL import Image
    names = {"Flou":"blur","Bruit":"noise","Luminosité":"brightness","Occultation":"occlusion","Distracteurs de bordure":"distractor","Compression JPEG":"jpeg"}
    kind = st.selectbox("Perturbation", list(names))
    severity = st.selectbox("Niveau R4 (paramètre exact)", DEFAULT_SEVERITIES[names[kind]])
    st.caption("Protocole R4 : 6 perturbations × 2 niveaux, seed 42, index 0 pour cette image illustrative.")
    if file:
        try:
            original = read_upload(file)
            changed = Image.fromarray(apply_perturbation(original, names[kind], severity, seed=42, index=0))
            a,b = st.columns(2)
            a.image(original, caption="Original", use_container_width=True)
            b.image(changed, caption=f"{kind} · paramètre {severity:g}", use_container_width=True)
            if st.button("Comparer les prédictions", disabled=mode=="absent"):
                engine = service()
                st.session_state.robustness = (kind,severity,engine.analyze(original),engine.analyze(changed))
        except Exception as exc:
            st.error(str(exc))
    if st.session_state.robustness:
        k,s,original,changed = st.session_state.robustness
        st.caption(f"Dernière comparaison réussie : {k} · paramètre {s:g}")
        rows = []
        for method in ("baseline","focused"):
            if original[method] and changed[method]:
                rows.append({"méthode": method, "original":original[method]["label"],
                             "perturbé":changed[method]["label"],
                             "confiance originale":original[method]["confidence"],
                             "confiance perturbée":changed[method]["confidence"]})
        st.dataframe(rows, hide_index=True, use_container_width=True)
        st.caption("Comparaison illustrative sur une image, pas un score global de robustesse.")
elif page == "Laboratoire":
    st.subheader("Résultats expérimentaux")
    runs = sorted(RESULTS.glob("reinforce/*/run_config.json"))
    if not runs:
        st.info("Aucun run scientifique importé. Les graphiques s'afficheront à partir des fichiers réels.")
        st.markdown("**Résultats attendus**")
        st.dataframe([{"Indicateur":n,"Source":p,"État":"Non mesuré"} for n,p in [
            ("Récompense / convergence","train_metrics.csv"),("Macro F1 de validation","validation_selection.json"),
            ("Accuracy et F1 CNN","test_metrics.json"),("Comparaison CNN / RL sur test","Évaluation R4")]],hide_index=True)
        st.caption("Aucune courbe ou valeur expérimentale n'est simulée.")
    else:
        cfg = st.selectbox("Run", runs, format_func=lambda p: p.parent.name)
        st.json(json.loads(cfg.read_text(encoding="utf-8")))
        csv_path = cfg.parent / "train_metrics.csv"
        if csv_path.is_file():
            df = pd.read_csv(csv_path)
            if {"episode","reward"}.issubset(df.columns):
                df["reward_lissée"] = df["reward"].rolling(20,min_periods=1).mean()
                st.line_chart(df.set_index("episode")[["reward","reward_lissée"]])
            st.dataframe(df.tail(50), hide_index=True)
        selection = cfg.parent / "validation_selection.json"
        if selection.is_file():
            st.json(json.loads(selection.read_text(encoding="utf-8")))
    summaries = sorted(RESULTS.glob("r4/seed_*/r4_summary.json"))
    if summaries:
        st.subheader("Évaluation statistique et robustesse R4")
        selected_r4 = st.selectbox("Seed de politique", summaries, format_func=lambda p: p.parent.name)
        summary = json.loads(selected_r4.read_text(encoding="utf-8"))
        st.caption("Résultats enregistrés hors ligne ; les empreintes identifient les modèles évalués.")
        st.json(summary["meta"])
        rows = []
        for condition, metrics in summary["conditions"].items():
            for method, val in metrics["methods"].items():
                paired = metrics["paired_vs_full_image"].get(method, {})
                rows.append({"condition":condition,"méthode":method,"accuracy":val["accuracy"],"macro F1":val["macro_f1"],"IC 95 %":str(val["accuracy_ci95"]),"p McNemar":paired.get("mcnemar_p"),"latence ms":val["mean_latency_ms"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        for figure in sorted((selected_r4.parent / "figures").glob("*.png")):
            st.image(str(figure), caption=figure.stem, use_container_width=True)
    test = ROOT / "outputs/test_metrics.json"
    if test.is_file():
        st.subheader("CNN — test officiel")
        data = json.loads(test.read_text(encoding="utf-8"))
        st.json(data)
elif page == "Historique":
    st.subheader("Historique privé des inspections")
    if store:
        st.caption("Métadonnées persistantes PostgreSQL, sans photos ni noms de fichiers. Conserve ta clé privée pour retrouver tes résultats après redémarrage.")
        with st.expander("Clé privée de récupération"):
            st.code(st.session_state.history_key)
            recovery = st.text_input("Retrouver un historique", type="password", key="recovery_input")
            if st.button("Restaurer"):
                try:
                    key_hash(recovery)
                    records = store.recent(recovery)
                    st.session_state.history_key = recovery
                    st.session_state.history = records
                    st.session_state.last = None
                    st.session_state.robustness = None
                    st.success(f"{len(records)} enregistrements restaurés.")
                except Exception:
                    st.error("Clé invalide ou stockage indisponible.")
            if st.button("Nouvel historique privé"):
                st.session_state.history_key = new_key()
                st.session_state.history = []
                st.session_state.last = None
                st.session_state.robustness = None
                st.rerun()
    else:
        st.caption("Stockage distant non configuré : historique de session uniquement.")
    df = pd.DataFrame(st.session_state.history)
    if df.empty:
        st.info("Aucune analyse.")
    else:
        only = st.toggle("Uniquement les analyses à vérifier")
        shown = df[df["review"]] if only else df
        st.dataframe(shown, hide_index=True, use_container_width=True)
        st.download_button("Exporter le CSV", shown.to_csv(index=False).encode("utf-8-sig"),
                           "scenefocus-inspections.csv","text/csv")
        st.caption("Les photographies ne sont pas stockées. Effacer la vue locale ne supprime pas les enregistrements distants.")
        if st.button("Effacer la vue locale"):
            st.session_state.history = []
            st.session_state.last = None
            st.session_state.robustness = None
            st.rerun()
else:
    st.subheader("Configuration et traçabilité")
    st.write(model_message)
    st.dataframe([{"Artefact":"CNN","Fichier":CNN.name,"Présent":CNN.is_file()},
                  {"Artefact":"REINFORCE","Fichier":POLICY.name,"Présent":POLICY.is_file()},
                  {"Artefact":"Rapport de sélection","Fichier":REPORT.name,"Présent":REPORT.is_file()}],
                 hide_index=True)
    st.markdown("Les checkpoints sont fournis par l'équipe au déploiement. Aucun chargement de poids arbitraires via l'interface.")
    st.subheader("Stockage")
    if store:
        try:
            with store.connect() as conn:
                conn.execute("SELECT 1 FROM scenefocus_history LIMIT 1")
            st.success("Connexion PostgreSQL et table d'historique disponibles.")
        except Exception:
            st.warning("Stockage configuré mais indisponible.")
    else:
        st.info("Mode historique de session : DATABASE_URL absent.")
    st.markdown("**Limites :** six classes, données Intel, modèle non calibré par défaut, revue humaine nécessaire. L'application n'est pas un dispositif de sécurité.")
