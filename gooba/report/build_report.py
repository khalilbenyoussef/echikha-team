"""Build the report (French, PDF, at most 10 pages).   python build_report.py

Inputs: team.json; data_stats.json (analyse_data.py); results/*.json (each Kaggle results.json, else results_from_log.json);
boards/*.json (result_*.json files from board_bench.py); agent_out/pareto*.png and workflow.png if present.
Anything not measured yet is printed as "à mesurer": no number is invented.
"""
import base64, html, json, statistics, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
ARMS = {"A": "A : référence (base équilibrée par copies)", "B": "B : + voile d'eau", "C": "C : + contraste faible et flou", "D": "D : + bruit léger"}
TODO = '<span class="todo">à mesurer</span>'


def load_runs():
    runs = {}
    files = sorted((HERE / "results").glob("*.json"))
    for f in files:
        for r in json.loads(f.read_text(encoding="utf-8"))["runs"]:
            if r.get("status") != "ok" or r.get("cut_by_time"):
                continue
            runs[(r["arm"], r["optim"], r["seed"])] = {
                "val": r["val"]["mAP50-95"], "val50": r["val"]["mAP50"], "test": r["test"]["mAP50-95"], "test50": r["test"]["mAP50"],
                "recall": r["test"]["recall"], "hard": r["hard"]["mAP50-95"], "val_clean": r["val_clean"]["mAP50-95"],
                "test_clean": r["test_clean"]["mAP50-95"], "per_class": r["test"].get("per_class")}
    log = json.loads((HERE / "results_from_log.json").read_text(encoding="utf-8"))
    for row in log["rows"]:                                  # only for runs no results.json provides
        d = dict(zip(log["columns"], row))
        runs.setdefault((d["arm"], d["optim"], d["seed"]), d)
    return runs, [f.name for f in files]


def groups(runs):
    out = {}
    for (arm, optim, seed), r in runs.items():
        out.setdefault((arm, optim), []).append((seed, r))
    return dict(sorted(out.items()))


def ms(values):
    if len(values) == 1:
        return f"{values[0]:.3f}"
    return f"{statistics.mean(values):.3f} ± {statistics.stdev(values):.3f}"


def table(head, rows, cls=""):
    return (f'<table class="{cls}"><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>")


def img(path, width="100%"):
    if not path.exists():
        return ""
    return f'<img style="width:{width}" src="data:image/png;base64,{base64.b64encode(path.read_bytes()).decode()}">'


def boards_section():
    rows, stress = [], []
    for f in sorted((HERE / "boards").glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        s, e = r["speed"], r.get("energy")
        rows.append([html.escape(r["board"]), html.escape(r["engine"]), html.escape(r["model"]), s["fps"], s["pipeline"]["p50_ms"], s["pipeline"]["p95_ms"],
                     r.get("ram_running_mb") or "-", f"{r['model_mb']:.1f}",
                     f"{e['watts']} W ; {e['joules_per_image']} J ; {e['fps_per_watt']}" if e else TODO])
        w = r.get("stress", {}).get("windows", [])
        if w:
            temps = [x["temperature_c"] for x in w if x.get("temperature_c") is not None]
            flags = sorted({x["throttled_flags"] for x in w if "throttled_flags" in x})
            stress.append([html.escape(r["board"]), f"{r['stress']['minutes']} min", f"{w[0]['fps']} → {w[-1]['fps']}",
                           f"{r.get('temperature_before_c')} → max {max(temps)}" if temps else "-", ", ".join(flags) or "non lu"])
    head = ["Carte", "Moteur", "Modèle", "FPS", "p50 ms", "p95 ms", "RAM utilisée Mo", "Taille Mo", "Énergie : W ; J/image ; FPS/W"]
    if not rows:
        rows = [["Raspberry Pi 5 (… Go)", "ONNX Runtime / NCNN", "yolo12n"] + [TODO] * 6,
                ["Jetson Nano B01 (4 Go)", "TensorRT FP16", "yolo12n"] + [TODO] * 6]
    if not stress:
        stress = [["Raspberry Pi 5", TODO, TODO, TODO, TODO], ["Jetson Nano B01", TODO, TODO, TODO, TODO]]
    return table(head, rows, "small") + "<h3>Test d'endurance : température et bridage</h3>" + table(["Carte", "Durée", "FPS début → fin", "Température °C", "Drapeaux de bridage"], stress)


def build():
    team = json.loads((HERE / "team.json").read_text(encoding="utf-8"))
    st = json.loads((HERE / "data_stats.json").read_text(encoding="utf-8"))
    runs, files = load_runs()
    g = groups(runs)
    base = g[("A", "default")]
    mean = lambda rr, k: statistics.mean(r[k] for _, r in rr)
    names = list(st["balance"]["boxes_before"])

    abl = []
    for (arm, optim), rr in g.items():
        label = ARMS[arm] + (" (AdamW + cosinus)" if optim == "adamw_cos" else "")
        delta = lambda k: "—" if (arm, optim) == ("A", "default") else f"{100 * (mean(rr, k) - mean(base, k)):+.1f}"
        abl.append([label, len(rr)] + [ms([r[k] for _, r in rr]) for k in ("val", "val_clean", "test", "test_clean", "hard")] + [delta("val_clean"), delta("test")])
    detail = [[arm, optim, seed] + [f"{r[k]:.4f}" for k in ("val", "val50", "test", "test50", "recall", "hard", "val_clean", "test_clean")]
              for (arm, optim, seed), r in sorted(runs.items())]
    chosen = max(g, key=lambda k: mean(g[k], "val_clean"))
    c = g[chosen]
    few = [f"{ARMS[a][:1]}{' AdamW' if o != 'default' else ''} : {len(rr)}" for (a, o), rr in g.items() if len(rr) < 3 and (a, o) in (("A", "default"), chosen)]
    seeds_note = (f'<p class="warn">Moins de 3 graines pour : {", ".join(few)}. Le barème en demande 3 à 5 ; les écarts ci-dessous sont donc indicatifs.</p>' if few else "")

    per_class = ""
    have = {k: [r["per_class"] for _, r in v if r.get("per_class")] for k, v in (("base", base), ("best", c))}
    if have["base"] and have["best"]:
        rows = []
        for n in names:
            a = [p[n]["mAP50-95"] for p in have["base"] if n in p]
            b = [p[n]["mAP50-95"] for p in have["best"] if n in p]
            if a and b:
                rows.append([n, st["splits"]["test"]["per_class"][n], f"{statistics.mean(a):.3f}", f"{statistics.mean(b):.3f}", f"{100 * (statistics.mean(b) - statistics.mean(a)):+.1f}"])
        per_class = "<h3>Par classe (test, mAP50-95)</h3>" + table(["Classe", "Objets test", "Référence", "Modèle retenu", "Écart (points)"], rows, "small")

    splits = [[k, v["images"], v["boxes"]] for k, v in st["splits"].items()]
    classes = [[n] + [st["splits"][k]["per_class"][n] for k in ("train", "val", "test")] + [st["balance"]["boxes_after"][n]] for n in names]
    q, s = st["quality"], st["box_side_at_640"]
    agent = HERE / "agent_out"
    figures = "".join(img(agent / n) for n in ("pareto.png", "pareto_cpu.png"))
    workflow = img(agent / "workflow.png", "80%")
    screen = img(HERE / "fig_platform.png", "88%")

    page = f"""<!doctype html><html lang="fr"><meta charset="utf-8"><style>
@page {{ size: A4; margin: 14mm 14mm; }}
body {{ font: 10pt/1.38 "Segoe UI", sans-serif; color:#1b2733; }}
h1 {{ font-size:17pt; margin:0 0 2px; }} h2 {{ font-size:12.5pt; margin:12px 0 5px; border-bottom:1px solid #9bb; break-after:avoid; }}
h3 {{ font-size:10.5pt; margin:8px 0 3px; break-after:avoid; }} p {{ margin:4px 0; }} ul {{ margin:4px 0; padding-left:18px; }}
table {{ border-collapse:collapse; width:100%; margin:4px 0 6px; break-inside:avoid; font-size:8.6pt; }} table.small {{ font-size:7.8pt; }}
th, td {{ border:1px solid #c3d0da; padding:2px 5px; text-align:left; }} th {{ background:#eaf1f6; }}
img {{ display:block; margin:5px auto; break-inside:avoid; }}
.todo {{ background:#ffe9a8; padding:0 3px; }} .warn {{ background:#fff4d6; border-left:3px solid #d99a00; padding:4px 8px; }}
code {{ font-size:8.8pt; }}
</style><body>
<h1>Détection de déchets sous-marins sur matériel embarqué</h1>
<p><b>GREENATHON 1.0, challenge SmallTrash-Net.</b> Équipe {html.escape(team['team'])} : {html.escape(team['members'])} ({html.escape(team['school'])}). 5–6 décembre 2026.</p>

<h2>1. Résumé</h2>
<p>Détecteur YOLOv12n (2,59 M de paramètres, 7,5 GFLOPs à 640×640) entraîné sur la base « detect underwater » équilibrée, avec des copies dégradées « sous-marines » des images de classes rares. Modèle retenu sur la validation sans quasi-doublons : <b>{ARMS[chosen[0]]}</b> ; test mAP50-95 {ms([r['test'] for _, r in c])}, mAP50 {ms([r['test50'] for _, r in c])}, rappel {ms([r['recall'] for _, r in c])}. Le gain moyen sur le score global est faible (écart au test : {100 * (mean(c, 'test') - mean(base, 'test')):+.1f} point) ; nous le disons tel quel.</p>

<h2>2. Préparation et analyse des données (P1)</h2>
{table(["Partie", "Images (1920×1080)", "Objets"], splits)}
{table(["Classe", "train", "val", "test", "train après équilibrage"], classes, "small")}
{img(HERE / "fig_classes.png", "92%")}
<h3>Qualité des images sous-marines ({q['images']} images mesurées)</h3>
<ul>
<li>Dominante vert-bleu : intensité moyenne rouge {q['mean_red']:.0f}, vert {q['mean_green']:.0f}, bleu {q['mean_blue']:.0f} ; le rouge est le canal le plus faible dans {q['share_red_weakest_pct']:.0f} % des images.</li>
<li>Faible contraste : écart-type de luminance médian {q['contrast_median']:.1f} (10 % des images sous {q['contrast_p10']:.1f}).</li>
<li>Netteté variable : variance du laplacien médiane {q['sharpness_median']:.0f}, 10 % des images sous {q['sharpness_p10']:.0f} (flou).</li>
<li>Petits objets : côté médian {s['median_px']:.0f} px à 640 ; {s['under_32px_pct']:.0f} % sous 32 px, {s['under_16px_pct']:.0f} % sous 16 px.</li>
</ul>
{img(HERE / "fig_quality.png", "92%")}
<h3>Fuite entre les parties</h3>
<p>Les images viennent de vidéos : 448 des 1065 images de validation et 235 des 532 images de test ont une image presque identique à l'entraînement (corrélation de vignettes 64×36 en gris &gt; 0,98, contrôlée à l'œil). Aucune image strictement identique entre les parties. Nous gardons le découpage fourni et publions les scores sur toutes les images <b>et</b> sur les sous-ensembles « propres » sans quasi-doublon ; le modèle est choisi sur la validation propre. Les scores complets sont donc optimistes.</p>
<h3>Équilibrage (obligatoire)</h3>
<p>Échantillonnage par facteur de répétition (Gupta et al., LVIS, arXiv 1908.03195, annexe B.2) : pour la classe c présente dans une fraction f des images, r<sub>c</sub> = max(1, √(t/f)) ; une image prend le plus grand r de ses classes. Nos choix : t = fréquence de la classe la plus fréquente, maximum 6, arrondi aléatoire, copies écrites sur disque. Entraînement : {st['balance']['train_images_before']} → {st['balance']['train_images_after']} images. Limite : les objets partagent les images, donc l'équilibrage porte sur les images par classe plus que sur les objets.</p>

<h2>3. Référence et contribution (P2, P3)</h2>
<p><b>Référence (A)</b> : YOLOv12n pré-entraîné COCO, architecture et réglages Ultralytics non modifiés, entraîné sur la base équilibrée (le règlement impose de travailler sur la base équilibrée).</p>
<p><b>Contribution</b> : seules les copies ajoutées par l'équilibrage sont dégradées (les boîtes ne changent pas). Toutes les variantes ont les mêmes images et le même nombre de copies, ce qui isole l'effet de chaque ajout.</p>
<ul>
<li><b>B, voile d'eau</b> : I = J·e<sup>−βd</sup> + A·(1 − e<sup>−βd</sup>), d ∈ [0,5 ; 2], voile bleuté β = (0,12 ; 0,07 ; 0,03), A = (0,05 ; 0,10 ; 0,25) ou verdâtre β = (0,12 ; 0,04 ; 0,08), A = (0,05 ; 0,20 ; 0,10) (formules : Nabahirwa et al., arXiv 2509.17561).</li>
<li><b>C</b> : B + contraste réduit (facteur 0,75 à 1) et flou gaussien (rayon 0,5 à 2), chacun avec probabilité 0,5. Nos plages sont plus douces que la source : à 0,6 les objets pâles disparaissaient.</li>
<li><b>D</b> : C + bruit gaussien (σ = 0,05) ou poivre et sel (p = 0,01), environ 5 % des images d'entraînement pour chacun.</li>
</ul>
<h3>Positionnement</h3>
<p>Nous n'améliorons pas les images avant détection : deux études rapportent aucun gain, voire une perte (Wang et al., arXiv 2311.18814 ; Awad et al., arXiv 2411.14626), et cela coûterait du temps sur la carte. Restyler les classes rares n'est pas nouveau (Chen et al., arXiv 2101.07959, avec CycleGAN, sans résultats de détection) ; notre apport est une version par formules, sans coût à l'inférence, avec une ablation mesurée sur cette base.</p>
<h3>Protocole</h3>
<p>50 époques (arrêt anticipé 15), images 640, lot 16, optimiseur Ultralytics par défaut ; variante supplémentaire AdamW 10<sup>−3</sup> → 10<sup>−5</sup> avec cosinus (valeurs de Nguyen, arXiv 2506.23505). GPU T4 (Kaggle), Ultralytics 8.4.226, PyTorch 2.11.0, Python 3.13. Graines notées par entraînement. Score principal : mAP50-95. « Dégradé » : validation propre transformée par une distorsion différente de celles de l'entraînement (gamma 1,4 et dérive de couleur, flou carré, JPEG qualité 30). C'est un test de robustesse <b>synthétique</b>.</p>

<h2>4. Résultats et ablation</h2>
{seeds_note}
{table(["Variante", "graines", "val", "val propre", "test", "test propre", "dégradé", "Δ val propre", "Δ test"], abl, "small")}
<p class="small">mAP50-95 ; moyenne ± écart-type (n−1) quand n &gt; 1. Δ en points par rapport à A.</p>
<h3>Analyse statistique</h3>
<ul>
<li>Sur le score global, les écarts sont de l'ordre du point, et leur signe n'est pas le même en validation et au test pour D. Avec si peu de graines, nous ne concluons pas à un gain de précision.</li>
<li>L'effet net est la robustesse : sur la validation dégradée, D obtient {ms([r['hard'] for _, r in g[('D', 'default')]])} contre {ms([r['hard'] for _, r in base])} pour A. La distorsion est artificielle et parente de celles de l'entraînement (couleur, flou) : ce n'est pas une preuve sur de nouveaux sites. Le modèle retenu y obtient {ms([r['hard'] for _, r in c])} : la règle de choix, fixée avant l'entraînement, est la validation propre ; D serait préférable si la robustesse primait.</li>
<li>Le changement d'optimiseur (D, AdamW + cosinus) n'apporte rien sur une graine.</li>
</ul>
{per_class}
<h3>Détail par entraînement</h3>
{table(["var.", "optim.", "graine", "val", "val mAP50", "test", "test mAP50", "rappel test", "dégradé", "val propre", "test propre"], detail, "small")}
<p>Fichiers de résultats utilisés : {", ".join(files) if files else "tableau transcrit du journal Kaggle"}.</p>

<h2>5. Embarqué (P5)</h2>
<p>Export ONNX (opset 12, 10,6 Mo ; poids PyTorch 5,5 Mo) ; 2,586 M de paramètres ; 7,54 GFLOPs (3,77 G MACs). Précision gardée en FP16 : validation 0,6210 → 0,6199 (−0,1 point), mesurée sur le GPU Kaggle avec le modèle C graine 0 ; ce n'est pas une mesure sur la carte. Protocole sur carte : image 640×640, chaîne complète (préparation, modèle, NMS), 200 images après 20 de chauffe, puis endurance avec relevé toutes les 30 s ; énergie au wattmètre USB.</p>
{boards_section()}

<h2>6. Agent d'expérimentation (P6)</h2>
<p>Un agent (Python, avec une version Rust aux sorties identiques) lance les expériences d'export, de précision et de latence, journalise paramètres, durées et versions, construit l'ablation, trace le front de Pareto et le schéma du flux, et <b>propose</b> les entraînements manquants qu'un humain approuve. Ses règles :</p>
<ul>
<li>un gain n'est annoncé que s'il dépasse la dispersion entre graines ; le modèle est choisi sur la validation propre, jamais sur le test ;</li>
<li>chaque expérience est journalisée ; précision, latence et énergie sont comparées ensemble ;</li>
<li>une mesure de temps GPU peu plausible (pas plus lente en grande image, ou carte bridée) est refaite puis écartée ; les entraînements de moins de 30 époques ne classent pas les modèles ; seuils choisis par nous.</li>
</ul>
{workflow}<p>Figure ci-dessous : mesures sur <b>ordinateur portable</b> (CPU, et GPU en lots), pas sur les cartes ; précision sur la validation propre ; 48 expériences réussies, aucune échouée.</p>{figures if figures else '<p>Courbe précision–latence–énergie : ' + TODO + ' (à produire par l’agent avec les poids entraînés).</p>'}
<p>Rust contre Python (CPU portable, 640 px, 9 tours alternés) : temps par image sans différence nette (70,2 contre 71,3 ms) ; démarrage à froid 241 contre 663 ms ; mémoire de pointe 140 contre 175 Mo. Non essayé sur les cartes.</p>

<h2>7. Mission simulée</h2>
<p>Plateforme web à deux rôles : le client dessine la zone en mer, choisit le nombre de drones et reçoit une estimation (profondeur EMODnet, grille grossière) ; l'opérateur approuve avant tout départ, suit les drones et confirme les détections douteuses. <b>Réel</b> : le détecteur et les images sous-marines (test sans quasi-doublon). <b>Simulé</b> : drones, positions, liaison radio. <b>Test du modèle dans la mission</b> : les images ont des annotations ; pour chaque mission la plateforme compte les objets présents, ceux que le modèle trouve (même classe, recouvrement ≥ 0,5) et les fausses détections, avant la vérification de l'opérateur. Sur une mission de démonstration au seuil 0,25 (60 images de test sans quasi-doublon, 256 objets annotés) : 191 objets trouvés (rappel 75 %), précision 81 %. Prix et coûts sont des hypothèses, pas des prix de marché. Un véhicule autonome sous-marin lancé d'un bateau est envisagé ; le GPS n'est disponible qu'en surface.</p>
{screen}

<h3>Apprentissage à partir de l'opérateur (conçu et testé ; aucun réentraînement lancé)</h3>
<p>L'opérateur confirme ou rejette chaque boîte, les moins sûres d'abord. Quatre règles : seules les boîtes jugées par une personne deviennent des étiquettes, car les pseudo-étiquettes s'écartent de la vérité (arXiv 2207.08185, 2106.00168) ; une image n'est utilisée que si aucun objet ne manque ; les anciennes images d'entraînement sont remélangées contre l'oubli (arXiv 2306.03534, étudié sur des classifieurs linéaires) ; les images de validation et de test ne sont jamais exportées, et un nouveau modèle ne remplace l'ancien que s'il gagne au moins 0,0054 de mAP50-95 sur la validation propre figée (seuil choisi par nous). Les images de la démonstration viennent du test : elles sont donc protégées. Ce n'est pas du RLHF au sens des modèles de langue.</p>

<h2>8. Limites</h2>
<ul>
<li>Quasi-doublons vidéo entre les parties : les scores complets sont optimistes ; les sites nouveaux ne sont pas testés.</li>
<li>Peu de graines ; certaines classes ont peu d'objets au test (bag_plastic, animal_fish), leurs scores sont bruités.</li>
<li>Le test de robustesse est synthétique. Les comptes de la plateforme sont des détections par image, pas des objets distincts.</li>
<li>La plateforme est une démonstration locale ; elle ne pilote aucun véhicule.</li>
</ul>

<h2>9. Reproductibilité</h2>
<p>Dans l'archive : notebook d'entraînement (données, nettoyage, équilibrage, dégradations, graines), poids .pt et .onnx, fichiers results.json et versions.txt, code de mesure sur carte, agent et son journal. Données : universe.roboflow.com/fatmas-workspace-kgmvv/detect-underwater-lfukb (version 1).</p>
</body></html>"""
    (HERE / "rapport.html").write_text(page, encoding="utf-8")
    pdf = HERE / "rapport.pdf"
    subprocess.run([CHROME, "--headless=new", "--no-pdf-header-footer", f"--user-data-dir={tempfile.mkdtemp()}",
                    f"--print-to-pdf={pdf}", (HERE / "rapport.html").as_uri()], check=True, capture_output=True, timeout=180)
    import pypdf
    pages = len(pypdf.PdfReader(str(pdf)).pages)
    blanks = page.count('class="todo"') + page.count("[NOM") + page.count("[MEMBRES") + page.count("[ÉTAB")
    print(f"{pdf}: {pages} pages (limit 10), {blanks} blank(s) left, chosen: arm {chosen}, runs {len(runs)}, result files {files or 'log table'}")
    if pages > 10:
        sys.exit("TOO LONG: shorten before submitting")


if __name__ == "__main__":
    build()
