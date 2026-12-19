# Visual search on COCO-Search18

**AI Case Studies · ISIA · University of Mons**

Where do people look when searching for a named object? This project compares human eye fixations with baseline saliency maps, CLIPSeg segmentation maps and two ways of explaining a CLIP image–text score, Grad-CAM and Grad-ECLIP.

## Choose a notebook

The notebooks run independently. Choose **Open in Colab**, then **File → Save a copy in Drive** to keep your work. The instructions use the French section names shown in the notebooks.

| Task | Source | Run | Instructions |
| --- | --- | --- | --- |
| Build human attention maps and evaluate baselines | [Dataset and baselines](COCOSearch18_BaseDeDonnees_GNAM.ipynb) | [Open in Colab](https://colab.research.google.com/github/codes-de-master/AI_case_studies-ISIA/blob/main/COCOSearch18_BaseDeDonnees_GNAM.ipynb) | [Baseline procedure](#dataset-and-baselines) |
| Segment a target using its category as a text prompt | [CLIPSeg](clipseg/CLIPSEG_CLEAN.ipynb) | [Open in Colab](https://colab.research.google.com/github/codes-de-master/AI_case_studies-ISIA/blob/main/clipseg/CLIPSEG_CLEAN.ipynb) | [CLIPSeg procedure](#clipseg) |
| Compare Grad-CAM and Grad-ECLIP on the same image and prompt | [Grad-ECLIP](gradECLIP/Grad_ECLIP_COCO_Search18_corrige.ipynb) | [Open in Colab](https://colab.research.google.com/github/codes-de-master/AI_case_studies-ISIA/blob/main/gradECLIP/Grad_ECLIP_COCO_Search18_corrige.ipynb) | [Grad-ECLIP procedure](#grad-cam-and-grad-eclip) |

**To inspect results without running code**, open the [comparison for the bottle task](gradECLIP/output/bottle/000000001455/comparaison_trois_modeles.png) and its [scores](gradECLIP/output/bottle/000000001455/metriques_trois_modeles.csv). For the full gallery, use **Code → Download ZIP** on GitHub, extract the archive and open `index_trois_modeles.html` in [gradECLIP/output](gradECLIP/output) locally. Keep its category folders alongside it.

## Prepare the data

Use a fresh Colab runtime for each notebook. Choose **Runtime → Change runtime type → T4 GPU** if available. CPU inference is slower. Internet access is needed for packages, model weights and any missing data. The notebooks assume Colab’s Python environment. If a scientific package is missing, run `%pip install numpy pandas scipy matplotlib pillow tqdm` in an extra cell and rerun the imports.

The [shared image set](gradECLIP/common-dataset) contains **180 image–target pairs** across 18 categories. Keep the category directories and 12-digit filenames intact. For example, `000000031382.jpg` occurs under both `chair` and `fork`. The [annotation audit](gradECLIP/output/audit_donnees.csv) covers 138 pairs with human fixations. The remaining 42 pairs can still receive model predictions.

### For the baseline and CLIPSeg notebooks

For dataset runs, prepare these folders **once** in the Google Drive account you will mount in Colab. The [CLIPSeg single-image demo](#clipseg) requires only the installation cell. Here `MyDrive` means `/content/drive/MyDrive`.

| Location in Drive | What to put there |
| --- | --- |
| `MyDrive/COMMON_DATASET/` | Copy the **contents** of `gradECLIP/common-dataset/` here. Check that `COMMON_DATASET/bottle/000000001455.jpg` exists. |
| `MyDrive/cocosearch18/data/` | Extract only `coco_search18_fixations_TP_train_split1.json` and `coco_search18_fixations_TP_validation_split1.json` from the [target-present fixation archive](https://saliency.tuebingen.ai/data/coco_search18_TP.zip). |
| `MyDrive/results_metriques/` | Create this empty folder for the CLIPSeg plot. |

The JSON files contain the participants’ scanpaths. CLIPSeg reads **every JSON** in its data folder. Keep other splits and generated files elsewhere. Back up any previous results in Drive before rerunning, as the notebooks reuse output names.

<details>
<summary><strong>Optional setup cell</strong> — prepare these folders directly in Colab without downloading the full repository</summary>

Run this in a [blank Colab notebook](https://colab.research.google.com/#create=true), authorize Drive access and wait for the final count. It downloads the image subset and the two annotation files. Existing input files are left in place.

```python
from pathlib import Path
from subprocess import run
from urllib.request import urlretrieve
from zipfile import ZipFile
from google.colab import drive
import shutil

drive.mount("/content/drive")
root = Path("/content/drive/MyDrive")
images = root / "COMMON_DATASET"
data = root / "cocosearch18/data"
data.mkdir(parents=True, exist_ok=True)
(root / "results_metriques").mkdir(exist_ok=True)

repo = Path("/content/isia-inputs")
if not (repo / ".git").exists():
    run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
         "https://github.com/codes-de-master/AI_case_studies-ISIA.git",
         str(repo)], check=True)
run(["git", "-C", str(repo), "sparse-checkout", "set",
     "gradECLIP/common-dataset"], check=True)

source = repo / "gradECLIP/common-dataset"
photos = sorted(source.glob("*/*.jpg"))
assert len(photos) == 180, "Check the image download"
for photo in photos:
    dest = images / photo.relative_to(source)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        shutil.copy2(photo, dest)

names = [f"coco_search18_fixations_TP_{split}_split1.json"
         for split in ("train", "validation")]
if any(not (data / name).exists() for name in names):
    archive = Path("/content/coco_search18_TP.zip")
    urlretrieve("https://saliency.tuebingen.ai/data/coco_search18_TP.zip", archive)
    with ZipFile(archive) as z:
        for name in names:
            if not (data / name).exists():
                member = next(p for p in z.namelist() if Path(p).name == name)
                (data / name).write_bytes(z.read(member))

assert {p.name for p in data.glob("*.json")} == set(names), "Check the JSON files"
assert len(list(images.glob("*/*.jpg"))) == 180, "Check COMMON_DATASET"
print("Ready: 180 image–target pairs and 2 annotation files")
```

If the archive download fails, use the [COCO-Search18 dataset page](https://saliency.tuebingen.ai/datasets/COCO-Search18/) to obtain the target-present annotations and follow the table above.

</details>

### For Grad-CAM and Grad-ECLIP

Skip Drive setup. The [Grad-ECLIP procedure](#grad-cam-and-grad-eclip) uses temporary storage under `/content` and downloads its own inputs.

## Dataset and baselines

1. **Sections 0–1 · Load the data.** Run the imports, mount Drive and run both path cells. Section 1 searches `MyDrive` recursively and **overrides the paths in section 0**. Check the printed `Images`, `Fixations` and `Résultats CSV` paths. If several copies exist, the search uses the first match. In that case, set `DOSSIER_PROJET`, `DOSSIER_IMAGES`, `JSON_FIXATIONS` and `CSV_RESULTATS` explicitly at the end of the path cell in your copy. Keep the training JSON first.
2. **Check the counts.** Expect 180 pairs, 138 with annotations and 42 without. The 138 retained pairs should each have 10 observers. Check the native image size of 1680 × 1050 pixels before continuing.
3. **Sections 2–3 · Build the human maps.** Run the fixation functions and inspect the example. Section 2bis optionally writes `heatmaps_png/` and `heatmaps.json`. Run the metric tests in section 3 and look for `Tests des métriques : OK`.
4. **Section 4 · Load the baselines.** Run every cell in order. These define the uniform, center and category priors, two Spectral Residual implementations, UNISAL and the leave-one-observer-out human reference. If the OpenCV cell installs `opencv-contrib-python` and asks for a restart, restart the session and rerun from section 0. The UNISAL cell downloads the pretrained model repository and installs `tensorboardX`.
5. **Sections 5–6 · Evaluate and inspect.** Run the evaluation loop, then the summary, category table and example gallery. The notebook saves `resultats_baselines_max.csv` in the parent directory of `COMMON_DATASET`. A complete run has 966 rows, one per pair and method including the human reference.
6. **Section 7 · Optional fixation-order analysis.** Set `IMAGE_CHOISIE = ("bottle", "000000001455.jpg")` or leave `None` for the earlier example. Run the remaining cells to inspect progressively shorter scanpaths and save an MP4 or GIF under `videos_ordre_fixations/`.

**Resuming a run.** Section 5 skips existing image–method entries. To recompute scores after changing the smoothing, duration weighting or first-fixation setting, choose a new `CSV_RESULTATS` filename before running section 5.

## CLIPSeg

Run this notebook **section by section**. It contains independent demos, visual comparisons and scoring cells. The batch experiments use the pretrained `CIDAS/clipseg-rd64-refined` checkpoint.

1. Run the installation cell. For batch runs, also run the Drive mount and repository setup cells. The latter installs OpenAI CLIP and clones CLIPSeg. The batch cells load their checkpoint through Hugging Face Transformers.
2. For a quick single-image test, run the **second** example under `Etapes du projet avec une image de test`, the one defining `clipseg_multiresolution`. It downloads an example image and displays the response to the prompt `eyes`. Skip the first example on a fresh runtime because it displays `prediction` before assigning it. The third example compares temperatures.
3. For the shared dataset, run the following cells in order. Each reads `MyDrive/COMMON_DATASET/` and uses the category folder as the prompt.

| Cell heading or identifier | Generated folder in `MyDrive/` | Expected maps |
| --- | --- | ---: |
| `RAW MODULABLE` with `DATA UTILISABLE POUR METRIQUES` | `common_results_raw_Vmetric/` | 180 |
| `MULTI RESOLUTION MODULAIRE` with `DATA UTILISABLE POUR METRIQUES` | `common_results_multires_V2/` | 180 |
| `AVEC TEMPERATURE MODULABLE` | `common_results_temperature/` | 720 across four temperatures |

Each folder contains grayscale maps in `heatmaps_bw/` for scoring and overlays in `preview/` for inspection. The two additional visual comparison cells write `common_results_raw/` and `common_results_multires/`. You can skip them when computing metrics.

<details>
<summary>Optional — run the first single-image demo in a fresh session</summary>

In your Colab copy, place this line immediately after `mask = torch.sigmoid(outputs.logits)[0]` in the first example. It resizes that example’s own mask for the overlay.

```python
prediction = Image.fromarray(mask.cpu().numpy()).resize(image.size, Image.BILINEAR)
```

</details>

### Score the maps and generate the plot

1. Run **PRISE EN COMPTE DU TEMPS DE FIXATION** for the duration-weighted analysis. With the two split-1 files, expect 138 rows each for Raw and Multi-resolution. The preceding `Metriques Clean` cell is a separate historical evaluation. It matches by image ID alone and writes `MyDrive/cocosearch18/resultats_evaluation_3_methodes.csv`. It is not required for the plot.
2. Copy `MyDrive/resultats_evaluation_3_methodes°V2.csv` into `MyDrive/results_metriques/`. Preserve the `°` character. The scoring and plotting cells use different directories.
3. Run **PLOT pour analyse**. Check for `MyDrive/results_metriques/plots_6_metriques_std.png`. To redraw the plot without inference, place the [saved V2 CSV](clipseg/results_metriques/resultats_evaluation_3_methodes%C2%B0V2.csv) in that folder and run only the plotting cell after mounting Drive.

**Temperature results.** The temperature cell generates files such as `000000001455_T0.5.png`. The weighted scoring cell looks for the full stem in annotations keyed by `000000001455`. Consequently, the saved V2 CSV contains only Raw and Multi-resolution. The plot also covers only those two variants.

<details>
<summary>Optional — score one temperature in a personal Colab copy</summary>

In the duration-weighted cell, insert the following immediately after `stem = os.path.splitext(filename_raw)[0]` inside the heatmap loop, at the same indentation as that assignment.

```python
if methode_nom == "clipseg_temperature":
    stem, _, temperature = stem.rpartition("_T")
    if temperature != "0.5":
        continue
```

Set `output_csv_path` to a separate file such as `/content/drive/MyDrive/scores_T0.5.csv` before running the cell. Select one of `1.0`, `0.8`, `0.5` or `0.2` per run and give each file a distinct name. This keeps temperatures separate when the cell averages by method.

</details>

## Grad-CAM and Grad-ECLIP

1. **Section 0 · Prepare Colab.** Start a fresh session. Run the package installation and configuration cells. Keep `DATA_ROOT = Path("/content")` and `MODEL_NAME = "ViT-B/16"`. The notebook uses the OpenAI `clip` package.
2. **Section 1 · Choose an image source.** For automatic setup, leave `SKIP_DOWNLOADS = False` and run both cells. The notebook checks existing inputs before fetching the full image archive and the separate fixation archive. To avoid the full image download, use the smaller option below **before** running section 1.
3. **Section 2 · Validate the inputs.** Check for 180 image–target pairs, 179 unique photos and 42 pairs without annotations. The two split-1 files should yield 123 training and 15 validation pairs with fixations.
4. **Section 3 · Load CLIP.** Run the model and attribution cells. Wait for the weights to load before using the selector.
5. **Sections 4–5 · Test one image.** Enter `1455` in **ID COCO**, choose `bottle` under **Tâche officielle**, leave **Prompt libre** empty and click **Charger la sélection**. Run section 5 to display both maps. After changing the selection, click the button and rerun section 5. The notebook saves raw arrays, a preview and metadata under `/content/grad_eclip_results/`.
6. **Section 9 · Run the full comparison.** The notebook jumps directly from section 5 to section 9. Run the report definitions, then `REPORT_DF, REPORT_FOLDER = run_attention_report()`. The batch uses all 180 pairs and their official targets regardless of the interactive selection.
7. **Download the results.** Run the final `files.download(...)` cell before closing the session. Extract the ZIP and open `rapport.html` alongside `planches/`. Check `cartes/`, `protocole.json` and `metriques_par_image.csv`. A complete run has 360 model rows, including rows with missing scores. Check `erreurs.csv` if present.

<details>
<summary>Smaller download or recovery if the image server is unavailable</summary>

In a fresh runtime, run this extra cell after section 0. It retrieves the repository subset and places the category folders where the notebook expects them.

```python
from subprocess import run
from pathlib import Path
import shutil

repo = Path("/content/isia-inputs")
if not (repo / ".git").exists():
    run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
         "https://github.com/codes-de-master/AI_case_studies-ISIA.git",
         str(repo)], check=True)
run(["git", "-C", str(repo), "sparse-checkout", "set",
     "gradECLIP/common-dataset"], check=True)
shutil.copytree(repo / "gradECLIP/common-dataset", COMMON_DATASET_DIR)
```

If `/content/common-dataset/` already exists, check its contents before copying. Skip the copy if all 180 pairs are already there. The expected layout is `/content/common-dataset/bottle/000000001455.jpg`. Leave `SKIP_DOWNLOADS = False` so the notebook can still fetch missing fixations. If that download fails, upload `coco_search18_TP.zip` to `/content/` and rerun sections 1–2. For the full target-present image set, look for `COCOSearch18-images-TP.zip` on the [COCO-Search18 project page](https://sites.google.com/view/cocosearch/home).

</details>

## Reading the saved results

| Question | File |
| --- | --- |
| Which pairs have human annotations? | [Export index](gradECLIP/output/index_exports.csv) |
| How do Raw and Multi-resolution CLIPSeg compare? | [Six-panel plot](clipseg/results_metriques/plots_6_metriques_std.png) |
| How do Grad-CAM and Grad-ECLIP compare? | [Global summary with reference maps](gradECLIP/output/synthese_globale.csv) · [Paired differences and 95% intervals](gradECLIP/output/comparaison_appariee_IC95.csv) |
| How were the archived scores calculated? | [Evaluation protocol](gradECLIP/output/protocole.json) · [Export notes](gradECLIP/output/README.txt) |

Higher CC and NSS indicate better agreement with human attention. Lower KLD indicates a closer match between distributions. Missing annotations are excluded from averages.

**Compare scores within the same protocol.** The baseline notebook smooths human maps at about 31 pixels on the original images. CLIPSeg V2 uses 5 pixels and weights NSS by fixation duration. The Grad-ECLIP notebook uses the equivalent of 40 native pixels on a 512 × 320 grid and reports `NSS` and `NSS_duration` separately. Its batch report covers Grad-CAM and Grad-ECLIP. The archived three-method gallery and additional analyses in `gradECLIP/output/` are separate exports that the batch cell does not regenerate.
