"""Generate the single S6E12 notebook for CatBoost on Colab GPU."""

import base64
import io
from zipfile import ZIP_DEFLATED, ZipFile

from experiment import ROOT, file_hash, write_json
from gentf_notebooks import code


NOTEBOOK = ROOT / "notebooks/colab/catboost_large_seed42_gpu_folds_1_to_4.ipynb"
SOURCE = ("catboost_gpu.py", "experiment.py", "tabular_members.py")
FOLD_PATH = "folds/stratified5_seed42.csv"


def build():
    embedded = io.BytesIO()
    with ZipFile(embedded, "w", ZIP_DEFLATED) as archive:
        for name in SOURCE:
            archive.writestr(f"src/{name}", (ROOT / "src" / name).read_bytes())
    package = base64.b64encode(embedded.getvalue()).decode()
    hashes = {f"data/{name}": file_hash(ROOT / "data" / name)
              for name in ("train.csv", "test.csv", "sample_submission.csv")}
    hashes[FOLD_PATH] = file_hash(ROOT / "artifacts" / FOLD_PATH)
    introduction = """# S6E12 · Büyük CatBoost · Colab GPU

Colab’da GPU çalışma zamanı seç ve **Tümünü çalıştır**. Mümkünse L4 kullan. Notebook, Drive’daki mevcut GenTF girdi ZIP’ini kullanır.

- **Süre ölçümü.** İlk hücreler 300 ağaçlık GPU denemesiyle bir iç kat ve bir dış kat için süre tahmini verir. `MODE = "timing"` yalnız süreyi ölçer. `MODE = "all"` ölçümün ardından eğitime geçer.
- **CPU ile aynı satırlarda kıyas.** GPU, Mac’teki ilk dış katı (kat 0) aynı **5.000** turla yeniden puanlar. Çıktı `matched_fold0` adıyla saklanır. Mac çıktısı yerelde hazırsa içe aktarma AUC farkını ve sıra korelasyonunu hesaplar.
- **Kalan dört dış kat.** Kat 1–4 sırayla çalışır. Her kat için 5 iç bölünmede 5.000, 7.500 ve 10.000 tur ölçülür. Dış doğrulama etiketleri AUC hesabında kullanılır. Tur seçimi iç katlarda yapılır.
- **Kesintiden devam.** CatBoost yaklaşık her 60 saniyede bir Drive’a checkpoint yazar. Aynı GPU türü, paket sürümleri ve `RUN_NAME` ile notebook’u yeniden çalıştır. Tamamlanmış katlar kontrol edilir ve atlanır. GPU belleği yetmezse `MAX_CTR_COMPLEXITY = 2` ve yeni bir `RUN_NAME` ile yeniden ölç.
- **Dosyaları al.** Her kat biter bitmez `CatBoost GPU/<RUN_NAME>/exports/` altında ZIP oluşur. Dört kat da bittiğinde aynı yerde `catboost_large_gpu_seed42_colab.zip` bulunur. ZIP’i açmadan yerelde `artifacts/runs/colab_inbox/` klasörüne koy.

CPU ve GPU CatBoost ayrı eğitim yolları kullanır. [CatBoost belgeleri](https://catboost.ai/docs/en/concepts/faq#what-are-the-differences-between-training-on-cpu-and-gpu)
"""
    config = """MODE = "all"  # "timing" yalnız hız ölçümü yapar
FOLDS_TO_RUN = (1, 2, 3, 4)
RUN_MATCHED_FOLD0 = True
RUN_NAME = "seed42_ctr4_border254"
MAX_CTR_COMPLEXITY = 4
BORDER_COUNT = 254
"""
    setup = '''import base64
import hashlib
import io
import os
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZipFile

from google.colab import drive

if MODE not in ("all", "timing") or not re.fullmatch(r"[A-Za-z0-9_-]+", RUN_NAME):
    raise ValueError("MODE veya RUN_NAME geçersiz")
if not FOLDS_TO_RUN or len(set(FOLDS_TO_RUN)) != len(FOLDS_TO_RUN) or set(FOLDS_TO_RUN) - {1, 2, 3, 4}:
    raise ValueError("FOLDS_TO_RUN yalnızca 1–4 arasındaki farklı katları içerebilir")
subprocess.run(["nvidia-smi", "-L"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "catboost==1.2.10"], check=True)
drive.mount("/content/drive")

project = Path("/content/drive/MyDrive/S6E12 GenTF Colab")
input_zip = project / "Semi-supervised/s6e12-gentf-pilot-inputs.zip"
run_root = project / "CatBoost GPU" / RUN_NAME
exports = run_root / "exports"
work = Path("/content/s6e12-catboost-gpu")
work.mkdir(parents=True, exist_ok=True)
run_root.mkdir(parents=True, exist_ok=True)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


if not input_zip.is_file():
    raise FileNotFoundError(f"Mevcut GenTF girdi ZIP’ini buraya koy: {input_zip}")
with ZipFile(input_zip) as archive:
    for name, expected in INPUT_SHA256.items():
        path = work / name
        if not path.is_file() or digest(path) != expected:
            if archive.namelist().count(name) != 1:
                raise ValueError(f"Girdi ZIP’inde geçersiz kat veya veri dosyası: {name}")
            archive.extract(name, work)
        if digest(path) != expected:
            raise ValueError(f"Veri veya kat dosyası hash’i eşleşmedi: {name}")
with ZipFile(io.BytesIO(base64.b64decode(SOURCE_ZIP))) as archive:
    archive.extractall(work)
sys.path.insert(0, str(work / "src"))
'''
    runner = '''from catboost_gpu import export_name, publish_zip


def run_stage(kind, fold):
    command = [sys.executable, "-u", str(work / "src/catboost_gpu.py"),
               "--data-dir", str(work / "data"), "--folds", str(work / FOLD_PATH),
               "train", "--kind", kind, "--fold", str(fold), "--run-dir", str(run_root / "runs"),
               "--export-dir", str(exports), "--max-ctr-complexity", str(MAX_CTR_COMPLEXITY),
               "--border-count", str(BORDER_COUNT)]
    log_path = run_root / f"{kind}_fold{fold}.log"
    with log_path.open("a", buffering=1) as log:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}) as process:
            for line in process.stdout:
                log.write(line)
                print(line, end="", flush=True)
            if process.wait():
                raise RuntimeError(f"Kat {fold} durdu. Drive günlüğü: {log_path}")


run_stage("probe", FOLDS_TO_RUN[0])
'''
    finish = '''if MODE == "all":
    if RUN_MATCHED_FOLD0:
        run_stage("matched", 0)
    for fold in FOLDS_TO_RUN:
        run_stage("fold", fold)

    names = [export_name(fold, "fold") for fold in range(1, 5)]
    if all((exports / name).is_file() for name in names):
        matched = export_name(0, "matched")
        if (exports / matched).is_file():
            names.append(matched)
        bundled = publish_zip(exports / "catboost_large_gpu_seed42_colab.zip", {name: exports / name for name in names})
        print(f"Dört kat tamamlandı. İndirilecek ZIP: {bundled}")
    else:
        print(f"Tamamlanan kat ZIP’leri: {exports}")
'''
    cells = [dict(cell_type="markdown", metadata={}, source=introduction.splitlines(keepends=True)), code(config),
             code(f"INPUT_SHA256 = {hashes!r}\nFOLD_PATH = {FOLD_PATH!r}\nSOURCE_ZIP = {package!r}\n\n" + setup),
             code(runner), code(finish)]
    return dict(cells=cells, metadata=dict(accelerator="GPU", kernelspec=dict(display_name="Python 3",
                language="python", name="python3"), language_info=dict(name="python"),
                colab=dict(gpuType="L4", provenance=[])), nbformat=4, nbformat_minor=4)


if __name__ == "__main__":
    notebook = build()
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"{NOTEBOOK.name}:{index}", "exec")
    write_json(NOTEBOOK, notebook)
    print(NOTEBOOK)
