"""Summarize new public Kaggle ideas without running community code."""

import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
from datetime import datetime
from html import unescape
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
COMPETITION = "playground-series-s6e12"
KAGGLE = "https://www.kaggle.com"
LIMIT_SEEN = 500
LIMIT_FINDINGS = 24
LIMIT_DETAILS = 6
REPORT_LIMIT_PER_SOURCE = 6
LIMIT_CODE_PULLS = 3
MAX_CODE_FILE_BYTES = 2_000_000
MAX_CODE_TEXT = 200_000

METHODS = (
    (
        r"\bglm(?:boost)?\b|init[_ -]score|linear prior|spline",
        "GLM başlangıç skoru ve sığ ağaçları kat içinde ayrı ayrı ölç",
    ),
    (
        r"pair\s+(?:te|encod\w*)|feature pairs?|per[- ]value|target encod\w*",
        "Tek değer ve seçili çift kodlamalarını aynı katlarda ayrı ayrı ölç",
    ),
    (
        r"realmlp|tabpfn|tabm|field[- ]token|transformer|\b(?:mlp|nn|nns)\b",
        "Sinir ağı ailesinin katkısını bağımsız OOF ile ölç",
    ),
    (
        r"original data|external data|synthetic data|generator fingerprints?|gen[t]f",
        "Kaynak veri eşleşmelerini ve dış veri özelliğinin katkısını ölç",
    ),
    (
        r"\bnested\b|\boof\b|leakage|stacking|public (?:gain|split)|leaderboard.*noise",
        "Kat uyumunu ve model seçiminde hedef sızıntısını kontrol et",
    ),
    (
        r"catboost|lightgbm|xgboost|\b(?:lgbm|gbdt)\b|shallow trees?",
        "Ağaç ayarını sabit katlarda referansla karşılaştır",
    ),
    (
        r"ablation|test your feature|what worked|where blending helps|blend anatomy",
        "Raporlanan ablation veya karışımı aynı katlarda tek değişkenle sınayarak ölç",
    ),
)
CODE_MARKERS = (
    (r"\binit_score\b|\bbase_margin\b", "başlangıç skoru"),
    (r"\bTargetEncoder\b|target_encod\w*|\b(?:cross_fitted_rates|target_rates)\b", "hedef kodlama"),
    (r"\bStratifiedKFold\b", "stratified katlar"),
    (r"\bCatBoostClassifier\b", "CatBoost"),
    (r"\b(?:LGBMClassifier|(?:lgb|lightgbm)\.train)\b", "LightGBM"),
    (r"\b(?:XGBClassifier|xgb\.train)\b", "XGBoost"),
    (r"\bRealMLP\w*\b", "RealMLP"),
    (r"\bTabM\w*\b", "TabM"),
    (r"\bTabPFN\w*\b", "TabPFN"),
)
CODE_SETTING = re.compile(
    r"\b(num_leaves|max_depth|depth|min_child_samples|min_data_in_leaf|"
    r"learning_rate|n_estimators|iterations|num_boost_round|n_splits)"
    r"""['"]?\s*[:=]\s*(-?\d{1,7}(?:\.\d{1,10})?(?:[eE][+-]?\d{1,2})?)(?=[\s,;)\]}])"""
)


class KaggleReadError(Exception):
    pass


def kaggle_command(executable, *arguments):
    try:
        result = subprocess.run(
            [executable, *arguments],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=25,
        )
    except (OSError, subprocess.TimeoutExpired, UnicodeError) as error:
        raise KaggleReadError(type(error).__name__) from error

    if result.returncode:
        # Avoid logging CLI output, which can contain local configuration details.
        message = result.stderr.lower() + result.stdout.lower()
        reason = f"CLI çıkış kodu {result.returncode}"
        if re.search(r"\b(?:401|403)\b", message):
            reason = "kimlik doğrulama hatası"
        raise KaggleReadError(reason)

    return result.stdout


def kaggle_json(executable, *arguments):
    stdout = kaggle_command(executable, *arguments, "--format", "json")
    # Some CLI releases print version warnings to stdout before the JSON.
    output = re.sub(r"\A(?:Warning:[^\r\n]*\r?\n)+", "", stdout).lstrip()
    try:
        payload, end = json.JSONDecoder().raw_decode(output)
    except ValueError as error:
        raise KaggleReadError("CLI JSON yanıtı okunamadı") from error
    token = re.search(r"^Next Page Token = (\S+)\s*$", output[end:], re.M)
    return payload, token[1] if token else None


def list_items(executable, source):
    if source == "discussion":
        queries = [
            ("competitions", "topics", "list", COMPETITION, "--sort-by", sort)
            for sort in ("new", "recent")
        ]
        max_pages = (2, 1)
        key = "id"
    else:
        queries = [
            ("kernels", "list", "--competition", COMPETITION, "--sort-by", sort, "--page-size", "30")
            for sort in ("dateCreated", "dateRun")
        ]
        max_pages = (1, 1)
        key = "ref"

    items, errors = {}, []
    successful_queries = 0
    for query, pages in zip(queries, max_pages):
        arguments = query
        for _ in range(pages):
            try:
                payload, token = kaggle_json(executable, *arguments)
                if not isinstance(payload, list):
                    raise KaggleReadError("beklenmeyen liste yanıtı")
            except KaggleReadError as error:
                errors.append(str(error))
                break
            successful_queries += 1
            for item in payload:
                if isinstance(item, dict) and item.get(key) and isinstance(item.get("title"), str):
                    items.setdefault(str(item[key]), item)
            if not token:
                break
            arguments = (*query, "--page-token", token)
    return items, errors, successful_queries > 0


def method_indices(value):
    return [index for index, (pattern, _) in enumerate(METHODS) if re.search(pattern, value, re.I)]


def comment_methods(executable, ref):
    discussion, _ = kaggle_json(executable, "competitions", "topics", "show", COMPETITION, ref)
    if not isinstance(discussion, dict) or not isinstance(discussion.get("comments"), list):
        raise KaggleReadError("beklenmeyen yorum yanıtı")
    text = " ".join(
        re.sub(r"<[^>]*>", " ", unescape(str(comment.get("content", ""))))
        for comment in discussion["comments"]
        if isinstance(comment, dict)
    )
    return method_indices(text)


def code_text(path):
    with path.open("rb") as stream:
        content = stream.read(MAX_CODE_FILE_BYTES + 1)
    if len(content) > MAX_CODE_FILE_BYTES:
        raise KaggleReadError("kod dosyası boyut sınırını aşıyor")
    if path.suffix == ".py":
        return content.decode("utf-8")[:MAX_CODE_TEXT]

    notebook = json.loads(content)
    cells = notebook.get("cells") if isinstance(notebook, dict) else None
    if not isinstance(cells, list):
        raise KaggleReadError("notebook kaynak hücreleri okunamadı")
    chunks = []
    for cell in cells:
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        if isinstance(source, list):
            source = "".join(line for line in source if isinstance(line, str))
        if isinstance(source, str):
            chunks.append(source)
    return "\n".join(chunks)[:MAX_CODE_TEXT]


def code_evidence(executable, ref):
    if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", ref):
        raise KaggleReadError("geçersiz notebook kimliği")
    with TemporaryDirectory(prefix="s6e12-kaggle-code-") as directory:
        kaggle_command(executable, "kernels", "pull", ref, "-p", directory)
        sources = [
            path for path in Path(directory).iterdir()
            if path.suffix in {".ipynb", ".py"} and path.is_file() and not path.is_symlink()
        ]
        if len(sources) != 1:
            raise KaggleReadError("tek bir notebook veya Python kaynağı bulunamadı")
        try:
            source = code_text(sources[0])
        except (OSError, ValueError) as error:
            raise KaggleReadError("kod kaynağı okunamadı") from error

    markers = [name for pattern, name in CODE_MARKERS if re.search(pattern, source, re.I)][:4]
    settings = list(dict.fromkeys(CODE_SETTING.findall(source)))[:5]
    return [*markers, *(f"`{name}={value}`" for name, value in settings)]


def inspect_code(executable, items, current, changed, previous):
    candidates = {**current, **changed}
    previous_code = {key: finding for key, finding in previous.items() if key.startswith("code:")}
    if not any("source_evidence" in finding for finding in previous_code.values()):
        for key, finding in previous_code.items():
            if key.removeprefix("code:") in items:
                candidates.setdefault(key, finding)

    failures = 0
    for key, finding in list(candidates.items())[:LIMIT_CODE_PULLS]:
        try:
            evidence = code_evidence(executable, key.removeprefix("code:"))
        except KaggleReadError:
            failures += 1
            finding.setdefault("source_evidence", None)
            continue
        old_evidence = finding.get("source_evidence")
        finding["source_evidence"] = evidence
        if evidence and set(evidence) != set(old_evidence or []):
            current[key] = finding
    return failures


def clean_title(value):
    return " ".join(re.sub(r"[\[\]<>\x00-\x1f]", " ", value).split())[:180]


def get_updates(executable, source, items, seen, previous):
    candidates = []
    for ref, item in items.items():
        valid_ref = r"[0-9]+" if source == "discussion" else r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+"
        if not re.fullmatch(valid_ref, ref):
            continue
        title = clean_title(item["title"])
        revision = item.get("commentCount") if source == "discussion" else item.get("lastRunTime")
        key = f"{source}:{ref}"
        version = [title, revision]
        older = seen.pop(key, None)
        seen[key] = version
        methods = method_indices(title)
        if methods and older != version:
            candidates.append((key, ref, title, methods, older))

    candidates.sort(key=lambda item: min(item[3]))
    updates, changed = {}, {}
    errors = 0
    for index, (key, ref, title, methods, older) in enumerate(candidates):
        old_finding = previous.get(key, {})
        if source == "code" and older and older[0] == title:
            if older[1] and old_finding:
                changed[key] = old_finding
            continue
        if source == "discussion" and index < LIMIT_DETAILS:
            try:
                related = comment_methods(executable, ref)
            except KaggleReadError:
                errors += 1
                seen.pop(key)
                if old_finding:
                    continue
            else:
                methods = list(dict.fromkeys(methods + related))
        elif old_finding.get("title") == title:
            continue

        suggestions = [METHODS[method][1] for method in methods[:2]]
        if old_finding.get("title") == title and old_finding.get("suggestions") == suggestions:
            continue
        url = (
            f"{KAGGLE}/competitions/{COMPETITION}/discussion/{ref}"
            if source == "discussion"
            else f"{KAGGLE}/code/{ref}"
        )
        updates[key] = {"title": title, "url": url, "suggestions": suggestions}
    return updates, changed, errors


def load_state(path):
    if not path.exists():
        return {}, {}
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        return dict(state["seen"]), dict(state["findings"])
    except (KeyError, TypeError, ValueError) as error:
        raise SystemExit(f"Takip durumu okunamadı. {path}") from error


def write_atomic(path, content):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temporary:
        name = temporary.name
        try:
            temporary.write(content)
            temporary.close()
            os.replace(name, path)
        finally:
            Path(name).unlink(missing_ok=True)


def render_report(findings, updates, status, detail_errors):
    now = datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%d.%m.%Y %H:%M")
    lines = [
        "# Kaggle S6E12 takip özeti",
        "",
        f"Son kontrol {now} (Türkiye saati).",
        "",
        *status,
    ]
    if detail_errors:
        lines.append(f"{detail_errors} Discussion yorum isteği tamamlanamadı.")
    lines.extend(("", "## Son taramadaki deney fikirleri", ""))
    if not updates:
        lines.append("Yeni deney fikri çıkmadı.")
        if findings:
            lines.extend(("", "## Önceki taramalardan", ""))
    shown = updates or findings
    for source in ("discussion", "code"):
        rows = [finding for key, finding in shown.items() if key.startswith(f"{source}:")]
        code_details = [finding for finding in rows if finding.get("source_evidence")]
        distinct = {finding["suggestions"][0]: finding for finding in code_details}
        for finding in rows:
            distinct.setdefault(finding["suggestions"][0], finding)
        prioritized = code_details + [finding for finding in distinct.values() if finding not in code_details]
        prioritized.extend(finding for finding in rows if finding not in prioritized)
        for finding in prioritized[:REPORT_LIMIT_PER_SOURCE]:
            suggestion = ". ".join(finding["suggestions"]) + "."
            if source == "code":
                evidence = finding.get("source_evidence")
                if evidence:
                    suggestion += f" Kodda görülen yöntem ve ayarlar ({', '.join(evidence)})."
                elif evidence == []:
                    suggestion += " Kod okundu. Deney fikri başlıktan çıkarıldı."
                else:
                    suggestion += " Deney fikri başlıktan çıkarıldı."
            lines.append(f"- {suggestion} [{finding['title']}]({finding['url']})")
        if len(rows) > REPORT_LIMIT_PER_SOURCE:
            label = "Discussion" if source == "discussion" else "Code"
            lines.append(f"- {label} için {len(rows) - REPORT_LIMIT_PER_SOURCE} ek aday işaretlendi.")
    return "\n".join(lines) + "\n"


def scan(executable, output):
    state_path = output / "state.json"
    seen, findings = load_state(state_path)
    status, updates = [], {}
    failures = detail_errors = 0
    for source, label in (("discussion", "Discussion"), ("code", "Code")):
        items, errors, success = list_items(executable, source)
        failures += not success
        if errors:
            reason = ", ".join(dict.fromkeys(errors))
            availability = "kısmen tarandı" if success else "erişilemedi"
            status.append(f"- {label} {availability} ({reason}).")
        else:
            status.append(f"- {label} tarandı, {len(items)} kayıt incelendi.")
        current, changed, failed_details = get_updates(executable, source, items, seen, findings)
        if source == "code" and success:
            failed_pulls = inspect_code(executable, items, current, changed, findings)
            if failed_pulls:
                status.append(f"- {failed_pulls} Code kaynağı okunamadı. Başlık bilgisi kullanıldı.")
        updates.update(current)
        detail_errors += failed_details

    all_findings = {**updates, **{key: item for key, item in findings.items() if key not in updates}}
    findings = {}
    for source in ("discussion", "code"):
        items = [(key, item) for key, item in all_findings.items() if key.startswith(f"{source}:")]
        findings.update(items[:LIMIT_FINDINGS // 2])
    state = {"seen": list(seen.items())[-LIMIT_SEEN:], "findings": list(findings.items())}
    if failures < 2:
        write_atomic(state_path, json.dumps(state, ensure_ascii=False, indent=2) + "\n")
    write_atomic(output / "latest.md", render_report(findings, updates, status, detail_errors))
    print(f"Kaggle taramasında {len(updates)} yeni fikir ve {failures} erişilemeyen kaynak.")
    return int(failures == 2)


def deadline(value):
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("ISO tarih ve saat bekleniyor") from error
    if parsed.utcoffset() is None:
        raise argparse.ArgumentTypeError("son tarihte UTC ofseti gerekiyor")
    return parsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kaggle", default="kaggle", help="Kaggle CLI command or executable path")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "logs" / "kaggle_watch")
    parser.add_argument("--until", type=deadline, help="Stop scanning at this ISO 8601 timestamp")
    args = parser.parse_args()
    if args.until and datetime.now(args.until.tzinfo) >= args.until:
        return 0
    executable = shutil.which(os.path.expanduser(args.kaggle))
    if not executable:
        parser.error("Kaggle CLI bulunamadı. --kaggle ile çalıştırılabilir dosyayı belirtin.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0
        return scan(executable, args.output_dir)


if __name__ == "__main__":
    raise SystemExit(main())
