"""Check cached releases, then rebuild and verify the six provenance claims offline."""
import argparse
import hashlib
import json
import platform
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from . import _raw_checks as checks
from .inputs import MANIFEST, validate

TABLES = ("rb.csv", "panel_cohort.csv", "panel_exclusions.csv", "displayed_runs.csv", "vl.csv")
EXIT_CODES = {"PASS": 0, "REVIEW": 2, "FAIL": 1}


def preflight(raw: Path) -> bool:
    """List all missing or changed releases without replacing anything."""
    specs = json.loads(MANIFEST.read_text(encoding="utf-8"))
    pins = sorted((s["filename"], s["sha256"]) for s in specs)
    checks.require(checks.digest(pins) == checks.PIN_SET, "Unexpected input manifest")
    ok = True
    for spec in specs:
        path = raw / spec["filename"]
        if not path.is_file():
            state = "MISSING"
        else:
            try:
                validate(path, spec)
                state = "OK"
            except ValueError:
                state = "MISMATCH"
        print(f"{state:10} {path.name}", flush=True)
        ok = ok and state == "OK"
    return ok


def rebuild(raw: Path, data: Path) -> None:
    """Use the original preparation and voting code, without any bootstrap draws."""
    from . import analyze, consensus
    from .prepare import prepare

    prepare(raw, data)
    votes, _ = consensus.reconstruct(
        analyze.read(data / "panel_cohort.csv"), analyze.read(data / "displayed_runs.csv")
    )
    analyze.save(data / "vl.csv", votes)


def verify_tables(data: Path) -> dict:
    """Require exact agreement with all five frozen input tables for the analyses."""
    expected = json.loads(Path(__file__).with_name("expected.json").read_text(encoding="utf-8"))
    result = {}
    for name in TABLES:
        with (data / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        result[name] = {"sha256": actual, "matches": actual == expected[f"data/{name}"]}
    return result


def analyze_and_verify(work: Path) -> None:
    from . import analyze, consensus, splits
    from .verify import verify

    data, results = work / "data", work / "results"
    consensus.run(data, results)
    analyze.run(data, results)
    splits.run(data, results)
    verify(work)


def run(raw: Path, runs: Path, full: bool = False) -> int:
    runs.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="raw-", dir=runs))
    receipt = work / "raw_claims.json"
    print(f"Run directory: {work.resolve()}", flush=True)
    report = {"status": "FAIL", "analysis": "NOT_RUN", "stage": "environment",
              "python": platform.python_version(), "checks": [], "error": None}
    try:
        report["packages"] = {name: version(name) for name in ("numpy", "pyarrow")}
        report["stage"] = "reconstruction"
        print("Rebuilding text and vision votes from the verified releases ...", flush=True)
        rebuild(raw, work / "data")
        report["stage"] = "cross-check"
        print("Reading original records again and checking the six claims ...", flush=True)
        report.update(checks.audit(raw, work))
        for row in report["checks"]:
            print(f"{row['id']:20} {row['status']:7} {json.dumps(row['observed'], sort_keys=True)}")
        if report["status"] != "FAIL":
            report["stage"] = "table digests"
            report["tables"] = verify_tables(work / "data")
            changed = [k for k, v in report["tables"].items() if not v["matches"]]
            checks.require(not changed, f"Rebuilt CSV mismatch: {changed}")
            print("All five reconstructed data tables match the frozen hashes.", flush=True)
            if full:
                report.update(stage="primary analysis", analysis="FAIL")
                print("Recomputing and verifying the primary results ...", flush=True)
                analyze_and_verify(work)
                report["analysis"] = "PASS"
            report["stage"] = "finished"
    except (ImportError, PackageNotFoundError, OSError, ValueError, KeyError, IndexError,
            TypeError, RuntimeError) as exc:
        report.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
    with receipt.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    if report["error"]:
        print(f"Stopped during {report['stage']}: {report['error']}")
    print(f"Receipt: {receipt.resolve()}")
    print(f"STATUS {report['status']} | primary analysis {report['analysis']}")
    return EXIT_CODES[report["status"]]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("check", "run"))
    parser.add_argument("--inputs", type=Path, default=Path("work/inputs"))
    parser.add_argument("--runs", type=Path, default=Path("work/raw_checks"))
    parser.add_argument("--full", action="store_true", help="Also verify all 19 primary CSVs")
    args = parser.parse_args(argv)
    if args.full and args.step != "run":
        parser.error("--full requires run")
    try:
        if not preflight(args.inputs):
            print("STOP. Check the cache listing. No reconstruction ran.")
            return 1
        if args.step == "check":
            print("Seven release files verified. No claims tested yet.")
            return 0
        return run(args.inputs, args.runs, args.full)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Audit stopped: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
