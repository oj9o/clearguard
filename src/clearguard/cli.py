"""Command line: `clearguard <command>`. Run `clearguard --help` for the list."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "generated"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
ANNOTATION = ROOT / "annotation"


def cmd_generate(args):
    from .generator import generate_all

    manifest = generate_all(Path(args.out), seed=args.seed)
    print(json.dumps(manifest, indent=2))


def cmd_train(args):
    from .generator import read_csv
    from .models import tune_tfidf

    train, val = read_csv(Path(args.data) / "train.csv"), read_csv(Path(args.data) / "val.csv")
    model, scores = tune_tfidf(train, val)
    model.save(Path(args.models) / "tfidf_lr.joblib")
    print("TF-IDF + LR, validation scores per C:")
    for C, s in scores.items():
        print(f"  C={C:<5} recall {s['recall']:.3f} precision {s['precision']:.3f} f1 {s['f1']:.3f}")
    print(f"Saved {model.version} (chosen on validation F1)")
    if args.bert:
        from . import bert

        meta = bert.train(train, val, Path(args.models) / "distilbert", epochs=args.epochs, seed=args.seed)
        print(f"Saved {meta['version']} on {meta['device']}")


def cmd_evaluate(args):
    from .evaluate import evaluate

    evaluate(Path(args.data), Path(args.models), Path(args.results), Path(args.annotation))
    print((Path(args.results) / "RESULTS.md").read_text())


def cmd_sheets(args):
    from .annotation import make_sheets
    from .generator import read_csv

    paths = make_sheets(read_csv(Path(args.data) / "test.csv"), Path(args.annotation), n=args.n)
    for p in paths:
        print("Wrote", p)


def cmd_agreement(args):
    from .annotation import agreement
    from .evaluate import score_human_subset

    print(json.dumps(agreement(Path(args.annotation)), indent=2))
    from .uwb import is_real_sample, write_report

    if is_real_sample(Path(args.annotation)):
        write_report(Path(args.results), Path(args.annotation))
        print("Scores on the real exchanges were written to results/REAL.md and results/uwb_eval.json")
        return
    human = score_human_subset(Path(args.results), Path(args.annotation))
    if human:
        print("Scores against the majority label were added to results/RESULTS.md")


def cmd_check(args):
    from .service import Checker

    result, version = Checker(Path(args.models)).check(args.instruction, args.readback, args.method)
    print(json.dumps({"model_version": version, **result.to_dict()}, indent=2))


def cmd_replay(args):
    import os

    from .db import AuditStore
    from .pairing import pair_turns, read_replay
    from .service import Checker

    checker = Checker(Path(args.models))
    store = AuditStore(args.db or os.environ.get("CLEARGUARD_DB", str(ROOT / "var" / "clearguard.sqlite")))
    for p in pair_turns(read_replay(Path(args.file))):
        if p.readback_turn is None:
            print(f"turn {p.instruction_turn}: no readback found -> kept as unresolved, not checked")
            continue
        result, version = checker.check(p.instruction, p.readback, args.method)
        data = result.to_dict()
        if not p.callsign_matched:
            data["reason"] = "Pairing uncertain (call sign not matched). " + data["reason"]
        check_id = store.add_check(p.instruction, p.readback, args.method, version, data)
        print(f"turns {p.instruction_turn}->{p.readback_turn}: {data['label']:<15} #{check_id}  {data['reason']}")


def cmd_transcribe(args):
    from .service import Checker
    from .voice import Transcriber

    t = Transcriber()
    out = {"instruction": t.transcribe(Path(args.instruction_wav).read_bytes())}
    if args.readback_wav:
        out["readback"] = t.transcribe(Path(args.readback_wav).read_bytes())
        result, version = Checker(Path(args.models)).check(out["instruction"]["text"], out["readback"]["text"],
                                                           args.method)
        out["check"] = {"model_version": version, **result.to_dict()}
    print(json.dumps(out, indent=2))


def cmd_voice_eval(args):
    from .voice_eval import run

    run(Path(args.data), Path(args.models), Path(args.results), n=args.n,
        controller_voice=args.controller_voice, pilot_voice=args.pilot_voice)


def cmd_atco2_fetch(args):
    from .atco2 import fetch, load_pairs

    dest = fetch(Path(args.dest))
    print(f"Saved segments and {len(load_pairs(dest))} candidate exchanges in {dest}")


def cmd_atco2_eval(args):
    from .atco2 import evaluate

    evaluate(Path(args.dest), Path(args.models), Path(args.results), limit=args.limit)


def cmd_uwb_fetch(args):
    from .uwb import fetch, load_pairs

    dest = fetch(Path(args.dest), split=args.split)
    print(f"Saved {len(load_pairs(dest))} real controller-pilot exchanges in {dest}")


def cmd_uwb_eval(args):
    from .uwb import evaluate

    evaluate(Path(args.dest), Path(args.models), Path(args.results))


def cmd_uwb_sheets(args):
    from .uwb import make_sheets

    for p in make_sheets(Path(args.results), Path(args.out), n=args.n):
        print(p)


def cmd_uwb_demo(args):
    from .uwb import make_demo_sample

    picked = make_demo_sample(Path(args.dest), Path(args.results), Path(args.out), n=args.n)
    print(f"Copied {len(picked)} real exchanges to {args.out}")


def cmd_serve(args):
    import uvicorn

    print(f"ClearGuard is running: open http://{args.host}:{args.port} in your browser (Ctrl+C to stop)")
    uvicorn.run("clearguard.api:create_app", factory=True, host=args.host, port=args.port)


def main(argv=None):
    p = argparse.ArgumentParser(prog="clearguard", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="create the synthetic train/val/test data")
    g.add_argument("--out", default=str(DATA))
    g.add_argument("--seed", type=int, default=7102)
    g.set_defaults(func=cmd_generate)

    t = sub.add_parser("train", help="train TF-IDF + LR (and optionally DistilBERT)")
    t.add_argument("--data", default=str(DATA))
    t.add_argument("--models", default=str(MODELS))
    t.add_argument("--bert", action="store_true", help="also fine-tune DistilBERT (needs the bert extra)")
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--seed", type=int, default=7102, help="DistilBERT training seed")
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("evaluate", help="score all available methods on val and the frozen test set")
    e.add_argument("--data", default=str(DATA))
    e.add_argument("--models", default=str(MODELS))
    e.add_argument("--results", default=str(RESULTS))
    e.add_argument("--annotation", default=str(ANNOTATION))
    e.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("annotation-sheets", help="write the three blind labelling workbooks")
    s.add_argument("--data", default=str(DATA))
    s.add_argument("--annotation", default=str(ANNOTATION))
    s.add_argument("--n", type=int, default=30)
    s.set_defaults(func=cmd_sheets)

    a = sub.add_parser("agreement", help="Fleiss/Cohen kappa from the completed workbooks")
    a.add_argument("--annotation", default=str(ANNOTATION))
    a.add_argument("--results", default=str(RESULTS))
    a.set_defaults(func=cmd_agreement)

    c = sub.add_parser("check", help="check one pair from the command line")
    c.add_argument("instruction")
    c.add_argument("readback")
    c.add_argument("--method", default="rules", choices=["rules", "tfidf_lr", "distilbert_rules"])
    c.add_argument("--models", default=str(MODELS))
    c.set_defaults(func=cmd_check)

    r = sub.add_parser("replay", help="pair and check a turn-labelled replay CSV; results go to the audit trail")
    r.add_argument("file")
    r.add_argument("--method", default="rules", choices=["rules", "tfidf_lr", "distilbert_rules"])
    r.add_argument("--models", default=str(MODELS))
    r.add_argument("--db", default=None)
    r.set_defaults(func=cmd_replay)

    tr = sub.add_parser("transcribe", help="transcribe WAV files with Whisper (and check them if two are given)")
    tr.add_argument("instruction_wav")
    tr.add_argument("readback_wav", nargs="?")
    tr.add_argument("--method", default="rules", choices=["rules", "tfidf_lr", "distilbert_rules"])
    tr.add_argument("--models", default=str(MODELS))
    tr.set_defaults(func=cmd_transcribe)

    ve = sub.add_parser("voice-eval", help="speak test pairs with macOS 'say', transcribe, and score them")
    ve.add_argument("--n", type=int, default=40)
    ve.add_argument("--data", default=str(DATA))
    ve.add_argument("--models", default=str(MODELS))
    ve.add_argument("--results", default=str(RESULTS))
    ve.add_argument("--controller-voice", default=None)
    ve.add_argument("--pilot-voice", default=None)
    ve.set_defaults(func=cmd_voice_eval)

    af = sub.add_parser("atco2-fetch", help="download the free ATCO2 real-radio test hour (about 113 MB)")
    af.add_argument("--dest", default=str(ROOT / "data" / "atco2"))
    af.set_defaults(func=cmd_atco2_fetch)

    ae = sub.add_parser("atco2-eval", help="transcribe the real-radio exchanges and compare with human transcripts")
    ae.add_argument("--dest", default=str(ROOT / "data" / "atco2"))
    ae.add_argument("--models", default=str(MODELS))
    ae.add_argument("--results", default=str(RESULTS))
    ae.add_argument("--limit", type=int, default=0)
    ae.set_defaults(func=cmd_atco2_eval)

    uf = sub.add_parser("uwb-fetch", help="download real recorded ATC radio with human transcripts (UWB-ATCC)")
    uf.add_argument("--dest", default=str(ROOT / "data" / "uwb"))
    uf.add_argument("--split", default="test")
    uf.set_defaults(func=cmd_uwb_fetch)

    ue = sub.add_parser("uwb-eval", help="run every method on the real UWB-ATCC exchanges")
    ue.add_argument("--dest", default=str(ROOT / "data" / "uwb"))
    ue.add_argument("--models", default=str(ROOT / "models"))
    ue.add_argument("--results", default=str(ROOT / "results"))
    ue.set_defaults(func=cmd_uwb_eval)

    us = sub.add_parser("uwb-sheets", help="blind workbooks of real exchanges for the three annotators")
    us.add_argument("--results", default=str(ROOT / "results"))
    us.add_argument("--out", default=str(ROOT / "annotation" / "real"))
    us.add_argument("--n", type=int, default=30)
    us.set_defaults(func=cmd_uwb_sheets)

    ud = sub.add_parser("uwb-demo", help="copy a small sample of real exchanges into data/samples for the app")
    ud.add_argument("--dest", default=str(ROOT / "data" / "uwb"))
    ud.add_argument("--results", default=str(ROOT / "results"))
    ud.add_argument("--out", default=str(ROOT / "data" / "samples" / "uwb_demo"))
    ud.add_argument("--n", type=int, default=12)
    ud.set_defaults(func=cmd_uwb_demo)

    v = sub.add_parser("serve", help="start the web app")
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8000)
    v.set_defaults(func=cmd_serve)

    args = p.parse_args(argv)
    try:
        args.func(args)
    except LookupError as exc:  # a method that is not installed or trained: a message, not a traceback
        raise SystemExit(f"error: {exc}") from None


if __name__ == "__main__":
    main()
