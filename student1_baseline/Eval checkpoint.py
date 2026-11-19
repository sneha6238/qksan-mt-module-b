"""Score an existing best.pt on the test set WITHOUT retraining.

Usage:
  python eval_checkpoint.py --data <data_dir> --ckpt <results_dir>/best.pt --out <results_dir>
Writes results.json and test_translations.tsv into --out.
"""
import argparse, json, os, torch, torch.nn as nn
from preprocessing import read_split
from tokenizer import Tokenizer
from dataset import make_loader
from transformer_baseline import TransformerMT, count_params
from train_baseline import eval_loss
import evaluate as ev

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--batch_size", type=int, default=64)
ap.add_argument("--comet", action="store_true")
a = ap.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(a.ckpt, map_location=device)
cfg = ck["args"]
tok = Tokenizer(f"{a.data}/spm_joint.model")
model = TransformerMT(tok.vocab_size, cfg["d_model"], cfg["heads"], cfg["layers"],
                      cfg["d_ff"], cfg["dropout"]).to(device)
model.load_state_dict(ck["model"])
print("params:", count_params(model), "| device:", device)

val = read_split(f"{a.data}/validation", "validation")
test = read_split(f"{a.data}/test", "test")
vloss = eval_loss(model, make_loader(val, tok, a.batch_size, cfg["max_len"]),
                  nn.CrossEntropyLoss(ignore_index=0), device)

srcs, refs = [e for e, _ in test], [h for _, h in test]
hyps, sec = ev.translate(model, tok, srcs, device, a.batch_size, cfg["max_len"])
res = {"bleu": ev.bleu_score(hyps, refs), "chrf": ev.chrf_score(hyps, refs),
       "best_val_loss": vloss, "inference_sec_per_sentence": sec,
       "params": count_params(model), "config": cfg,
       "note": "scored from best.pt without retraining; training history not included"}
if a.comet:
    res["comet"] = ev.comet_score(srcs, hyps, refs)
os.makedirs(a.out, exist_ok=True)
json.dump(res, open(f"{a.out}/results.json", "w"), indent=2, ensure_ascii=False)
with open(f"{a.out}/test_translations.tsv", "w", encoding="utf-8") as f:
    for s, h, r in zip(srcs, hyps, refs):
        f.write(f"{s}\t{h}\t{r}\n")
print({k: v for k, v in res.items() if k not in ("config", "note")})
