#!/usr/bin/env python3
"""Progressive layer selection using tool-name + tool-argument token NLL."""
from __future__ import annotations
import argparse, json, math, os, sys
from collections import defaultdict
from pathlib import Path
from typing import Any
import torch
REPO_ROOT = Path(__file__).resolve().parents[3]
CAPSULE_ROOT = REPO_ROOT / "capsule"
for p in (CAPSULE_ROOT, REPO_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from configs.args import ModelArgs
from src import get_model_and_tokenizer
from src.trainer import CapsuleTrainer
from utils.data_conversion.sharegpt import ShareGPTDataCollator

def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="capsule/data/outputs/4b/config_11/checkpoint-154-export/pytorch_model.bin")
    p.add_argument("--capsule_config_path", default="capsule/configs/models/config_11_strict_selection_template.json")
    p.add_argument("--data_path", default="dataset/dataset_v1/train/train_49424.json")
    p.add_argument("--output_path", default="capsule/analysis/selection_runs/qwen3_4b_name_arg_progressive/layer_loo.json")
    p.add_argument("--max_samples", type=int, default=500)
    p.add_argument("--max_length", type=int, default=2048)
    p.add_argument("--candidate_layers", default=None)
    p.add_argument("--dtype", choices=["bf16","fp16","fp32"], default="bf16")
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--attn_impl", default="sdpa")
    p.add_argument("--mode", choices=["leave_one_in","leave_one_out"], default="leave_one_in")
    p.add_argument("--topk_layers", type=int, default=25)
    p.add_argument("--snapshot_every", type=int, default=100)
    p.add_argument("--progress_every", type=int, default=10)
    p.add_argument("--existing_token_position", default="none")
    return p.parse_args()

def load_records(path: Path):
    text=path.read_text(encoding="utf-8"); stripped=text.lstrip()
    data=json.loads(text) if stripped.startswith("[") else [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(data,list): raise ValueError(f"Expected list/jsonl from {path}")
    return [x for x in data if isinstance(x,dict)]

def parse_candidate_layers(text, num_layers):
    if not text: return list(range(num_layers))
    vals=sorted({int(x) for x in text.split(",") if x.strip()})
    bad=[x for x in vals if x<0 or x>=num_layers]
    if bad: raise ValueError(f"candidate layers out of range: {bad}")
    return vals

def set_uncompressed_layers(model, layers):
    seen=set(); objects=[model,getattr(model,"model",None)]; objects.extend(module for module in model.modules())
    for obj in objects:
        if obj is None or id(obj) in seen: continue
        seen.add(id(obj)); cfg=getattr(obj,"config",None)
        if cfg is not None:
            setattr(cfg,"capsule_position_enable_compression",True)
            setattr(cfg,"capsule_compression_layers","all")
            setattr(cfg,"capsule_compression_heads","all")
            setattr(cfg,"capsule_layerwise_uncompressed_layers",layers)
        mg=getattr(obj,"mask_generator",None)
        if mg is not None: mg.enable_compression=True

def make_collator(tokenizer, max_length, existing_token_position):
    return ShareGPTDataCollator(tokenizer=tokenizer,max_length=max_length,label_pad_token_id=-100,return_tensors="pt",print_examples=False,compress_tool_names=True,compress_arg_names=True,compress_sl_tokens=False,salient_tokens_json_path=None,salient_positions_json_path=None,salient_position_window_frac=0.0,existing_token_position=existing_token_position)

def batch_to_inputs(batch, device):
    input_ids=batch["input_ids"].to(device); attention_mask=batch.get("attention_mask"); labels=batch["labels"].to(device)
    if attention_mask is not None: attention_mask=attention_mask.to(device)
    spans=batch.get("per_tool_unmask_spans")
    if spans is not None: spans=spans.to(device)
    out={"input_ids":input_ids,"attention_mask":attention_mask,"labels":labels,"tool_boundaries":batch.get("tool_boundaries"),"per_tool_boundaries":batch.get("per_tool_boundaries"),"per_tool_unmask_spans":spans}
    for k in ("tool_boundaries","per_tool_boundaries"):
        if out[k] is not None: out[k]=out[k].to(device)
    return out

def keep_only_tool_name_arg_labels(inputs, tokenizer):
    masker=object.__new__(CapsuleTrainer)
    masker.processing_class=tokenizer
    labels=inputs["labels"]
    name_mask=masker._get_tool_name_mask(inputs["input_ids"],labels)
    arg_mask=masker._get_tool_arguments_mask(inputs["input_ids"],labels)
    keep=(name_mask | arg_mask) & (labels!=-100)
    new_labels=torch.full_like(labels,-100)
    new_labels[keep]=labels[keep]
    inputs["labels"]=new_labels
    return valid_label_count(new_labels)

def valid_label_count(labels): return int((labels!=-100).sum().detach().cpu().item())
@torch.no_grad()
def forward_loss(model, inputs):
    out=model(input_ids=inputs["input_ids"],attention_mask=inputs["attention_mask"],tool_boundaries=inputs["tool_boundaries"],per_tool_boundaries=inputs["per_tool_boundaries"],per_tool_unmask_spans=inputs["per_tool_unmask_spans"],labels=inputs["labels"],use_cache=False,return_dict=True)
    loss=out.loss.detach().float(); return float(loss.item()) if torch.isfinite(loss) else float("nan")

def build_scores(num_layers,candidate_layers,delta_sum,count,baseline_sum,probe_sum):
    scores=[]
    for i in range(num_layers):
        if count[i].item()==0:
            row={"layer":i,"score":None,"delta_nll":None,"baseline_nll":None,"probe_nll":None,"num_samples":0}
        else:
            score=float((delta_sum[i]/count[i]).item())
            row={"layer":i,"score":score,"delta_nll":score,"baseline_nll":float((baseline_sum[i]/count[i]).item()),"probe_nll":float((probe_sum[i]/count[i]).item()),"num_samples":int(count[i].item())}
        scores.append(row)
    ranked=sorted([r for r in scores if r["score"] is not None], key=lambda r:r["score"], reverse=True)
    return scores,ranked

def main():
    args=parse_args(); os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
    device=torch.device(args.device if torch.cuda.is_available() else "cpu")
    model_args=ModelArgs(model_name_or_path=args.checkpoint,padding_side="right",dtype=args.dtype,attn_impl=args.attn_impl,enable_capsule=True,capsule_config_path=args.capsule_config_path)
    model,tokenizer=get_model_and_tokenizer(model_args,device=device,evaluation_mode=True); model.to(device); model.eval()
    num_layers=int(model.config.num_hidden_layers); candidate_layers=parse_candidate_layers(args.candidate_layers,num_layers); all_layers=list(range(num_layers))
    collator=make_collator(tokenizer,args.max_length,args.existing_token_position); records=load_records(Path(args.data_path))[:args.max_samples]
    delta_sum=torch.zeros(num_layers,dtype=torch.float64); count=torch.zeros(num_layers,dtype=torch.float64); baseline_sum=torch.zeros(num_layers,dtype=torch.float64); probe_sum=torch.zeros(num_layers,dtype=torch.float64)
    skipped=defaultdict(int); sample_rows=[]; snapshots=[]; output_path=Path(args.output_path); output_path.parent.mkdir(parents=True,exist_ok=True)
    def write_result(final=False):
        layer_scores,ranked=build_scores(num_layers,candidate_layers,delta_sum,count,baseline_sum,probe_sum)
        result={"method":"progressive_name_arg_layer_leave_one_in","checkpoint":args.checkpoint,"capsule_config_path":args.capsule_config_path,"data_path":args.data_path,"target":"tool_name+tool_arg","mode":args.mode,"max_samples":args.max_samples,"scored_samples":len(sample_rows),"skipped":dict(skipped),"num_layers":num_layers,"candidate_layers":candidate_layers,"topk_layers":args.topk_layers,"ranked_layers":ranked,"topk_current":[int(r["layer"]) for r in ranked[:args.topk_layers]],"layer_scores":layer_scores,"snapshots":snapshots,"sample_rows":sample_rows,"complete":final}
        output_path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    for sample_idx,record in enumerate(records):
        try:
            batch=collator([record],return_tensors="pt"); inputs=batch_to_inputs(batch,device); n_labels=keep_only_tool_name_arg_labels(inputs,tokenizer)
        except Exception as exc:
            skipped[f"collator_error:{type(exc).__name__}"]+=1; continue
        if n_labels<=0: skipped["no_name_arg_labels"]+=1; continue
        set_uncompressed_layers(model, [] if args.mode=="leave_one_in" else "all")
        baseline=forward_loss(model,inputs)
        if math.isnan(baseline): skipped["nan_baseline"]+=1; continue
        sample_deltas={}
        for layer_idx in candidate_layers:
            kept=[layer_idx] if args.mode=="leave_one_in" else [x for x in all_layers if x!=layer_idx]
            set_uncompressed_layers(model,kept); probe=forward_loss(model,inputs)
            if math.isnan(probe): skipped[f"nan_layer_{layer_idx}"]+=1; continue
            delta=baseline-probe if args.mode=="leave_one_in" else probe-baseline
            delta_sum[layer_idx]+=delta; count[layer_idx]+=1; baseline_sum[layer_idx]+=baseline; probe_sum[layer_idx]+=probe; sample_deltas[str(layer_idx)]=float(delta)
        sample_rows.append({"sample_index":sample_idx,"num_labels":n_labels,"seq_len":int(inputs["input_ids"].shape[1]),"baseline_nll":baseline,"deltas":sample_deltas})
        scored=len(sample_rows)
        if args.snapshot_every>0 and scored%args.snapshot_every==0:
            _,ranked=build_scores(num_layers,candidate_layers,delta_sum,count,baseline_sum,probe_sum)
            snap={"scored_samples":scored,"sample_index":sample_idx,"topk_layers":[int(r["layer"]) for r in ranked[:args.topk_layers]],"top10":ranked[:10]}; snapshots.append(snap); write_result(False); print(json.dumps({"snapshot":snap},ensure_ascii=False),flush=True)
        elif args.progress_every>0 and scored%args.progress_every==0:
            _,ranked=build_scores(num_layers,candidate_layers,delta_sum,count,baseline_sum,probe_sum); print(f"[{sample_idx+1}/{len(records)}] scored={scored} labels={n_labels} baseline={baseline:.6f} top5={[r['layer'] for r in ranked[:5]]}",flush=True)
    set_uncompressed_layers(model,None); write_result(True); _,ranked=build_scores(num_layers,candidate_layers,delta_sum,count,baseline_sum,probe_sum)
    print(json.dumps({"output_path":str(output_path),"scored_samples":len(sample_rows),"skipped":dict(skipped),"top25":[int(r["layer"]) for r in ranked[:args.topk_layers]],"top10":ranked[:10]},ensure_ascii=False,indent=2),flush=True)
if __name__=="__main__": main()
