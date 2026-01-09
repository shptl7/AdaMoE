
#!/usr/bin/env python3
"""
Run expert analysis on a trained AdaMoE checkpoint.

Produces:
    analysis_output/
        specialization.json      — What each expert specializes in
        criticality_dynamics.json — How super experts emerge over training
        expert_similarity.json   — Pairwise expert weight similarity
        sample_routing_maps.json — Token→Expert routing visualizations

Usage:
    python scripts/run_expert_analysis.py \
        --checkpoint checkpoints/adamoe_full_v1/latest.pt \
        --variant full \
        --log_dir logs/adamoe_full_v1
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import torch
from transformers import AutoTokenizer

from src.model.transformer import AdaMoEConfig
from src.model.adamoe_transformer import create_adamoe_model
from src.evaluation.expert_analysis import export_analysis


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--variant", type=str, default="full")
    parser.add_argument("--log_dir", type=str, default="logs/adamoe_full_v1")
    parser.add_argument("--output_dir", type=str, default="analysis_output")
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("Loading model...")
    config = AdaMoEConfig()
    model = create_adamoe_model(config, variant=args.variant)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device).eval()
    
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        "EleutherAI/gpt-neox-20b", trust_remote_code=True
    )
    
    print("Running analysis...")
    export_analysis(model, tokenizer, device, args.log_dir, args.output_dir)
    
    print(f"\n✅ Analysis complete! Output in {args.output_dir}/")


if __name__ == "__main__":
    main()