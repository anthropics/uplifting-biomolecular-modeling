# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Save one mean embedding per protein in a FASTA file.

Usage:
    ESMC_OPT=exact python embed.py ubiquitin.fasta embeddings.pt
"""

import sys
import torch
from Bio import SeqIO
from esm.models.esmc import ESMC

if len(sys.argv) != 3 or not sys.argv[2].endswith((".pt", ".pth")):
    sys.exit("Usage: python embed.py INPUT.fasta OUTPUT.pt")
records = SeqIO.parse(sys.argv[1], "fasta")
sequences = [str(record.seq).upper().replace("<MASK>", "<mask>").rstrip("*") for record in records]
client = ESMC.from_pretrained("esmc_600m", device=torch.device("cuda"))
embeddings = []
for start in range(0, len(sequences), 32):
    batch = client.tokenizer(sequences[start : start + 32], return_tensors="pt", padding=True).to("cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        output = client.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    for states, mask in zip(output.last_hidden_state, batch["attention_mask"]):
        embeddings.append(states[mask.bool()][1:-1].float().mean(0).cpu())
torch.save(embeddings, sys.argv[2])
