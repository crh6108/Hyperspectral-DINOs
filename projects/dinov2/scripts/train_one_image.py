"""
Minimal DINOv2 MVP: overfit a tiny classifier on a SINGLE image.

Proves the whole stack works end to end:
  - the DINOv2 backbone loads from the local git submodule
  - a forward pass produces an embedding
  - loss.backward() + optimizer step run and the loss goes down

CPU-only, random-initialized backbone (no weight download needed).
Run:  conda run -n dinov2 python scripts/train_one_image.py
"""
import os
import torch
import torch.nn as nn

torch.manual_seed(0)

HERE = os.path.dirname(os.path.abspath(__file__))
SUBMODULE = os.path.normpath(os.path.join(HERE, "..", "external", "dinov2"))

# --- load the DINOv2 ViT-S/14 backbone from the vendored submodule ---
backbone = torch.hub.load(SUBMODULE, "dinov2_vits14", source="local", pretrained=False)
EMB_DIM = 384  # ViT-S/14 CLS embedding size
n_params = sum(p.numel() for p in backbone.parameters())
print(f"[ok] DINOv2 ViT-S/14 loaded from {SUBMODULE}  ({n_params/1e6:.1f}M params)")

# --- a tiny 2-class head on top of the CLS embedding ---
head = nn.Linear(EMB_DIM, 2)

# --- our entire "dataset": one synthetic image, one label ---
image = torch.randn(1, 3, 224, 224)   # 224 = 16 * 14, valid for /14 patches
label = torch.tensor([1])

params = list(backbone.parameters()) + list(head.parameters())
opt = torch.optim.Adam(params, lr=1e-4)
loss_fn = nn.CrossEntropyLoss()

print("[..] training on 1 image:")
for step in range(15):
    opt.zero_grad()
    feats = backbone(image)          # (1, 384)
    logits = head(feats)             # (1, 2)
    loss = loss_fn(logits, label)
    loss.backward()
    opt.step()
    if step % 3 == 0 or step == 14:
        print(f"     step {step:2d}   loss {loss.item():.4f}")

pred = head(backbone(image)).argmax(1).item()
print(f"[ok] done. prediction={pred}  target={label.item()}  "
      f"({'MATCH' if pred == label.item() else 'not yet converged'})")