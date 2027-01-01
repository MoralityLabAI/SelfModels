import json, random, sys, torch, torch.nn as nn
sys.path.insert(0, "src")
from godel_globes.small_hrm import SmallHRM
from godel_globes.sae import train_sae, feature_report

rows = [json.loads(l) for l in open("C:/Users/patri/src/moralitylab/FurlingExperiments/data/seed/storyworld_rehabilitation_cases.jsonl", encoding="utf-8").read().splitlines() if l.strip()]
types = sorted({n["node_type"] for r in rows[:24] for n in r.get("nodes", [])})
vocab = {t: i for i, t in enumerate(types)}
seqs = []
for r in rows[:24]:
    ids = [vocab[n["node_type"]] for n in r.get("nodes", []) if n.get("node_type") in vocab]
    if len(ids) >= 3: seqs.append(ids)
random.seed(7); torch.manual_seed(7)
model = SmallHRM(vocab=len(vocab), d_model=16, d_hidden=32, n_coda_segments=2)
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
captured = []
def hook(module, inp, out):
    h = out if torch.is_tensor(out) else out[0]
    captured.append(h.detach().flatten()[:32].clone())
model.coda.gru.register_forward_hook(hook)
for step in range(120):
    s = random.choice(seqs)
    x = torch.tensor(s[:-1]).unsqueeze(1); y = torch.tensor([s[1]])
    logits = model(x, K=4, mode="rlt")
    loss = nn.functional.cross_entropy(logits, y)
    opt.zero_grad(); loss.backward(); opt.step()
acts_t = torch.stack([a.float() for a in captured[-120:]])
print("activation tensor", tuple(acts_t.shape), "norm", round(float(acts_t.norm()),3))
sae = train_sae(acts_t, steps=400)
labels = torch.tensor([float(random.choice(seqs)[1] % 3) for _ in range(acts_t.size(0))])
rep = feature_report(sae, acts_t, labels)
print(json.dumps({"fix": "coda_seg_state_activation_hook", "top": rep["top_features"], "corr": rep["label_corr"]}))
