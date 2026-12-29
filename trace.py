"""Follow one question through the network, before and after training.

    python3 trace.py            uses 75 + 66 = 44, hidden from training both ways round
"""
import json
import sys

import torch

from model import EQUALS, Net, d_head

a, b = (int(v) for v in sys.argv[1:3]) if len(sys.argv) > 2 else (75, 66)
question = torch.tensor([[a, b, EQUALS]])
saved = torch.load("results/main.pt")

torch.manual_seed(0)          # the same start as the main run
before, after = Net(), Net()
assert torch.equal(before.embed.data, saved["snapshots"][0])
after.load_state_dict(saved["model"])

out = {}
with torch.no_grad():
    for name, net in (("before", before), ("after", after)):
        x = net.embed[question] + net.position
        q = torch.einsum("hkd,nd->nhk", net.query, x[:, -1])
        k = torch.einsum("hkd,ntd->nhtk", net.key, x)
        share = (torch.einsum("nhk,nhtk->nht", q, k) / d_head ** 0.5).softmax(-1)[0]
        chance = net(question)[0].double().softmax(-1)
        top = chance.topk(3)
        out[name] = dict(row=[round(v, 2) for v in net.embed[a, :6].tolist()],
                         looks_at=[[round(v, 3) for v in head] for head in share.tolist()],
                         right=chance[(a + b) % 97].item(),
                         top=[(i, round(v, 6)) for i, v in zip(top.indices.tolist(), top.values.tolist())])
        print(name, json.dumps(out[name]))
