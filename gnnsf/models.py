"""GNN layers written directly in PyTorch (sparse matrix products), so the
aggregation rule of each architecture is explicit:

- GCN:  H' = D^-1/2 (A+I) D^-1/2 H W           symmetric normalisation
- SAGE: H' = [H || D^-1 A H] W                 mean aggregation + self
- GIN:  H' = MLP((1+eps) H + A H)              sum aggregation
- MLP:  ignores the graph (baseline)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def sparse_adj(edges, n, norm):
    e = torch.as_tensor(edges, dtype=torch.long)
    idx = torch.cat([e, e.flip(1)], 0).t()
    if norm == "gcn":
        loops = torch.arange(n).repeat(2, 1)
        idx = torch.cat([idx, loops], 1)
    val = torch.ones(idx.shape[1])
    deg = torch.zeros(n).scatter_add_(0, idx[0], val)
    if norm == "gcn":
        val = val / torch.sqrt(deg[idx[0]] * deg[idx[1]])
    elif norm == "mean":
        val = val / deg[idx[0]].clamp(min=1)
    return torch.sparse_coo_tensor(idx, val, (n, n), check_invariants=False).coalesce()


class GNN(nn.Module):
    def __init__(self, kind, d_in, d_hid, d_out, layers=2, dropout=0.5):
        super().__init__()
        self.kind, self.dropout = kind, dropout
        dims = [d_in] + [d_hid] * (layers - 1) + [d_out]
        if kind == "sage":
            self.lin = nn.ModuleList(nn.Linear(2 * a, b) for a, b in zip(dims[:-1], dims[1:]))
        elif kind == "gin":
            self.lin = nn.ModuleList(nn.Sequential(nn.Linear(a, b), nn.ReLU(), nn.Linear(b, b))
                                     for a, b in zip(dims[:-1], dims[1:]))
            self.eps = nn.Parameter(torch.zeros(layers))
        else:
            self.lin = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))

    def forward(self, x, adj):
        for i, lin in enumerate(self.lin):
            if self.kind == "gcn":
                x = lin(torch.sparse.mm(adj, x))
            elif self.kind == "sage":
                x = lin(torch.cat([x, torch.sparse.mm(adj, x)], 1))
            elif self.kind == "gin":
                x = lin((1 + self.eps[i]) * x + torch.sparse.mm(adj, x))
            else:
                x = lin(x)
            if i < len(self.lin) - 1:
                x = F.dropout(F.relu(x), self.dropout, self.training)
        return x


NORM = {"gcn": "gcn", "sage": "mean", "gin": "sum", "mlp": None}


def train_eval(kind, x, y, edges, split, layers=2, epochs=200, seed=0, d_hid=32, lr=0.01):
    torch.manual_seed(seed)
    n = len(y)
    x = torch.as_tensor(x); y = torch.as_tensor(y)
    adj = sparse_adj(edges, n, NORM[kind]) if kind != "mlp" else None
    model = GNN(kind, x.shape[1], d_hid, int(y.max()) + 1, layers)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    tr, va, te = (torch.as_tensor(s) for s in split)
    best, best_pred = -1, None
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        loss = F.cross_entropy(model(x, adj)[tr], y[tr])
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(x, adj).argmax(1)
        acc_va = (pred[va] == y[va]).float().mean().item()
        if acc_va > best:
            best, best_pred = acc_va, pred.clone()
    return best_pred.numpy()  # predictions at the best validation epoch
