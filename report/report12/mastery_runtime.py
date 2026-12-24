"""Capture Report 4's training computation on fixed-size, unpadded sequences."""

from train import tr, torch, F, np


def causal_only(module, args, kwargs):
    # No padding and no packed examples. SDPA uses its built-in causal triangle,
    # exactly as during ordinary eager forward passes on these tensors.
    kwargs["attention_mask"] = None
    return args, kwargs


class Runtime:
    def __init__(self, m, a):
        self.m = m
        self.graphs = {}
        self.order = (16, a.size(1))
        self.batch = torch.empty(self.order, dtype=a.dtype, device="cuda")
        self.eval_mb = torch.empty((8, a.size(1)), dtype=a.dtype, device="cuda")
        eager = self.test_batch(a[:8])
        for layer in m.gpt_neox.layers:
            assert layer.attention.is_causal
            layer.attention.register_forward_pre_hook(causal_only, with_kwargs=True)
        self.eval_mb.copy_(a[:8])
        self.stage = torch.cuda.Stream()
        self.stage.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stage):
            for _ in range(3):
                self.test_batch(self.eval_mb)
        torch.cuda.current_stream().wait_stream(self.stage)
        self.eval_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.eval_graph, stream=self.stage):
            self.mask = self.test_batch(self.eval_mb)
        self.eval_graph.replay()
        assert torch.equal(eager, self.mask)

    @torch.no_grad()
    def test_batch(self, mb):
        return tr.logits(self.m, mb).argmax(-1) == mb[:, -16:]

    @torch.no_grad()
    def success(self, m, a):
        assert m is self.m and len(a) % 8 == 0
        out = torch.empty_like(a[:, -16:], dtype=torch.bool)
        for x, y in zip(a.split(8), out.split(8)):
            self.eval_mb.copy_(x)
            self.eval_graph.replay()
            y.copy_(self.mask)
        return out

    def train(self, m, z, seed, n, lr, callback=None):
        assert m is self.m and n >= 3
        rng = np.random.default_rng(seed)
        batches = z[tr.t(np.stack([rng.choice(len(z), 16, replace=False) for _ in range(n)]))]
        if lr not in self.graphs:
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0, fused=True, capturable=True)

            def update():
                opt.zero_grad(set_to_none=True)
                for mb in self.batch.split(8):
                    with torch.autocast("cuda", torch.bfloat16):
                        loss = F.cross_entropy(tr.logits(m, mb).flatten(0, 1), mb[:, -16:].flatten()) / 2
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

            self.stage.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stage):
                for i in range(3):
                    self.batch.copy_(batches[i])
                    update()
                    if callback:
                        callback(i + 1)
            torch.cuda.current_stream().wait_stream(self.stage)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.stage):
                update()
            self.graphs[lr] = graph, opt
            start = 3
        else:
            graph, opt = self.graphs[lr]
            for st in opt.state.values():
                for v in st.values():
                    v.zero_()
            start = 0
        for i in range(start, n):
            self.batch.copy_(batches[i])
            graph.replay()
            if callback:
                callback(i + 1)
