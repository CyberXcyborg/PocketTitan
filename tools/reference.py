#!/usr/bin/env python3
"""Slow, simple Gemma 4 E4B forward pass in numpy. It is the yardstick for the native engine's tests.

usage: reference.py model.litertlm e4b.recipe tokens.txt out_dir
Runs all tokens at once (no cache) and saves the residual after every layer, the logits and the FFN activations.
"""
import mmap, os, struct, sys, time
import numpy as np


class Recipe:
    def __init__(self, path, model):
        self.b, self.i = open(path, 'rb').read(), 0
        f = open(model, 'rb')
        self.mm = memoryview(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))

    def take(self, f):
        v = struct.unpack_from('<' + f, self.b, self.i)
        self.i += struct.calcsize('<' + f)
        return v if len(v) > 1 else v[0]

    def floats(self, off, n): return np.frombuffer(self.mm[off:off + 4 * n], '<f4')
    def norm(self, n): return self.floats(self.take('Q'), n)
    def fc(self): return FC(self, *self.take('QQIIIff'))

    def layer(self, dim, ple):
        L = type('L', (), {})()
        L.hd, L.heads, L.kv, L.own, L.ks, L.vs = self.take('IIIIff')
        L.pre, L.q, L.qn = self.norm(dim), self.fc(), self.norm(L.hd)
        if L.own: L.k, L.v, L.kn, L.vn = self.fc(), self.fc(), self.norm(L.hd), self.norm(L.hd)
        L.o, L.post, L.preff = self.fc(), self.norm(dim), self.norm(dim)
        L.g1, L.g2, L.down, L.postff = self.fc(), self.fc(), self.fc(), self.norm(dim)
        if ple: L.pg, L.pp, L.pn = self.fc(), self.fc(), self.norm(dim)
        L.skip = self.take('f')
        return L


def unpack(raw, bits):
    raw = np.frombuffer(raw, 'u1')
    if bits == 8: return raw.view('i1')
    if bits == 4:
        o = np.empty(raw.size * 2, 'i1'); o[0::2] = (raw << 4).view('i1') >> 4; o[1::2] = raw.view('i1') >> 4
        return o
    o = np.empty(raw.size * 4, 'i1')
    for k in range(4): o[k::4] = (raw << (6 - 2 * k)).view('i1') >> 6
    return o


class FC:
    def __init__(self, r, off, soff, rows, cols, bits, si, so):
        self.r, self.off, self.rows, self.cols, self.bits, self.si, self.so = r, off, rows, cols, bits, si, so
        self.scales = r.floats(soff, rows)

    def rows_raw(self, a, b):
        n = self.cols * self.bits // 8
        return self.r.mm[self.off + a * n:self.off + b * n]

    def acc(self, x):
        """integer x [tokens, cols] times W, exact"""
        t = 'f4' if self.bits < 8 else 'f8'      # 4-bit sums stay below 2^24
        out, x = np.empty((x.shape[0], self.rows), 'f8'), x.astype(t)
        step = max(1, (1 << 24) // self.cols)
        for a in range(0, self.rows, step):
            b = min(a + step, self.rows)
            out[:, a:b] = x @ unpack(self.rows_raw(a, b), self.bits).reshape(b - a, self.cols).astype(t).T
        return out

    def __call__(self, xf):
        """static int8 in, static int8 out; returns the integer output"""
        q = quant(xf, self.si)
        return self.on_int(q)

    def on_int(self, q):
        return np.clip(np.rint(self.acc(q) * (self.si * self.scales.astype('f8') / self.so)), -128, 127).astype('i1')


def quant(x, s): return np.clip(np.rint(x / np.float32(s)), -128, 127).astype('i1')
def rms(x, g): return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * g
def gelu(x): return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def rope(x, pos, freq):                         # x [n, heads, hd]
    a = pos[:, None, None].astype('f4') * freq
    s, c, h = np.sin(a), np.cos(a), x.shape[-1] // 2
    return np.concatenate([x[..., :h] * c - x[..., h:] * s, x[..., h:] * c + x[..., :h] * s], -1)


def attend(L, x, pos, freq, cache):
    n = x.shape[0]
    qi = quant(rms(x, L.pre), L.q.si)
    q = rope(rms(L.q.on_int(qi).reshape(n, L.heads, L.hd) * np.float32(L.q.so), L.qn), pos, freq)
    if L.own:
        k = rms(L.k.on_int(qi).reshape(n, 2, L.hd) * np.float32(L.k.so), L.kn)
        v = rms(L.v.on_int(qi).reshape(n, 2, L.hd) * np.float32(L.v.so), L.vn)
        cache[L.kv] = quant(rope(k, pos, freq), L.ks), quant(v, L.vs)
    k, v = (c.astype('f4') * np.float32(s) for c, s in zip(cache[L.kv], (L.ks, L.vs)))
    ok = pos[:, None] >= np.arange(len(k))[None]
    if L.hd == 256: ok &= pos[:, None] < np.arange(len(k))[None] + 512
    out, per = np.empty((n, L.heads, L.hd), 'f4'), L.heads // 2
    for h in range(L.heads):
        a = np.where(ok, q[:, h] @ k[:, h // per].T, -1e30)
        a = np.exp(a - a.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
        out[:, h] = a @ v[:, h // per]
    return rms(L.o(out.reshape(n, -1)) * np.float32(L.o.so), L.post)


def ffn(L, x, keep=None):
    qi = quant(rms(x, L.preff), L.g1.si)
    a, b = L.g1.on_int(qi), L.g2.on_int(qi)
    p = quant(gelu(a * np.float32(L.g1.so)) * (b * np.float32(L.g2.so)), L.down.si)
    if keep is not None: keep.append((a, b, p))
    return rms(L.down.on_int(p) * np.float32(L.down.so), L.postff)


class Model:
    def __init__(self, model, recipe):
        r = self.r = Recipe(recipe, model)
        self.magic, self.version, self.size, self.sha = r.take('8sIQ32s')
        self.sp_off, self.sp_len = r.take('QQ')
        self.emb, self.emb_scale = r.take('QQ'), r.take('f')
        self.ple = [r.take('QQ') for _ in range(42)]
        self.pproj, self.pnorm = r.fc(), r.norm(256)
        self.ple_mul, self.ple_mix = r.take('ff')
        self.freq = {256: r.norm(128), 512: r.norm(256)}
        self.layers = [r.layer(2560, True) for _ in range(42)]
        self.fnorm, self.head, self.cap = r.norm(2560), r.fc(), r.take('f')
        self.dpre = r.fc()
        self.dlayers = [r.layer(256, False) for _ in range(4)]
        self.dnorm, self.dhead, self.dpost = r.norm(256), r.fc(), r.fc()
        assert r.i == len(r.b), 'recipe size'

    def lookup(self, table, ids, dim):
        n = dim // 4
        return np.stack([unpack(self.r.mm[table[0] + t * n:table[0] + (t + 1) * n], 2) * self.r.floats(table[1] + 4 * t, 1) for t in ids])

    def embed(self, ids): return self.lookup(self.emb, ids, 2560) * np.float32(self.emb_scale)

    def forward(self, ids, log=lambda *a: None):
        ids, pos = np.asarray(ids), np.arange(len(ids))
        x = self.embed(ids)
        ple = np.stack([self.lookup(t, ids, 256) for t in self.ple], 1) * np.float32(self.ple_mul)
        pj = rms(self.pproj(x).reshape(len(ids), 42, 256) * np.float32(self.pproj.so), self.pnorm)
        ple = (ple + pj) * np.float32(self.ple_mix)
        self.cache, res, acts = {}, [], []
        for n, L in enumerate(self.layers):
            t = time.time()
            x = x + attend(L, x, pos, self.freq[L.hd], self.cache)
            x = x + ffn(L, x, acts)
            g = gelu(L.pg(x) * np.float32(L.pg.so)) * ple[:, n]
            x = (x + rms(L.pp(g) * np.float32(L.pp.so), L.pn)) * np.float32(L.skip)
            res.append(x.astype('f4')); log(f'layer {n} {time.time() - t:.1f}s')
        self.hidden = rms(x, self.fnorm).astype('f4')
        return res, acts

    def logits(self, h, fc=None):
        """8-bit symmetric input like the model asks for, then the tanh cap"""
        fc = fc or self.head
        s = np.abs(h).max(-1, keepdims=True) / 127
        y = fc.acc(np.rint(h / s)) * s * fc.scales
        return np.tanh(y / self.cap) * self.cap

    def draft(self, embedding, hidden, pos):
        """one drafter step for one position: (logits, next hidden)"""
        x = self.dpre(np.concatenate([embedding, hidden])[None]) * np.float32(self.dpre.so)
        for L in self.dlayers:
            x = x + attend(L, x, np.array([pos]), self.freq[L.hd], self.cache)
            x = (x + ffn(L, x)) * np.float32(L.skip)
        h = rms(x, self.dnorm)
        return self.logits(h, self.dhead)[0], (self.dpost(h) * np.float32(self.dpost.so))[0]


if __name__ == '__main__':
    m = Model(sys.argv[1], sys.argv[2])
    ids, out = [int(t) for t in open(sys.argv[3]).read().split()], sys.argv[4]
    os.makedirs(out, exist_ok=True)
    t = time.time()
    res, acts = m.forward(ids, lambda *a: print(*a, flush=True))
    np.save(f'{out}/residuals.npy', np.stack(res)); np.save(f'{out}/hidden.npy', m.hidden)
    np.save(f'{out}/acts.npy', np.stack([np.stack(a) for a in acts]))
    np.savez(f'{out}/cache.npz', **{f'{c}{l}': v for l, kv in m.cache.items() for c, v in zip('kv', kv)})
    lg = np.concatenate([m.logits(m.hidden[i:i + 8]) for i in range(0, len(ids), 8)]).astype('f4')
    np.save(f'{out}/logits.npy', lg)
    print(f'{len(ids)} tokens in {time.time() - t:.0f}s')
