#!/usr/bin/env python3
"""Writes the recipe the native engine uses to find Gemma 4 E4B's weights inside its .litertlm file.

usage: make_recipe.py model.litertlm out.recipe     (needs numpy and the pip packages tflite, flatbuffers)

Only offsets and scales are stored, never weights. Every layer is checked against the one graph shape
the engine implements; anything unexpected stops the script. The layout must match app/src/main/cpp/engine.cc (Reader).
"""
import hashlib, mmap, struct, sys
import numpy as np, tflite

MAGIC, VERSION = b'PTRECIPE', 1
FIRST_GLOBAL, OWN_KV = 5, 24          # layers 5, 11, 17... see the whole chat; layers 24+ reuse caches 22 and 23
F = open(sys.argv[1], 'rb')
MM = memoryview(mmap.mmap(F.fileno(), 0, access=mmap.ACCESS_READ))
OPN = {v: k for k, v in vars(tflite.BuiltinOperator).items() if not k.startswith('_')}
BITS = {tflite.TensorType.INT8: 8, tflite.TensorType.INT4: 4, 19: 2}   # 19 = INT2, newer than the tflite package


def sections():
    h = bytes(MM[32:struct.unpack('<Q', MM[24:32])[0]])
    u = lambda f, o: struct.unpack_from(f, h, o)[0]
    ref = lambda o: o + u('<I', o)
    def field(t, i):
        v = t - u('<i', t)
        return t + u('<H', v + 4 + 2 * i) if 4 + 2 * i < u('<H', v) and u('<H', v + 4 + 2 * i) else 0
    text = lambda o: h[ref(o) + 4:ref(o) + 4 + u('<I', ref(o))].decode()
    out, vec = {}, ref(field(ref(field(ref(0), 1)), 0))
    for k in range(u('<I', vec)):
        t = ref(vec + 4 + 4 * k)
        name = f"type{h[field(t, 3)]}"
        if field(t, 0):
            iv = ref(field(t, 0))
            for j in range(u('<I', iv)):
                kv = ref(iv + 4 + 4 * j)
                if text(field(kv, 0)) == 'model_type':
                    name = text(field(ref(field(kv, 2)), 0))
        out[name] = (u('<Q', field(t, 1)) if field(t, 1) else 0, u('<Q', field(t, 2)))
    return out


SEC = sections()


class Graph:
    """One subgraph with absolute file offsets."""
    def __init__(self, section, index):
        self.base, end = SEC[section]
        self.m = tflite.Model.GetRootAs(MM[self.base:end], 0)
        self.s = self.m.Subgraphs(index)
        self.ops = []
        self.prod = {}
        for i in range(self.s.OperatorsLength()):
            o = self.s.Operators(i)
            ins, outs = [int(v) for v in o.InputsAsNumpy()], [int(v) for v in o.OutputsAsNumpy()]
            c = self.m.OperatorCodes(o.OpcodeIndex())
            kind, sub = OPN[max(c.BuiltinCode(), c.DeprecatedBuiltinCode())], -1
            if kind == 'STABLEHLO_COMPOSITE':
                t, x = o.BuiltinOptions2(), tflite.StableHLOCompositeOptions()
                x.Init(t.Bytes, t.Pos)
                kind, sub = x.Name().decode(), x.DecompositionSubgraphIndex()
            self.ops.append((kind, ins, outs, self.s.Tensors(outs[0]).Name().decode(), sub))
            for t in outs:
                self.prod[t] = i
        self.inputs = {self.s.Inputs(i): self.s.Tensors(self.s.Inputs(i)).Name().decode() for i in range(self.s.InputsLength())}

    def shape(self, t): return [int(v) for v in self.s.Tensors(t).ShapeAsNumpy()] if self.s.Tensors(t).ShapeLength() else []

    def data(self, t):
        b = self.m.Buffers(self.s.Tensors(t).Buffer())
        if b.DataLength():
            return self.base + b._tab.Vector(b._tab.Offset(4)), b.DataLength()
        return self.base + b.Offset(), b.Size()

    def scalar(self, t, f='<f'):
        o, n = self.data(t)
        assert n == 4, n
        return struct.unpack(f, MM[o:o + 4])[0]

    def scale(self, t):
        q = self.s.Tensors(t).Quantization()
        assert q.ScaleLength() == 1 and (not q.ZeroPointLength() or q.ZeroPoint(0) == 0)
        return q.Scale(0)

    def find(self, kind, *parts):
        r = [i for i, o in enumerate(self.ops) if o[0] == kind and all(p in o[3] for p in parts)]
        assert len(r) == 1, (kind, parts, r)
        return r[0]

    def source(self, t, skip=('RESHAPE', 'DEQUANTIZE', 'QUANTIZE', 'TRANSPOSE', 'SELECT_V2')):
        """The op that computed t, looking through shape and type changes."""
        while t in self.prod:
            o = self.ops[self.prod[t]]
            if o[0] not in skip:
                return self.prod[t]
            t = o[1][1] if o[0] == 'SELECT_V2' else o[1][0]
        return self.inputs[t]

    def fc(self, i, rows, cols, bits):
        kind, ins, outs, name, _ = self.ops[i]
        w = self.s.Tensors(ins[1])
        q = w.Quantization()
        assert kind == 'FULLY_CONNECTED' and self.shape(ins[1]) == [rows, cols] and BITS[w.Type()] == bits, (name, self.shape(ins[1]))
        assert q.ScaleLength() == rows and q.QuantizedDimension() == 0 and not np.any(q.ZeroPointAsNumpy())
        assert len(ins) < 3 or ins[2] < 0      # no bias
        off, n = self.data(ins[1])
        assert n == rows * cols * bits // 8
        so = self.base + q._tab.Vector(q._tab.Offset(8))
        assert abs(struct.unpack('<f', MM[so:so + 4])[0] - q.Scale(0)) == 0
        static = self.s.Tensors(ins[0]).Type() == tflite.TensorType.INT8
        return struct.pack('<QQIIIff', off, so, rows, cols, bits, self.scale(ins[0]) if static else 0, self.scale(outs[0]) if static else 0)

    def norm(self, i, n):
        kind, ins, _, name, sub = self.ops[i]
        assert kind == 'odml.rms_norm' and self.shape(ins[1]) == [n] and self.shape(ins[0])[-1] == n, name
        g = Graph.__new__(Graph); g.base, g.m, g.s = self.base, self.m, self.m.Subgraphs(sub)
        c = [g.scalar(v) for k in range(g.s.OperatorsLength()) for v in g.s.Operators(k).InputsAsNumpy()
             if g.s.Tensors(int(v)).Type() == tflite.TensorType.FLOAT32 and g.data(int(v))[1] == 4]
        assert len(c) == 2 and abs(c[0] * n - 1) < 1e-6 and abs(c[1] - 1e-6) < 1e-12, (name, c)
        off, size = self.data(ins[1])
        assert size == 4 * n
        return struct.pack('<Q', off)


def ffn_check(g, L):
    """down(quantize(gelu(gate1) * gate2)): the zero-skipping in the engine relies on this order."""
    p = g.ops[g.source(g.ops[g.find('FULLY_CONNECTED', L, 'mlp/linear')][1][0])]
    assert p[0] == 'MUL'
    a, b = (g.ops[g.source(t)] for t in p[1])
    assert a[0] == 'GELU' and 'gating_einsum1' in g.ops[g.source(a[1][0])][3] and 'gating_einsum2' in b[3]


def layer(g, n, dim, ff, qheads, kv_of, own_kv, ple):
    L, glob = f'/layer_{n}.', kv_of['global']
    hd = 512 if glob else 256
    fc = lambda name, r, c, b: g.fc(g.find('FULLY_CONNECTED', L, name), r, c, b)
    norm = lambda name, k: g.norm(g.find('odml.rms_norm', L, name), k)
    bmm = [o for o in g.ops if o[0] == 'odml.runtime_bmm' and L in o[3]]
    if not bmm:     # some composites carry no layer name: take the two that feed this layer's output projection
        v = g.ops[g.source(g.ops[g.find('FULLY_CONNECTED', L, 'attn_vec_einsum')][1][0])]
        k = g.ops[g.source(g.ops[g.source(v[1][0], ('SELECT_V2', 'RESHAPE'))][1][0])]
        bmm = [k, v]
    assert [o[0] for o in bmm] == ['odml.runtime_bmm'] * 2
    for o in bmm:   # must read the cache this script expects
        t = o[1][1]
        src = g.ops[g.prod[t]][1][3] if t in g.prod else t
        assert g.inputs[src].split(':')[0].endswith(f"_{kv_of['layer']}"), (n, g.inputs[src])
    ffn_check(g, L)
    qb = 4 if ple else 8
    kv = b''
    if own_kv:
        kv = fc('k_einsum', 2 * hd, dim, 4) + fc('v_einsum', 2 * hd, dim, 4) + norm('key_norm', hd) + norm('value_norm', hd)
    r = struct.pack('<IIIIff', hd, qheads, kv_of['layer'], own_kv, g.scale(bmm[0][1][1]), g.scale(bmm[1][1][1]))
    r += norm('pre_attention_norm', dim) + fc('q_einsum', qheads * hd, dim, qb) + norm('query_norm', hd) + kv
    r += fc('attn_vec_einsum', dim, qheads * hd, qb) + norm('post_attention_norm', dim) + norm('pre_ffw_norm', dim)
    r += fc('gating_einsum1', ff, dim, 4) + fc('gating_einsum2', ff, dim, 4) + fc('mlp/linear', dim, ff, 4) + norm('post_ffw_norm', dim)
    if ple:
        r += fc('per_layer_embedding_gate', 256, dim, 8) + fc('per_layer_embedding_projection', dim, 256, 8) + norm('post_per_layer_input_norm', dim)
    s = g.ops[g.find('MUL', L, '_maybe_apply_skip_scale')]
    return r + struct.pack('<f', g.scalar(s[1][1]))


def table(g, i, rows, cols):
    o = g.ops[i]
    assert o[0] == 'EMBEDDING_LOOKUP' and g.shape(o[1][1]) == [rows, cols] and BITS[g.s.Tensors(o[1][1]).Type()] == 2
    q = g.s.Tensors(o[1][1]).Quantization()
    assert q.ScaleLength() == rows and not np.any(q.ZeroPointAsNumpy())
    return struct.pack('<QQ', g.data(o[1][1])[0], g.base + q._tab.Vector(q._tab.Offset(8)))


def rope(g, L, n):
    o = g.ops[next(i for i, x in enumerate(g.ops) if x[0] == 'MUL' and 'maybe_rope/div' in x[3] and g.shape(x[1][1])[-1:] == [n])]
    off, size = g.data(o[1][1])
    assert size == 4 * n
    return struct.pack('<Q', off)


V, DIM, FF, LAYERS = 262144, 2560, 10240, 42
out = struct.pack('<8sIQ32s', MAGIC, VERSION, len(MM), hashlib.sha256(MM[:16384]).digest())
sp = SEC['type4']
out += struct.pack('<QQ', sp[0], sp[1] - sp[0])                                              # tokenizer

e = Graph('tf_lite_embedder', 0)
lookup = [i for i, o in enumerate(e.ops) if o[0] == 'EMBEDDING_LOOKUP']
out += table(e, lookup[0], V, DIM) + struct.pack('<f', e.scalar(e.ops[lookup[0] + 1][1][1]))
p = Graph('tf_lite_per_layer_embedder', 0)
lookup = [i for i, o in enumerate(p.ops) if o[0] == 'EMBEDDING_LOOKUP']
pack = p.ops[lookup[-1] + 1:]
assert len(lookup) == LAYERS and [p.prod[t] for t in pack[0][1][:LAYERS]] == lookup, [(o[0], o[3]) for o in pack]
assert all(o[0] in ('PACK', 'CONCATENATION', 'RESHAPE') for o in pack), [o[0] for o in pack]
out += b''.join(table(p, i, V, 256) for i in lookup)

g = Graph('tf_lite_prefill_decode', 3)                                                       # "verify"
assert g.m.SignatureDefs(3).SignatureKey() == b'verify' and g.m.SignatureDefs(3).SubgraphIndex() == 3
i = g.find('FULLY_CONNECTED', 'per_layer_model_projection')
out += g.fc(i, LAYERS * 256, DIM, 8) + g.norm(g.find('odml.rms_norm', 'per_layer_embedding_projection_norm'), 256)
muls = [o for o in g.ops[:12] if o[0] == 'MUL']
out += struct.pack('<ff', g.scalar(muls[0][1][1]), g.scalar(muls[1][1][1]))                  # table scale, mix scale
out += rope(g, 0, 128) + rope(g, 5, 256)
for n in range(LAYERS):
    glob = n % 6 == FIRST_GLOBAL
    own = n < OWN_KV
    out += layer(g, n, DIM, FF, 8, {'layer': n if own else 23 if glob else 22, 'global': glob}, own, True)
tail = g.ops[-5:]
assert [o[0] for o in tail] == ['odml.rms_norm', 'FULLY_CONNECTED', 'MUL', 'TANH', 'MUL']
out += g.norm(len(g.ops) - 5, DIM) + g.fc(len(g.ops) - 4, V, DIM, 2) + struct.pack('<f', g.scalar(tail[4][1][1]))
assert abs(g.scalar(tail[2][1][1]) * g.scalar(tail[4][1][1]) - 1) < 1e-6

d = Graph('tf_lite_mtp_drafter', 0)
out += d.fc(d.find('FULLY_CONNECTED', 'mtp_pre_proj'), 256, 5120, 8)
for n in range(4):
    out += layer(d, n, 256, 2048, 4, {'layer': 23 if n == 3 else 22, 'global': n == 3}, False, False)
out += d.norm(d.find('odml.rms_norm', 'mtp_final_norm'), 256)
out += d.fc(d.find('FULLY_CONNECTED', 'decode_softmax'), V, 256, 4) + d.fc(d.find('FULLY_CONNECTED', 'mtp_post_proj'), DIM, 256, 8)
open(sys.argv[2], 'wb').write(out)
print(f'{sys.argv[2]}: {len(out)} bytes, {LAYERS}+4 layers checked')
