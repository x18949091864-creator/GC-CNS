"""Verify extracted functions against a separately restored PAPER_FREEZE evidence tree."""
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from gc_cns import composition, basis, control_bases, auxiliary_loss, rms_loss
from gc_cns._validation import require


def definition(text, name):
    n, = [v for v in ast.walk(ast.parse(text))
          if isinstance(v, ast.FunctionDef) and v.name == name]
    return ast.get_source_segment(text,n)


def verify(evidence):
    source_map = json.loads((ROOT/"SOURCE_MAP.json").read_text(encoding="utf-8"))
    original = {"np":np,"torch":torch,"require":require}
    import math
    original["math"] = math
    count = 0
    outside = []
    for dst, refs in source_map.items():
        local=(ROOT/dst).read_text(encoding="utf8")
        for r in refs:
            body=definition(local,r["symbol"])
            assert sha256(body.encode()).hexdigest()==r["function_text_sha256"],r
            path=next((root/r["file"] for root in evidence if (root/r["file"]).exists()), None)
            if path is None:
                outside.append(r["file"])
                continue
            raw=path.read_bytes()
            assert sha256(raw).hexdigest()==r["sha256"],path
            frozen=definition(raw.decode("utf8"),r["symbol"])
            if r["namespace_change"]:
                frozen=frozen.replace("    from .cns_loss import SCALE_RANGE\n","")
            assert body==frozen,(dst,r["symbol"])
            if r["symbol"] in {"basis","control_bases","composition","auxiliary_loss","rms_loss"}:
                exec(compile(frozen,"<frozen-numerical-function>","exec"),original)
            count+=1

    c=np.stack([composition(z) for z in [[1],[8],[1,8],[1,8]]])
    q=basis(c)
    q0=original["basis"](c)
    np.testing.assert_array_equal(q,q0)
    for actual,expected in zip(control_bases(q,204,7),original["control_bases"](q0,204,7),strict=True):
        np.testing.assert_array_equal(actual,expected)
    x=torch.tensor([.4,-1.,.2,.7],requires_grad=True)
    y=torch.tensor([.2,.1,.1,.0])
    for fun in (auxiliary_loss,rms_loss):
        a=fun(x,y,q)
        b=original[fun.__name__](x,y,q0)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        torch.testing.assert_close(torch.autograd.grad(a,x)[0],torch.autograd.grad(b,x)[0],rtol=0,atol=0)
    print(f"{count} function text matches, exact synthetic projection/loss/gradient match")
    if outside:
        print("External source snapshot required for",", ".join(sorted(set(outside))))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence",type=Path,action="append",required=True)
    verify(p.parse_args().evidence)
