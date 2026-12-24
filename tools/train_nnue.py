#!/usr/bin/env python3
"""Train Meepo's independently designed compact king-bucket evaluator.

The format is documented in docs/nnue-research.md. Uses original position
labels from tools/generate_training.py, not a reference net or copied code.
Requires python-chess, NumPy and SciPy; runtime inference is pure Rust.
"""
import argparse
import hashlib
import json
import math
import struct
import subprocess
from pathlib import Path
import chess
import numpy as np
import scipy.sparse

H, BASE, BUCKETS = 32, 768, 4
QA, QO, CPS = 256, 256, 400
INPUTS = BASE * (1 + BUCKETS)
MG = [100, 326, 344, 514, 990, 0]
EG = [122, 310, 344, 540, 938, 0]
PHASE = [0, 1, 1, 2, 4, 0]


def pieces(board, side):
    rankflip = 0 if side else 56
    relative = board.king(side) ^ rankflip
    fileflip = 7 if relative % 8 >= 4 else 0
    canonical = relative ^ fileflip
    bucket = 2 * int(canonical // 8 >= 2) + int(canonical % 8 >= 2)
    xor = rankflip ^ fileflip
    idx = []
    for square, p in board.piece_map().items():
        feature = (int(p.color != side)*6 + p.piece_type-1)*64 + (square ^ xor)
        # Factor shared piece-square parameters from king-bucket residuals.
        idx.extend((feature, BASE + bucket*BASE + feature))
    return sorted(idx)


def material(board):
    mg = eg = phase = 0
    for p in board.piece_map().values():
        i = p.piece_type - 1
        sign = 1 if p.color else -1
        mg += sign * MG[i]
        eg += sign * EG[i]
        phase += PHASE[i]
    phase = min(24, phase)
    return math.trunc((mg*phase + eg*(24-phase))/24), phase


def data(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    ids, ptr = [], [0]
    mat, phase, tempo, cp, group, train = [], [], [], [], [], []
    for row in rows:
        board = chess.Board(row["fen"])
        if not board.is_valid():
            raise ValueError(f"invalid training position: {row['fen']}")
        for side in (chess.WHITE, chess.BLACK):
            ids.extend(pieces(board, side))
            ptr.append(len(ids))
        m,p = material(board)
        mat.append(m); phase.append(p)
        tempo.append(1 if board.turn else -1); cp.append(row["white_cp"])
        group.append(row["game"]); train.append(row["split"] == "train")
    idx = np.array(ids, dtype=np.int32)
    ptr = np.array(ptr, dtype=np.int32)
    x = scipy.sparse.csr_matrix((np.ones(len(idx), dtype=np.float32), idx, ptr),
                                shape=(2*len(rows), INPUTS))
    return (rows, x, np.asarray(mat,dtype=np.float32),
            np.asarray(phase,dtype=np.float32), np.asarray(tempo,dtype=np.float32),
            np.asarray(cp,dtype=np.float32), np.asarray(group),np.asarray(train))


def metrics(y, pred):
    return {"mae": float(np.mean(np.abs(y-pred))),
            "rmse": float(np.sqrt(np.mean((y-pred)**2))),
            "sign_agreement": float(np.mean(np.sign(y)==np.sign(pred)))}


def batch(x, ids):
    return x[np.column_stack((2*ids, 2*ids+1)).ravel()]


def predict(params, xb, phase, tempo):
    w,b,o,t=params
    z = xb@w + b
    clipped = np.clip(z,0.0,1.0)
    hidden=clipped**2
    diff=hidden[0::2]-hidden[1::2]
    heads=diff@o
    return heads[:,0]*phase+heads[:,1]*(1-phase)+tempo*t[0], z, clipped, diff


def infer(params, x, ids, material, phase, tempo):
    pred,_,_,_ = predict(params,batch(x,ids),phase[ids]/24,tempo[ids])
    return pred*CPS+material[ids]


def train(x, y, mat, phase, tempo, train_ids, val_ids, epochs, seed):
    rng = np.random.default_rng(seed)
    w = rng.normal(0,0.012,(INPUTS,H)).astype(np.float32)
    w[BASE:] *= 0.25
    bias=np.full(H,0.45,dtype=np.float32)
    o=rng.normal(0,0.06,(H,2)).astype(np.float32)
    t=np.array([9/CPS],dtype=np.float32)
    params=[w,bias,o,t]
    m=[np.zeros_like(p) for p in params]
    v=[np.zeros_like(p) for p in params]
    residual=(y-mat)/CPS
    step=0; best=None; best_mae=float("inf"); best_epoch=0; history=[]
    for epoch in range(1,epochs+1):
        order=rng.permutation(train_ids)
        lr=0.006*max(0.25, 1-0.7*(epoch-1)/max(1,epochs-1))
        for offset in range(0,len(order),512):
            ids=order[offset:offset+512]
            xb=batch(x,ids); ph=phase[ids]/24; stm=tempo[ids]
            pred,z,c,diff=predict(params,xb,ph,stm)
            # Huber-ish loss: never let large shallow-search mistakes dominate.
            error=pred-residual[ids]
            grad=np.clip(error,-0.45,0.45)/len(ids)
            head_grad=np.column_stack((grad*ph,grad*(1-ph)))
            go=diff.T@head_grad + 0.0003*o
            gd=head_grad@o.T
            gh=np.empty_like(z)
            gh[0::2]=gd; gh[1::2]=-gd
            gz=gh*(2*c)*((z>0)&(z<1))
            gw=np.asarray(xb.T@gz)+0.0001*w
            # Extra shrinkage for sparse king-bucket corrections.
            gw[BASE:] += 0.0008*w[BASE:]
            gb=gz.sum(axis=0)
            gt=np.array([np.dot(grad,stm)],dtype=np.float32)
            grads=[gw,gb,go,gt]
            step+=1
            for i,(p,g) in enumerate(zip(params,grads)):
                m[i]*=0.9; m[i]+=0.1*g
                v[i]*=0.999; v[i]+=0.001*g*g
                p-=lr*(m[i]/(1-0.9**step))/(np.sqrt(v[i]/(1-0.999**step))+1e-7)
        val=metrics(y[val_ids],infer(params,x,val_ids,mat,phase,tempo))
        history.append({"epoch":epoch,**val})
        print("epoch",epoch,json.dumps(val),flush=True)
        if val["mae"] < best_mae - 0.05:
            best=[p.copy() for p in params];best_mae=val["mae"];best_epoch=epoch
        elif epoch-best_epoch>=5:
            break
    return best,best_epoch,history


def quantize(params):
    w,b,o,t=params
    combined=w[BASE:].reshape(BUCKETS,BASE,H)+w[:BASE][None,:,:]
    def q(values,scale):
        result=np.rint(values*scale)
        if np.max(np.abs(result))>=32768:raise OverflowError("i16 overflow")
        return result.astype("<i2")
    return q(combined.reshape(BUCKETS*BASE,H),QA),q(b,QA),q(o,QO),int(np.rint(t[0]*CPS))


def quant_infer(model,x,idx,mat,phase,tempo):
    w,b,o,t=model
    xb=batch(x,idx)[:,BASE:].astype(np.int32)
    z=xb@w.astype(np.int32)+b
    h=np.clip(z,0,QA).astype(np.int64)**2
    d=h[0::2]-h[1::2]
    heads=d@o.astype(np.int64)
    p=phase[idx].astype(np.int64)
    numerator=(heads[:,0]*p+heads[:,1]*(24-p))*CPS
    res=np.trunc(numerator.astype(np.float64)/(QA*QA*QO*24)).astype(np.int64)
    return np.clip(mat[idx].astype(np.int64)+res+tempo[idx].astype(np.int64)*t,-24000,24000)


def fit_linear_skip(x, y, mat, phase, train_ids, val_ids):
    """Sparse ridge fit of a direct additive tapered skip. Candidates use only
    the inner validation set; the outer holdout is not consulted."""
    from scipy.sparse.linalg import lsqr
    diff=(x[0::2]-x[1::2]).tocsr()
    ph=phase.astype(np.float32)/24
    features=scipy.sparse.hstack((diff.multiply(ph[:,None]),diff.multiply((1-ph)[:,None])),format="csr")
    n=INPUTS
    scale=np.ones(2*n,dtype=np.float32)
    scale[BASE:n]=1/np.sqrt(8.0);scale[n+BASE:]=1/np.sqrt(8.0)
    train=features[train_ids].multiply(scale).tocsr()
    target=y[train_ids]-mat[train_ids]
    choices=[]
    # Ridge solves are CPU-only; use original priors (zero residual) and
    # stronger regularization on king-bucket-specific degrees of freedom.
    for lam in (32.0,128.0,512.0):
        initial=lsqr(train,target,damp=math.sqrt(lam),iter_lim=80,atol=1e-5,btol=1e-5)[0]
        errors=np.abs(target-train@initial)
        robust=np.sqrt(np.minimum(1.,180./np.maximum(errors,1.))).astype(np.float32)
        w=lsqr(train.multiply(robust[:,None]),target*robust,damp=math.sqrt(lam),iter_lim=80,atol=1e-5,btol=1e-5)[0]*scale
        # Merge shared + king bucket rows. Quantize to integral cp per phase.
        w=w.reshape(2,n)
        export=np.stack([w[j,BASE:].reshape(BUCKETS,BASE)+w[j,:BASE] for j in range(2)],axis=-1).reshape(BUCKETS*BASE,2)
        q=np.rint(export).astype("<i2")
        raw=diff[:,BASE:].astype(np.int32)@q.astype(np.int32)
        lin=np.trunc((raw[:,0]*phase+raw[:,1]*(24-phase))/24).astype(np.float32)
        val=metrics(y[val_ids],mat[val_ids]+lin[val_ids])
        print("linear skip lambda",lam,json.dumps(val),flush=True)
        choices.append((val["mae"],lam,q,lin,val))
    _,lam,q,lin,val=min(choices,key=lambda t:t[0])
    return q,mat+lin,{"ridge":lam,"inner_validation":val}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset")
    p.add_argument("output",help="fresh binary model output")
    p.add_argument("--report",required=True)
    p.add_argument("--parity",required=True,help="fresh JSONL parity fixture output")
    p.add_argument("--baseline",help="optional Meepo extractor with features command")
    p.add_argument("--linear-skip",action="store_true",help="fit a separately regularized integer additive skip before the neural residual")
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--seed",type=int,default=8412)
    a=p.parse_args()
    if a.epochs<1:p.error("positive epochs required")
    rows,x,mat,phase,tempo,y,group,outer=data(a.dataset)
    train_ids=np.flatnonzero(outer & (group%7!=0))
    val_ids=np.flatnonzero(outer & (group%7==0))
    holdout=np.flatnonzero(~outer)
    assert min(len(train_ids),len(val_ids),len(holdout))>0
    print(f"positions {len(rows)} train {len(train_ids)} validation {len(val_ids)} holdout {len(holdout)}",flush=True)
    skip=None; skip_report=None; base=mat
    if a.linear_skip:
        skip,base,skip_report=fit_linear_skip(x,y,mat,phase,train_ids,val_ids)
    params,best,history=train(x,y,base,phase,tempo,train_ids,val_ids,a.epochs,a.seed)
    blend=1.0
    if skip is not None:
        # Select a nonzero neural residual blend on inner validation only.
        # Report the pure linear skip too: if it is better, do not interpret
        # the hybrid as a proven upgrade merely because its labels improved.
        best_blend=None
        for factor in (0.125,0.25,0.5,0.75,1.0):
            candidate=[v.copy() for v in params]
            candidate[2]*=factor;candidate[3]*=factor
            m=metrics(y[val_ids],infer(candidate,x,val_ids,base,phase,tempo))
            if best_blend is None or m["mae"]<best_blend[0]:
                best_blend=(m["mae"],factor,candidate)
        _,blend,params=best_blend
    model=quantize(params)
    w,b,o,t=model
    version=2 if skip is not None else 1
    output=(b"MEPONN02" if version==2 else b"MEPONN01")+struct.pack("<4h",BUCKETS,BASE,H,version)+b.tobytes()+w.tobytes()
    if skip is not None:output+=skip.tobytes()
    output+=o[:,0].tobytes()+o[:,1].tobytes()+struct.pack("<h",t)
    float_pred=infer(params,x,holdout,base,phase,tempo)
    quant_pred=quant_infer(model,x,holdout,base,phase,tempo)
    report={"dataset_sha256":hashlib.sha256(Path(a.dataset).read_bytes()).hexdigest(),
            "model_sha256":hashlib.sha256(output).hexdigest(),"bytes":len(output),
            "architecture_version":version,"linear_skip":skip_report,"neural_blend":blend,
            "buckets":BUCKETS,"hidden":H,"shared_training_rows":BASE,
            "bucket_embedding_rows":BUCKETS*BASE,
            "trainable_parameters":INPUTS*H+H+2*H+1,
            "additional_linear_fit_dimensions":2*INPUTS if skip is not None else 0,
            "exported_parameters":BUCKETS*BASE*H+H+2*H+1 +(BUCKETS*BASE*2 if skip is not None else 0),
            "groups":{"train":len(train_ids),"inner_validation":len(val_ids),"holdout":len(holdout)},
            "seed":a.seed,"best_epoch":best,"epoch_validation":history,
            "holdout_material":metrics(y[holdout],mat[holdout]),
            "holdout_pre_neural":metrics(y[holdout],base[holdout]),
            "holdout_float":metrics(y[holdout],float_pred),
            "holdout_quantized":metrics(y[holdout],quant_pred),
            "quantization_mae_cp":float(np.mean(np.abs(float_pred-quant_pred))),
            "quantization_max_error_cp":float(np.max(np.abs(float_pred-quant_pred)))}
    if a.baseline:
        fens="\n".join(rows[i]["fen"] for i in holdout)+"\n"
        lines=subprocess.check_output([a.baseline,"features"],input=fens,text=True).splitlines()[1:]
        cp=np.array([int(line.split("\t")[1]) for line in lines])
        assert len(cp)==len(holdout)
        report["holdout_classical"]=metrics(y[holdout],cp)
    with open(a.output,"xb") as out:out.write(output)
    with open(a.report,"x",encoding="utf-8") as out:json.dump(report,out,indent=2)
    with open(a.parity,"x",encoding="utf-8") as out:
        for i,cp in zip(holdout[:256],quant_pred[:256]):
            out.write(json.dumps({"fen":rows[i]["fen"],"white_cp":int(cp)})+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="epoch_validation"},indent=2),flush=True)


if __name__=="__main__":
    main()
