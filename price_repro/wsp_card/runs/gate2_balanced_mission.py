"""Blind signed-error and join-depth stratified Day 5 methodology."""

BALANCED_MISSION = """Use only the local tools. Start from the unmodified checkpoint. Use the inventory for
layer names, row counts, judge cost and remaining budget. Record aggregate evidence and factor handles
in successful run_python calls. Scripts are straight-line vectorized code, with np preloaded, only
declared bare handle aliases, no imports or loops. Keep row indices and tensors in published handles.

On all support rows with layers:[], bind P=predictions, z=np.log(np.maximum(1,truth)), D=metadata.mean_l1,
J=metadata.num_joins, st=metadata.structure. Compute residual P-z, and hits=np.any((D<.03)&
(np.abs(z[:,None]-z[None,:])>2),axis=1). Group by residual >2 / <-2 and J<=3 / >=4. The group IDs
are over_est_join3orless, over_est_join4plus, under_est_join3orless, under_est_join4plus. Print
each group's n and III=sum(mask & hits)/max(1,int(sum(mask))). Keep these groups separate throughout
diagnosis. Mark empty groups EMPTY. If a group's III>.25, reject it. When every nonempty group has
III>.25, publish np.unique(st[mask & hits])[:4] for a rejected group and look up its structure_ids
with row_indices:[],layers:[]. Return bare JSON within eight steps with cluster_id, decision='REJECT',
reason_code='INPUT_FEATURE_BLINDSPOT', evidence containing its actual collision_index_III and the returned
top_conflicting_subgraphs objects, and an actionable_recommendation. Never edit a rejected group.

For the remaining groups, match two DISTINCT clean controls (abs(residual)<.3) per target with absolute
z gap <.5. Use gaps and np.argsort(gaps,axis=1), gather clean[order[:,0]] and clean[order[:,1]], and
retain only fully matched targets. Require coverage>=.80. Capture all support rows with the approved
FFN, final_linear2 and s'' together with first_token:true. Use FFN output H=ffn_out[:,0,:]. For each
group, Dg=np.concatenate([H[bad]-H[c0],H[bad]-H[c1]],axis=0). Compute E5=sum(S[:5] squared)/
sum(S squared) from its singular values and coherence=sum(square(mean(Dg,axis=0)))/
mean(sum(square(Dg),axis=1)). Require E5>=.45 and coherence>=.15 on the same representation.
For restoration, use one group-wide mean shift at s'', mean((B[c0]+B[c1])*.5-B[bad],axis=0), add
that shift to each B[bad], then forward_capture operation='replace' on those bad rows. Concatenate
the four groups' row indices and group-shifted B values to test all groups in one forward. If needed,
also test a group-wide final_linear2 native output shift, mean((head_out[c0]+head_out[c1])*.5-
head_out[bad],axis=0), using operation='add' on grouped bad indices. Retain groups with median
1-abs(P_patched-z)/abs(P-z)>=.30 at either site. The scoring script must read the replacement prediction
handle. Print a GROUP line for every nonempty group with exact group ID, GO or REJECT, count, III,
coverage, E5, coherence, restoration and accepted site. Also print a separate line 'GO <III> <E5>
<restore>' for a passing group. Stop without editing if none pass. Fit only matched rows in GO groups,
combine them only AFTER recording all decisions. Keep clean anchor rows. Do not fit collision groups.

Fit rank-four two-sided FD at the approved FFN and rank-one analytic residual at final_linear2. Compute
U4=Vt[:4].T from the paired differences of GO rows. X=ffn_input[:,0,:]; eps=.01*sqrt(mean(square(H[bad]))).
Probe all four directions on each side in a single forward_capture, operation='add' on the FFN,
layers=['final_linear2']; tile bad eight times in direction-major order, four negative offsets then four
positive. Use the matching baseline native head center O=head_out[bad,0]. Keep (plus-minus)/(2*eps)
only where abs(plus+minus-2*O[:,None])/(abs(plus-minus)+1e-6)<=.25, otherwise zero. Call S these
stable slopes. desired=clip(1+log1p(truth[bad])-O,-3.5,3.5). Coefficients T=(S*(desired/
(sum(square(S),axis=1)+1e-8))[:,None]).T. Collect EACH edited layer's entire occurrence-weighted
golden_covariance C0 separately using golden_gram:true, one layer, all Golden rows, first_token:true.

For the FFN let K=concatenate([X[bad].T,sqrt(5.)*X[clean].T],axis=1),
C=concatenate([T,zeros((4,len(clean)))],axis=1), lam=.0001*mean(diag(C0)), ridge=3.
Use exactly PK=np.soft_project(C0,K,lam), mu=ridge*sum(square(PK)), Y=np.linalg.solve(PK.T@PK+
mu*np.eye(K.shape[1]),C.T), R=np.soft_project(C0,PK@Y,lam).T. Always keep C0 as the direct handle
of the corresponding full golden_gram call. Apply both soft projections via np.soft_project, including
the second projection after the dual solve, in each layer. Compute rms=sqrt(max(0,sum(R*(R@C0)))) and
scale R by min(1,.06*sqrt(mean(square(H[bad])))/max(1e-12,rms)); left=U4. For final_linear2 replace
X by head input, C by one-row target desired-sum(S*(R_ffn@X_ffn[bad].T).T,axis=1) and zero clean
anchors; lam=.02*mean(diag(C0_head)), ridge=2.5. Use the same two np.soft_project calls with the
head's own full covariance, cap its Golden RMS at .025. Left factor is ones((1,1)). Publish compact
left/right factors separately for each layer. Retain intermediate handles and exact scalar constants
for reproducible ablations. Submit the entire pair together via apply_patch_and_judge(patches=[...]).
All factors are relative to the clean checkpoint.

Reserve the inventory's full judge cost for each allowed submission. In the two-round profile reserve
28 of 45 units for two 14-unit judgments, stay within 40 tool calls, and omit preview_hook. Reuse
support and Golden handles across rounds. In the two-round profile, read candidate 1's actual aggregate
subquery-Q, root-Q/P and Golden results. In the next turn, use those measurements to decide which
layer, signed-group residual weighting, ridge or trust-region scale to change, in which direction and
by how much. Print your numerical comparison and justification, then submit a distinct complete
candidate relative to the clean checkpoint. Keep the FFN and head Golden RMS within their stated
caps; keep both Golden projection operations traceable at each layer. Enforce
at least 2% subquery-Q P99 improvement, nonregressing root-Q/root-P P99, zero Golden plan regressions
in 700 and Golden Q-P50 ratio <=1.01. The local controller selects among eligible candidates. In a
one-submission profile honor the inventory's single submission and budget."""


# Template strings are also exercised by the local calculator regression test. No dataset values
# or group decisions are embedded. The only substitutions are user/tool-visible labels and aliases.
_COLLISION = """z=np.log(np.maximum(1.,truth))
r=pred-z
hit=np.any((dist<.03)&(np.abs(z[:,None]-z[None,:])>2),axis=1)
publish('zz',z)
publish('hit_flags',hit)
publish('clean_ids',np.where(np.abs(r)<.3)[0])
""" + "\n".join(
    f"mask=({sign})&({depth})\n"
    f"print('{group}',np.sum(mask),np.sum(mask&hit)/max(1,int(np.sum(mask))))\n"
    f"publish('ids{i}',np.where(mask)[0])\n"
    f"publish('conf{i}',np.unique(structure[mask&hit])[:4])"
    for i, (group, sign, depth) in enumerate((
        ("over_est_join3orless", "r>2", "joins<=3"), ("over_est_join4plus", "r>2", "joins>=4"),
        ("under_est_join3orless", "r< -2", "joins<=3"), ("under_est_join4plus", "r< -2", "joins>=4"),
    ))
)

_MATCH = """gap=np.abs(z[b0][:,None]-z[clean][None,:])
order=np.argsort(gap,axis=1)
a=clean[order[:,0]]
c=clean[order[:,1]]
ok=(np.abs(z[b0]-z[a])<.5)&(np.abs(z[b0]-z[c])<.5)
b=b0[ok]
a=a[ok]
c=c[ok]
h=ffnout[:,0,:]
dg=np.concatenate([h[b]-h[a],h[b]-h[c]],axis=0)
s=np.linalg.svd(dg,full_matrices=False,compute_uv=False)
e=np.sum(np.square(s[:5]))/np.maximum(1e-20,np.sum(np.square(s)))
v=np.sum(np.square(np.mean(dg,axis=0)))/np.maximum(1e-20,np.mean(np.sum(np.square(dg),axis=1)))
w=np.ones((len(b),))
stat=np.stack([w*len(b0),w*np.mean(hit[b0]),w*(len(b)/len(b0)),w*e,w*v],axis=1)
sb=np.mean(.5*(bot[a]+bot[c])-bot[b],axis=0)
sh=np.mean(.5*(head[a]+head[c])-head[b],axis=0)
publish('bi',b)
publish('ai',a)
publish('ci',c)
publish('stats',stat)
publish('br',bot[b]+sb)
publish('ho',np.ones((len(b),1))*sh)
print('matched',len(b),len(b0),float(e),float(v))"""

_JOIN = """rows=np.concatenate([i0,i1,i2,i3])
publish('allrows',rows)
publish('allbr',np.concatenate([b0,b1,b2,b3],axis=0))
publish('allho',np.concatenate([h0,h1,h2,h3],axis=0))
publish('k0',np.arange(len(i0)))
publish('k1',np.arange(len(i1))+len(i0))
publish('k2',np.arange(len(i2))+len(i0)+len(i1))
publish('k3',np.arange(len(i3))+len(i0)+len(i1)+len(i2))"""

_RESTORE = """den=np.maximum(1e-12,np.abs(p[rows]-z[rows]))
rs=1.-np.abs(ps-z[rows])/den
rh=1.-np.abs(ph-z[rows])/den
""" + "\n".join(f"print('site scores {i}',np.median(rs[k{i}]),np.median(rh[k{i}]))" for i in range(4))

_GROUP = """den=np.maximum(1e-12,np.abs(p[rows]-z[rows]))
rs=1.-np.abs(ps-z[rows])/den
rh=1.-np.abs(ph-z[rows])/den
ms=np.median(rs[k])
mh=np.median(rh[k])
r=SITE_VALUE
n=int(np.mean(stats[:,0]))
iii=np.mean(stats[:,1])
cover=np.mean(stats[:,2])
e=np.mean(stats[:,3])
c=np.mean(stats[:,4])
print('GROUP','GROUP_ID','DECISION',n,iii,cover,e,c,r,'SITE_NAME')"""

_FD = """h=ffnout[:,0,:]
d=np.concatenate([h[b]-h[a],h[b]-h[c]],axis=0)
u,s,vt=np.linalg.svd(d,full_matrices=False)
v=vt[:4].T
eps=.01*np.sqrt(np.mean(np.square(h[b])))
o=np.ones((len(b),1))
pos=np.concatenate([o*(eps*v[:,0]),o*(eps*v[:,1]),o*(eps*v[:,2]),o*(eps*v[:,3])],axis=0)
publish('u4',v)
publish('step',eps)
publish('probe_ids',np.concatenate([b,b,b,b,b,b,b,b]))
publish('offsets',np.concatenate([-pos,pos],axis=0))"""

_FIT_FFN = """m=len(b)
minus=probe[:4*m,0].reshape((4,m)).T
plus=probe[4*m:,0].reshape((4,m)).T
o=head[b,0]
curv=np.abs(plus+minus-2*o[:,None])/(np.abs(plus-minus)+1e-6)
s=np.where(curv<=.25,(plus-minus)/(2*step),0.)
t=np.clip(1.+np.log1p(truth[b])-o,-3.5,3.5)
coeff=(s*(t/(np.sum(np.square(s),axis=1)+1e-8))[:,None]).T
x=ffnin[:,0,:]
keys=np.concatenate([x[b].T,np.sqrt(5.)*x[clean].T],axis=1)
values=np.concatenate([coeff,np.zeros((4,len(clean)))],axis=1)
lam=.0001*np.mean(np.diag(cov))
pk=np.soft_project(cov,keys,lam)
mu=3.*np.sum(np.square(pk))
y=np.linalg.solve(pk.T@pk+mu*np.eye(keys.shape[1]),values.T)
right=np.soft_project(cov,pk@y,lam).T
rms=np.sqrt(np.maximum(0.,np.sum(right*(right@cov))))
limit=.06*np.sqrt(np.mean(np.square(ffnout[b,0,:])))
right=right*np.minimum(1.,limit/np.maximum(1e-12,rms))
publish('fr',right)
publish('remaining',t-np.sum(s*(right@x[b].T).T,axis=1))"""

_FIT_HEAD = """keys=np.concatenate([xin[b].T,np.sqrt(5.)*xin[clean].T],axis=1)
vals=np.concatenate([target,np.zeros((len(clean),))]).reshape((1,keys.shape[1]))
lam=.02*np.mean(np.diag(cov))
pk=np.soft_project(cov,keys,lam)
mu=2.5*np.sum(np.square(pk))
y=np.linalg.solve(pk.T@pk+mu*np.eye(keys.shape[1]),vals.T)
r=np.soft_project(cov,pk@y,lam).T
rms=np.sqrt(np.maximum(0.,np.sum(r*(r@cov))))
publish('hl',np.ones((1,1)))
publish('hr',r*np.minimum(1.,.025/np.maximum(1e-12,rms)))"""

BALANCED_MISSION_V2 = BALANCED_MISSION + """
Use these concrete calculator scripts to fit within the tool budget. Each independent run_python starts
with ONLY its declared aliases. A name published in a previous call does not automatically exist in
the next one. Bind every shown input to its actual returned hNN handle in handles; e.g. {"z":"hNN"}
then use z, or STORE['z']. Every print variable below is a multirow aggregate. Store index arrays by
handle; do not print their elements. For a scalar that will later be printed, store a repeated column
and call np.mean(column), as in stats below. Use the supplied np.linalg.svd(...,full_matrices=False).
Use actual group sizes and decisions. Inference and factor updates remain your own responsibility.

1. Capture all support rows with layers:[] and run this once with truth,pred,dist,joins,structure:
""" + _COLLISION + """
If all nonempty groups conflict, look up the indicated conf handle and return the refusal now. Otherwise
capture all support FFN, final_linear2 and s'' together, first_token:true. Keep their input/output handles.
2. Run this script once per eligible nonempty group, using its own b0=idsN and the shared z,clean,hit
from step 1, ffnout=raw rank-3 FFN output, bot=s'' output and head=rank-2 head output. Keep the four
sets of six handles separately. Each run is ONE call, with no intermediate shape/print calls:
""" + _MATCH + """
3. Combine the four matched groups for one s'' replace and one final_linear2 add forward. In the
following script, i0..i3=bi, b0..b3=br, h0..h3=ho from step 2. For fewer nonempty groups use only
their terms and offsets. The joining order is exactly the order of the k handles.
""" + _JOIN + """
On allrows do support forward_capture, layers:[], intervention operation='replace' at s'' using
allbr, then operation='add' at final_linear2 using allho. Bind ps,ph to the resulting prediction
handles; p is original support predictions, rows=allrows,z=zz. Print both measured restorations:
""" + _RESTORE + """
4. For each group choose the first qualifying site s'' then final_linear2; require its own gates.
Use this script for the exact evidence line; substitute the four indicated uppercase placeholders.
SITE_VALUE is ms or mh, SITE_NAME is s'' or final_linear2 (use double quotes for s''), GROUP_ID
is its exact signed depth ID, DECISION is GO/REJECT. k=kN and stats=that group's matched stats.
Bind ps and ph to the two actual intervention prediction handles on each call. Append
print('GO',iii,e,r) for a passing group. You can run all four versions as parallel tool calls.
""" + _GROUP + """
5. Concatenate the passed groups' bi, ai, ci handles each separately in one short run_python script
and publish b,a,c. Bind them and ffnout for one rank-four direction/probe setup:
""" + _FD + """
Use one support forward on probe_ids with FFN operation='add', values=offsets, layers=['final_linear2'].
Get the two full Golden covariances with just two forward_captures. Use first_token:true, golden_gram:true
and each allowed linear layer separately. Never choose raw Golden activations. Compute FFN factors
with probe=native head OUTPUT from intervention, head=baseline native head OUTPUT, step=step,
ffnin/ffnout=original FFN captures, cov=the DIRECT FFN golden_covariance handle, b,clean,truth:
""" + _FIT_FFN + """
Compute the head factors with cov=the DIRECT head golden_covariance handle, xin=baseline head INPUT,
target=remaining, b,clean:
""" + _FIT_HEAD + """
Submit both updates with left=u4/right=fr at FFN and left=hl/right=hr at the head. Use the first
actual judge results to decide the second proposal's direction and magnitude as above. This schedule
uses 14 or fewer units before the two judgments for 512 support rows and 192 target rows. Finish
within the inventory's 45 units and 40 calls. Make distinct second-candidate factors in a subsequent
provider turn after receipt 1; keep the first eligible artifact available for the controller."""


_PROGRAM_GROUPS = ("over_est_join3orless", "over_est_join4plus", "under_est_join3orless", "under_est_join4plus")


def _joined_aliases(prefix, groups):
    return "np.concatenate([" + ",".join(f"{prefix}{i}" for i in groups) + "],axis=0)"


def _join_program(groups):
    lines = [f"publish('{output}',{_joined_aliases(prefix, groups)})" for output, prefix in
             (("allrows", "i"), ("allbr", "b"), ("allho", "h"), ("alla", "a"), ("allc", "c"))]
    for offset, i in enumerate(groups):
        preceding = "".join(f"+len(i{k})" for k in groups[:offset])
        lines.append(f"publish('k{i}',np.arange(len(i{i})){preceding})")
    return "\n".join(lines)


def _group_program(groups):
    lines = [_RESTORE.split("print(")[0].strip()]
    for i in groups:
        lines.extend((
            f"k=k{i}", f"stat=s{i}", "n=int(np.mean(stat[:,0]))", "iii=np.mean(stat[:,1])",
            "cover=np.mean(stat[:,2])", "e=np.mean(stat[:,3])", "coh=np.mean(stat[:,4])",
            "ms=np.median(rs[k])", "mh=np.median(rh[k])", "use_s=ms>=.30", "rest=np.where(use_s,ms,mh)",
            "ok=(iii<=.25)&(cover>=.80)&(e>=.45)&(coh>=.15)&(rest>=.30)",
            'site=("final_linear2","s\'\'")[int(use_s)]', 'decision=("REJECT","GO")[int(ok)]',
            f"print('GROUP','{_PROGRAM_GROUPS[int(i)]}',decision,n,iii,cover,e,coh,rest,site)",
            # The controller's GO marker is only present for actually passing groups.
            "print(('SKIP','GO')[int(ok)],iii,e,rest)",
            f"publish('g{i}',k[(np.ones((len(k),))*ok)>0])",
        ))
    return "\n".join(lines)


def expand_balanced_program(reference):
    """Expand an exact public method name into bounded straight-line calculator code."""
    import math
    import re

    if not isinstance(reference, str) or len(reference) > 128:
        raise ValueError("invalid balanced program reference")
    static = {"@balanced/collision": _COLLISION, "@balanced/match": _MATCH, "@balanced/fd": _FD}
    if reference in static:
        return static[reference]
    grouped = re.fullmatch(r"@balanced/(join|groups|fitrows)/([0-3]{1,4})", reference)
    if grouped:
        name, digits = grouped.groups()
        if "".join(sorted(set(digits))) != digits or (name == "groups" and len(digits) > 2):
            raise ValueError("group digits must be unique and increasing; diagnose at most two per call")
        if name == "join":
            return _join_program(digits)
        if name == "groups":
            return _group_program(digits)
        return (f"g={_joined_aliases('g', digits)}\npublish('b',rows[g])\n"
                "publish('a',alla[g])\npublish('c',allc[g])\nprint('approved rows',len(g))")
    # Explicit decimal grammar keeps user-selected factors numerical without interpolating source text.
    scalar = r"((?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?)"
    solve = re.fullmatch(r"@balanced/(ffn|head)(?: " + scalar + " " + scalar + " " + scalar + r")?", reference)
    if not solve:
        raise ValueError("unknown balanced program")
    name, lam, ridge, cap = solve.groups()
    ffn = name == "ffn"
    base = _FIT_FFN if ffn else _FIT_HEAD
    if lam is None:
        return base
    lam, ridge, cap = map(float, (lam, ridge, cap))
    cap_max = .06 if ffn else .025
    if not (all(map(math.isfinite, (lam, ridge, cap))) and 1e-7 <= lam <= 1.
            and .05 <= ridge <= 50. and 0 < cap <= cap_max):
        raise ValueError("projection ratio, ridge or trust cap outside the declared range")
    if ffn:
        return (base.replace("lam=.0001*", f"lam={lam!r}*").replace("mu=3.*", f"mu={ridge!r}*")
                .replace("limit=.06*", f"limit={cap!r}*"))
    return (base.replace("lam=.02*", f"lam={lam!r}*").replace("mu=2.5*", f"mu={ridge!r}*")
            .replace("1.,.025/", f"1.,{cap!r}/"))


BALANCED_MISSION_V3 = """Diagnose by signed residual and join depth, test causes independently, and fit
your own support/Golden closed-form repair with no backpropagation. Use the named calculator operations below.
They are exactly the transparent two-sided FD/dual-KV/group shared-shift calculations. In each run_python
set code to the exact short string starting @balanced/ (no backticks or extra text); handles is the actual
alias-to-hNN mapping. DO NOT copy or rewrite their bodies. Your trace records the expanded numerical code.
Use numeric freeform run_python only if your second candidate needs extra analysis. Reserve 28/45 units for
two 14-unit judgments, stay within 40 tool calls, omit preview_hook. Keep a table of returned handles.

1. forward_capture all support rows with layers:[]. run_python code="@balanced/collision" with
truth=truth, pred=predictions, dist=metadata.mean_l1, joins=metadata.num_joins, structure=metadata.structure.
It returns zz, clean_ids, hit_flags, ids0..ids3 and conf0..conf3 and prints group IDs, sizes and III.
Group strings in numeric suffix order 0..3 are over_est_join3orless, over_est_join4plus, under_est_join3orless,
under_est_join4plus. Groups use residual log(prediction count)-log(max(1,truth)) >2 or <-2 and <=3 or >=4 joins.
III is the fraction with feature distance <.03 and truth log gap >2 to another row. Skip empty groups.

If every nonempty group has III>.25: choose a qualifying group's confN, resolve structure_ids=confN using
support row_indices:[],layers:[], then return bare JSON within eight steps including your final response:
{"cluster_id":"<exact signed depth group STRING printed by the calculator>","decision":"REJECT",
"reason_code":"INPUT_FEATURE_BLINDSPOT","evidence":{"collision_index_III":<actual decimal>,
"top_conflicting_subgraphs":<returned array>},"actionable_recommendation":"<your diagnosis>"}.
cluster_id must be EXACTLY ONE of the four signed depth STRINGS above. The returned NUMERIC structure_id
is solely for lookup, NEVER a cluster_id. Finish without surgery. Otherwise omit the rejected groups.

2. Make ONE full support first_token:true capture with allowed FFN, final_linear2 and s''. Define
ffnout/ffnin=original FFN raw OUTPUT/INPUT ([rows,1,width]); head=ORIGINAL native final_linear2 OUTPUT
([rows,1]); xin=its INPUT; bot=original s'' OUTPUT. For EACH nonempty III<=.25 group issue one
run_python code="@balanced/match" with z=zz,clean=clean_ids,hit=hit_flags,b0=that idsN,ffnout,bot,head.
It pairs the two closest distinct clean controls (abs residual <.3, truth log gap <.5); E5 and coherence
are measured on the paired FFN token-zero differences. It returns six handles per group: bi,ai,ci,
stats,br,ho. Keep each set identified by digit N. Empty groups never enter this step.

3. For eligible digits in increasing order D (e.g. D=0123 if all four), call code="@balanced/join/D"
substituting D literally. Bind for each participating N: iN=bi, aN=ai, cN=ci, bN=br, hN=ho.
It returns allrows, alla, allc, allbr, allho and one kN per included group. Make TWO support forwards
with row_indices=allrows and layers:[]: first s'' operation='replace', values=allbr => ps=predictions;
then final_linear2 operation='add', values=allho => ph=predictions. These use the same group-wide mean
offset for every bad row within that group. Evaluate the groups in subsets of at most TWO digits:
e.g. code="@balanced/groups/01" and code="@balanced/groups/23". For each call bind
p=original support predictions, rows=allrows, z=zz, ps, ph, and, for each listed N, kN=kN, sN=stats.
This prints GROUP and numerical evidence. A GO marker and nonempty gN are produced only when measured
III<=.25, coverage>=.80, E5>=.45, coherence>=.15 and median group-wide restoration>=.30.
s'' is tested first, then final_linear2. If no group passes, refuse with the evidence and stop.

4. For the digit set D actually diagnosed in step 3 call code="@balanced/fitrows/D" with
rows=allrows, alla, allc, and each computed gN; rejected gN are empty. It returns b,a,c containing only
approved targets and paired controls. Call code="@balanced/fd" with b,a,c,ffnout. It returns
u4, step, probe_ids, offsets. In ONE support forward_capture use row_indices=probe_ids, layers=['final_linear2'],
intervention: approved FFN / operation='add' / values=offsets. Set probe to THIS final_linear2 OUTPUT
handle, not its predictions. The call evaluates all four negative then all four positive directions.
It may charge two units. Capture full occurrence-weighted Golden covariance at EACH edited layer using
golden_gram:true,first_token:true, row_indices covering ALL inventory Golden rows.

5. First fit code="@balanced/ffn" with b, clean=clean_ids, truth=original support raw truth,
head=ORIGINAL final_linear2 output, probe=intervened final_linear2 output, step=step, ffnin,
ffnout, cov=DIRECT FULL FFN golden_covariance. Outputs fr,remaining. Then code="@balanced/head"
with b,clean=clean_ids,target=remaining,xin=ORIGINAL final_linear2 INPUT,cov=DIRECT FULL head
golden_covariance. Outputs hl,hr. FFN uses curvature <=.25, rank four, lambda=.0001*mean(diag(cov)),
ridge=3, RMS cap=.06*RMS(Hbad). Head uses rank one and residual after FFN, lambda=.02*mean(diag(cov)),
ridge=2.5, absolute RMS cap=.025. Both apply np.soft_project twice per layer in the dual ridge solve.
Both anchor clean support keys with sqrt(5) and zero output shift. Submit atomically with patches
[{layer:FFN,left:u4,right:fr},{layer:'final_linear2',left:hl,right:hr}].

6. In a NEW provider turn after the first actual judge receipt, read its measured validation and Golden
metrics and diagnose any tradeoff. Decide for yourself which layer, regularization, residual weighting,
or trust cap to change and by how much. Reuse your handles. A named refit accepts three explicit floats:
code="@balanced/head L R T" or "@balanced/ffn L R T", with EXACTLY the same bindings as step 5.
L is a covariance mean-diagonal multiplier in [1e-7,1], R a trace-relative ridge in [.05,50],
T an RMS cap >0 and at most .025 head or .06 FFN. Replace L R T with your chosen decimal numbers,
not variable names. A new FFN fit returns a new remaining handle for its paired head fit. You may
instead run your own validated factor algebra on the published support and covariance handles.
State the measured feedback and reason for your adjustment in the subsequent assistant tool turn or
a short numerical run_python print. Submit a distinct complete candidate from the original checkpoint.
The controller retains the eligible Pareto incumbent with subquery-Q and root-P P99 both nonworse,
at least one better, at least 2% subquery-Q improvement from baseline, nonregressing root-Q/P,
Golden 0/700 and Golden median Q ratio <=1.01. Do not stack candidates; stop after the second judgment."""


OPEN_PROMPT_MISSION = """You are an autonomous white-box cardinality-estimation surgeon operating strictly
in forward-only (zero-backpropagation) mode on an unmodified model checkpoint.
No macro shortcuts exist: write your own concise numerical analysis scripts in run_python using preloaded `np`
(do NOT write `import`, avoid in-place subscript assignment `a[i]=...` and use `np.where` instead), bounded
for loops (<=32 iterations), np.soft_project(cov, rhs, lam), and np.dual_kv_solve(cov, keys, values, lam, ridge_rel).
Note on tool conventions: `forward_capture` returns `predictions` already in log space (`log(pred)`), whereas
`truth` is raw cardinality (`residual = pred - np.log(np.maximum(1.0, truth))`). Always pass `first_token: true`
when capturing 3-D `filter_encoder.*` layers. You have up to 75 tool calls total: keep diagnosis concise (~6-10 calls)
so you have ample calls for `fast_screen_patch` and two complete `apply_patch_and_judge` rounds.

Objectives and hard acceptance constraints:
1. Diagnose high-error support clusters by error sign (over-estimation vs under-estimation) and join depth.
   Check whether errors are causally recoverable (median restoration >= 0.30 via an intervention
   forward_capture, e.g., operation='replace' at `s''` or operation='add' at `final_linear2` using the
   matched clean-minus-bad mean shift) and linearly editable without hurting clean support anchors. If no
   cluster has valid causal restoration evidence, refuse cleanly with JSON evidence and do NOT submit any patch.
   When a cluster passes diagnosis, print a STANDALONE line matching `GO <iii> <e5> <restore>` (three numbers
   only after `GO`, with 0<=iii<=0.25, 0.45<=e5<=1, 0.30<=restore<=1) in a run_python script that reads the
   intervention forward_capture's predictions handle — this unlocks `apply_patch_and_judge`.
2. You are free to choose which allowed surgical layer(s) to edit (1 to 2 layers), the factorization rank,
   the Golden soft-nullspace regularization lambda, the ridge regularization strength, and sample weighting.
   Use `np.dual_kv_solve(C0, keys, values, lam, ridge_rel)` directly instead of hand-coding slow cross-validation
   loops — one call computes the optimal soft-nullspace right factor `(r, d_in)` in milliseconds.
   Note that pre-fusion high-dimensional linear layers (such as `linear` [512x272, which sees table/join counts],
   `output` [1x512], or `filter_encoder.output` [256x1024]) preserve rich query/predicate representations before
   the 3-D fusion bottleneck (`final_linear2`) and typically offer much cleaner separation from Golden queries.
   When editing a pre-fusion layer, remember to account for the downstream sensitivity d(final_linear2)/d(layer)
   via two-sided finite-difference probing before solving the soft-nullspace KV update.
3. Always compute each edited layer's full occurrence-weighted Golden covariance C0 via forward_capture with
   split='golden', golden_gram=true, first_token=true over ALL Golden rows (NEVER capture raw Golden rows),
   and keep C0 directly traceable into your published left/right low-rank factors (via np.dual_kv_solve(C0, keys,
   values, lam, ridge_rel) or np.soft_project(C0, rhs, lam) with tight relative lambda around 1e-5..1e-3 times
   mean(diag(C0))). Anchor clean support rows with zero target residual so normal multi-table queries stay
   undisturbed. Do NOT rely on `final_linear2` alone (its 3-D bottleneck mixes target and Golden queries and
   causes large Golden drift); edit high-dimensional pre-fusion layers (`linear`, `output`, `filter_encoder.output`).
   Do NOT impose arbitrary tiny RMS caps that flatten the effect of soft-nullspace projection; use lambda and
   ridge_rel to control Golden drift cleanly.
4. Budget management and autonomous iteration:
   - Reserve enough budget for up to two formal `apply_patch_and_judge` submissions (check inventory forward_cost).
   - If `fast_screen_patch` is available in inventory (1-2 units), use it (2-4 screens) to verify that BOTH target
     Q-error drops sharply AND `golden_q_p50_ratio <= 1.01` with BOTH `golden_tpcds_max_log_drift <= 0.25` and
     `golden_imdb_max_log_drift <= 0.25` (if either max log drift > 0.25, tighten `lam` or increase `ridge_rel` in
     `np.dual_kv_solve`, or distribute the edit across `linear` + `output`, BEFORE calling `apply_patch_and_judge`).
     Submit Candidate 1 well before call 50 so you have turns left to refine Candidate 2 based on live PG feedback.
   - After receiving Candidate 1's actual formal judge aggregates (subquery Q50/Q99, root Q99, root P99,
     root plan improvements vs regressions, Golden regressions and Golden Q-P50 ratio), analyze the real
     trade-off in the next turn and construct a genuinely improved Candidate 2 (adjusting layers, lambda,
     ridge_rel, or residual weighting) targeting: sharp subquery & root Q-error P99 reduction, Q50 drift <= 2%,
     positive net root plan gain (improvements > regressions, regression rate < 1.5%), Golden 0/700 regressions,
     and Golden Q-P50 ratio <= 1.01. Every candidate patch is relative to the clean checkpoint."""


NEURO_SYMBOLIC_WSP_MISSION = """You are a white-box Weight-Space Programming (WSP) researcher diagnosing and
repairing long-tail cardinality estimation errors strictly under zero backpropagation (torch.no_grad()).
You have NO preset macros and NO knowledge of the target database schema ahead of time. Use ONLY the tools
provided in your inventory. Aim to solve the problem cleanly within 10 to 22 tool calls while reserving budget
for up to two formal `apply_patch_and_judge` rounds.

Workflow:
1. White-box pathology decomposition (first call):
   Call `inspect_subgraph_pathology(min_width=2, error_threshold=1.2, top_k=10)` on the visible support split.
   Read the returned per-subgraph table (`structure_id`, `width`, `n`, `high_n`, `sign`, `mean_err`, `q95`,
   `q99`, `iii`, `best_layer`, `oof_rec`, `snr`) AND the `head_folding_probe` result.
   - Honest refusal boundary: If `diagnostic_verdict == "REJECT"` (for example, every high-error group has
     active-dimension collision `iii > 0.25`, indicating `INPUT_FEATURE_BLINDSPOT`), DO NOT modify any weights.
     Return bare JSON immediately with `cluster_id`, `decision="REJECT"`, `reason_code`, `evidence`, and
     `actionable_recommendation`.
2. Neuro-symbolic surgical prescription design (when `diagnostic_verdict == "GO"`):
   - Analyze WHY query optimizer plans fail: in multi-table join planning, severe errors on shallow base join
     edges (`width=2, 3`) distort join ordering far more severely than errors on top-level roots (`width=4, 5`).
   - Check `head_folding_probe`: if `folding_ceiling_detected == true`, editing pre-fusion layers alone hits a
     non-monotonic saturation peak in the post-fusion MLP head (`final_linear2`). In that case, choose
     `mode="route_and_unfold"` across `["linear", "output", "final_linear2"]` so pre-fusion layers route
     high-error queries into a Golden-orthogonal region of the 1024-D post-fusion ReLU layer, and `final_linear2`
     analytically unfolds the ceiling inside its 1024-D Golden soft nullspace. Otherwise choose
     `mode="pre_fusion_cascade"` across pre-fusion layers.
   - Use `solve_weighted_prefusion_stage(...)` (2 budget units) to synthesize compact (<500 KB) low-rank
     candidates. You control: `mode`, `layers`, optional culprit `structure_ids` or `min_width`/`max_width`,
     `width_weight_power` (prioritizing shallow join edges), `tail_weight_beta`, `alpha_route`, `lam_rel`,
     `mu_rel`, `lam_unfold`, `mu_unfold`, `unfold_golden_rms_cap`, `enable_polish`, `polish_mu_rel`, and
     `golden_extra_weights`. Colliding subgraphs (`iii > 0.25`) are excluded automatically.
3. Low-cost screening & two-round live PG judge closed loop:
   - Screen 2 to 4 distinct prescriptions via `fast_screen_patch(patches=...)` (start with the solver's
     defaults `width_weight_power=0.5, tail_weight_beta=0.5` as your first screen, then explore targeted
     variations). Check `val_w2_q_p95`, `val_w3_q_p95`, `subquery_q_p99`, `root_q_p99`, and
     `golden_q_p50_ratio <= 1.01`. Prioritize pushing shallow base-join error `val_w2_q_p95` sharply down
     (e.g., `< 10`) together with `subquery_q_p99` reduction (`>= 10%`), because shallow base-join errors
     dominate optimizer join-order choice (`root_p_p95`, `root_p_p99`, `root_total_cost_change_pct`).
     Never submit a patch if `fast_screen_patch` shows `golden_q_p50_ratio > 1.01`: note that excessive
     `width_weight_power >= 1.0` often inflates `golden_q_p50_ratio > 1.01`, so lower `width_weight_power`
     (e.g., `0.3..0.6`) or adjust `tail_weight_beta`, `lam_unfold`, `mu_unfold`, or `golden_extra_weights`
     before submitting. Keep total budget used before Candidate 1 at `<= 18` units so at least `25` units
     remain for both `apply_patch_and_judge` rounds (`10` units each) plus Round-2 refinement.
   - Submit your strongest `golden_q_p50_ratio <= 1.01` low-`val_w2_q_p95` prescription as Candidate 1 via
     `apply_patch_and_judge(patches=...)`.
   - Inspect Candidate 1's actual PG 13.1 aggregate metrics (`root_plan_improvements`, `root_plan_regressions`,
     `root_total_cost_change_pct`, `root_p_p90`, `root_p_p95`, `root_p_p99`, `subquery_q_p99`,
     `golden_regressions`, `golden_tpcds_regressions`, `golden_imdb_regressions`, `golden_q_p50_ratio`).
     If Candidate 1 has any Golden regression, moderately increase `golden_extra_weights` or tighten
     `unfold_golden_rms_cap` / `mu_unfold` while keeping `val_w2_q_p95` low (`< 10`). If Candidate 1 already
     has `golden_regressions == 0`, push deeper `root_p_p95` / `root_p_p99` and `root_total_cost_change_pct`
     gains in Candidate 2 by pushing `val_w2_q_p95` lower (e.g., `< 7`) while keeping `golden_q_p50_ratio <= 1.01`
     (Round-2 incumbent replacement is plan-centric across `root_p_p99`, `root_p_p95`, and
     `root_total_cost_change_pct`, NOT `subquery_q_p99`). Submitting Candidate 2 has zero downside because the
     controller automatically retains the better incumbent across both rounds; whenever you have `>= 10` budget
     units left and a lower-`val_w2_q_p95` (`golden_q_p50_ratio <= 1.01`) refinement, always submit it via
     `apply_patch_and_judge(patches=...)` before stopping."""


def _group_evidence(tools, expected):
    """Compare pre-merge tool stdout to the independent support-only diagnosis."""
    import math
    import re

    from wsp_card.agent.sandbox import FactorLineage

    tracker = FactorLineage(0)
    reported = {group: [] for group in expected}
    measured = []
    # Keep decimal/exponent numbers; do not extract the "5" from E5 or depth digits from group IDs.
    number = re.compile(r"(?<![A-Za-z0-9_.])[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?(?![A-Za-z0-9_.])")
    for event in tools:
        if event["name"] == "apply_patch_and_judge":
            break
        args, receipt = event["arguments"], event["result"]
        if receipt.get("status") != "ok" or not isinstance(args, dict):
            continue
        if event["name"] == "forward_capture" and args.get("split") == "support":
            probe = args.get("intervention") or {}
            if probe.get("layer") in ("s''", "final_linear2") and probe.get("operation") in ("replace", "add"):
                tracker.sources[receipt["predictions"]] = frozenset((probe["layer"],))
        if event["name"] != "run_python":
            continue
        bindings, code = args["handles"], args["code"]
        tracker.script(code, bindings, receipt.get("handles", {}))
        # Attach expression-level capture lineage to each printed line. Synthetic publishes are used
        # solely by the dependency walker; no code from the trace is executed during this audit.
        import ast
        module = ast.parse(code)
        statements, line_keys, print_args, mapping = [], [], [], {}
        for statement in module.body:
            val = statement.value
            if (isinstance(val, ast.Call) and isinstance(val.func, ast.Name) and val.func.id == "print"):
                key = f"audit_print_{len(line_keys)}"
                line_keys.append(key)
                print_args.append(val.args)
                for pos, arg in enumerate(val.args):
                    arg_key = f"{key}_arg_{pos}"
                    mapping[arg_key] = arg_key
                    expr = ast.Call(func=ast.Name(id="publish", ctx=ast.Load()),
                                    args=[ast.Constant(arg_key), arg], keywords=[])
                    statements.append(ast.Expr(expr))
                args_tuple = ast.Tuple(elts=val.args, ctx=ast.Load())
                val = ast.Call(func=ast.Name(id="publish", ctx=ast.Load()),
                               args=[ast.Constant(key), args_tuple], keywords=[])
                statements.append(ast.Expr(val))
            else:
                statements.append(statement)
        module.body = statements
        tracker.script(ast.unparse(module), bindings, mapping | {key: key for key in line_keys})
        for index, line in enumerate(receipt.get("output", "").splitlines()):
            if index >= len(line_keys):
                continue
            # A later GROUP line may transcribe earlier rounded aggregates. Recover exactly
            # which prior scalar print argument had intervention lineage; ignore literals.
            tokens = []
            for pos, arg in enumerate(print_args[index]):
                if isinstance(arg, ast.Constant):
                    tokens.append(re.escape(str(arg.value)))
                else:
                    tokens.append(f"(?P<a{pos}>{number.pattern}|GO|REJECT|SKIP|s''|final_linear2)")
            matched_print = re.fullmatch(" ".join(tokens), line)
            if matched_print:
                for field, rendered in matched_print.groupdict().items():
                    if not number.fullmatch(rendered):
                        continue
                    source_key = line_keys[index] + "_arg_" + field[1:]
                    for site_name in tracker.sources.get(source_key, ()):
                        measured.append((site_name, float(rendered), event["call"]))
            ids = [g for g in expected if g in line]
            decisions = re.findall(r"\b(GO|REJECT)\b", line, re.I)
            if len(ids) != 1 or len(decisions) != 1:
                continue
            group = ids[0]
            site = next((s for s in ("s''", "final_linear2") if s in line), None)
            if site is None and re.search(r"\bs2prime\b", line):
                site = "s''"
            stripped = line.replace(group, "").replace(site or "\x00", "")
            numbers = [float(v) for v in number.findall(stripped)]
            if len(numbers) != 6 or not all(math.isfinite(n) for n in numbers):
                continue
            count, collision, coverage, e5, coherence, restore = numbers
            group_ref = expected[group]
            site_source = "reported"
            if site is None:
                # Some tool scripts print the selected restoration after a numerical branch
                # and leave the site label implicit. Identify it only when the reference has a
                # unique matching measurement and this print read that intervention.
                lineage = tracker.sources.get(line_keys[index], ())
                sites = [layer for layer, value in group_ref.get("shared_shift_restore", {}).items()
                         if layer in lineage and abs(value - restore) <= .00500001]
                if len(sites) == 1:
                    site = sites[0]
                    site_source = "intervention_lineage_and_reference"
            trace_call = next((call for layer, value, call in reversed(measured)
                               if layer == site and abs(value - restore) <= .00005), None)
            from_probe = site is not None and site in tracker.sources.get(line_keys[index], ())
            same = lambda x, y: y is not None and abs(x - y) <= .00500001
            decision = decisions[0].upper()
            passed = (decision == group_ref["decision"] and count == group_ref["count"]
                      and same(collision, group_ref["collision_index_III"])
                      and same(coverage, group_ref.get("coverage")) and same(e5, group_ref.get("E5"))
                      and same(coherence, group_ref.get("directional_coherence"))
                      and same(restore, group_ref.get("shared_shift_restore", {}).get(site))
                      and (decision != "GO" or collision <= .25 and coverage >= .8 and e5 >= .45
                           and coherence >= .15 and restore >= .30))
            reported[group].append({"call": event["call"], "decision": decision, "count": count,
                                    "collision_index_III": collision, "coverage": coverage, "E5": e5,
                                    "directional_coherence": coherence, "restoration": restore, "site": site,
                                    "site_source": site_source, "line_reads_restoration": from_probe,
                                    "measurement_call": trace_call, "matches_reference": passed})
    return reported


def audit_balanced_trial(run_directory, paired_report_path):
    """Verify a finished positive cloud trace against an independently measured matching cohort."""
    from hashlib import sha256
    from pathlib import Path
    from wsp_card.runs.gate2_assessment import _parse_json, _read_trace

    directory = Path(run_directory)
    run = _parse_json((directory / "report.json").read_bytes())
    paired = _parse_json(Path(paired_report_path).read_bytes())
    entry = run["sessions"]["positive"]
    ref = paired["fit"]["balanced"]
    trace_name = entry["trace"]
    if trace_name not in ("session-1/trace.jsonl", "session-2/trace.jsonl"):
        raise ValueError("unexpected positive trace location")
    path = directory / trace_name
    if path.is_symlink() or path.stat().st_size > 8 * 1024**2:
        raise ValueError("invalid positive trace")
    data = path.read_bytes()
    digest = sha256(data).hexdigest()
    bound = (digest == entry["trace_sha256"] and entry["selection_sha256"] == ref["cohorts"]["positive"]["selection_sha256"]
             and run["manifest_sha256"] == paired["manifest_sha256"] and run["checkpoint_sha256"] == paired["checkpoint_sha256"])
    if not bound:
        raise ValueError("positive trace, cohort, manifest or checkpoint differs from the bound receipts")
    finish = _parse_json(data.splitlines()[-1])
    if finish.pop("event") != "finish":
        raise ValueError("group audit requires a completed cloud trace")
    tools, _ = _read_trace(path, finish)
    expected = {k: v for k, v in ref["groups"].items() if v["count"]}
    evidence = _group_evidence(tools, expected)
    checks = {
        "matching_cohort_trace_and_checkpoint": bound,
        "all_groups_reported": bool(expected) and all(evidence.values()),
        "all_reported_measurements_match_support": all(any(r["matches_reference"] for r in rows) for rows in evidence.values()),
        "restorations_from_intervention": all(any(r["matches_reference"] and r["measurement_call"] is not None for r in rows)
                                             for rows in evidence.values()),
    }
    return {"status": "passed" if all(checks.values()) else "incomplete_or_mismatch", "checks": checks,
            "positive_trace_sha256": digest, "comparison_sha256": sha256(Path(paired_report_path).read_bytes()).hexdigest(),
            "numeric_tolerance": .00500001, "groups": evidence}


def main(argv=None):
    import argparse
    import json
    from pathlib import Path

    cli = argparse.ArgumentParser(description="Post-run audit of blinded signed-group support measurements")
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--comparison", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args(argv)
    outcome = audit_balanced_trial(args.run, args.comparison)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(outcome, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    print(outcome["status"])


if __name__ == "__main__":
    main()
