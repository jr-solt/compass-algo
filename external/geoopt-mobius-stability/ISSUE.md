# `mobius_add` loses all accuracy near the ball boundary — cancellation-free denominator available

## Problem

For k<0, `_mobius_add` in `geoopt/manifolds/stereographic/math.py` computes

```python
denom = 1 - 2 * k * xy + k ** 2 * x2 * y2
return num / denom.clamp_min(1e-15)
```

When `x` and `y` are near the rim and roughly opposed (the regime of logmaps
between far-apart embedded points: deep hierarchies, HNN attention), the three
O(1) terms nearly cancel. Float64 then leaves an absolute error ~1e-16 on a
true value of order (1-|x|)^2, so the *relative* error explodes long before the
clamp engages — the clamp prevents division by zero but returns silently wrong
results. The code comment already derives that the denominator approaches zero;
this issue is about the accuracy loss on the way there.

Measured against a 60-digit mpmath reference (float64, k=-1, near-antipodal
pair; script attached):

| 1-\|x\| | current form, rel err | factored form, rel err |
|---|---|---|
| 1e-02 | 3.9e-14 | 7.8e-15 |
| 1e-04 | 2.1e-09 | 3.8e-13 |
| 1e-06 | 1.1e-05 | 6.1e-11 |
| 1e-08 | **4.9e-01** | 1.7e-08 |

(The factored form's residual growth is the intrinsic conditioning of the
output w.r.t. float64-rounded *inputs* — it is optimal for the formula.)

## Fix

The denominator and the x-coefficient admit cancellation-free factorizations.
For any k (write the identity in k-form):

```
1 - 2k<x,y> + k^2 |x|^2 |y|^2  =  (-k)|x+y|^2 + (1 + k|x|^2)(1 + k|y|^2)
1 - 2k<x,y> - k|y|^2           =  (-k)|x+y|^2 + (1 + k|x|^2)
```

For k<0 every term on the right is nonnegative — no subtraction, full relative
accuracy to the rim, and the clamp becomes unnecessary for k<0 (for k>0 the
zeros are genuine antipodes, so keep the current branch):

```python
s = (x + y).pow(2).sum(dim=dim, keepdim=True)
dx = 1 + k * x2
dy = 1 + k * y2
num = (-k * s + dx) * x + dx * y
denom = -k * s + dx * dy
```

Both identities are verified by expanding the right-hand sides. Happy to open
a PR with this (gated on `k <= 0` via `torch.where`) plus a regression test
comparing against mpmath near the boundary.
