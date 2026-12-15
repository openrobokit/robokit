# Link Touch Cost

Unweighted residual and Jacobian for `src/robokit/costs/dense/link_touch_cost.py`.

## Residual

For link $\ell$ with collision spheres $i \in S_\ell$, centres $\mathbf{c}_{w,i}$ and radii $r_i$, let $d_i=\mathrm{SDF}(\mathbf{c}_{w,i})-r_i$. The residual is its closest sphere's gap:

$$
e_\ell=\min_{i\in S_\ell}|d_i|.
$$

It is zero once any one of the link's spheres touches the surface, so the link may rest on the scene with any of them.

`sqrt_abs` uses $\sqrt{|d_i|+\epsilon}$ in place of $|d_i|$.

## Jacobian

With $i^*$ the minimizing sphere, the row is that sphere's surface-distance row (the [scene collision term](scene_collision_cost.md)'s `surface_distance` penalty):

$$
J_{\ell j}
=
\mathrm{sign}(d_{i^*})\,
\mathbf{n}_{w,i^*}^\top
\frac{\partial\mathbf{c}_{w,i^*}}{\partial q_j}.
$$
