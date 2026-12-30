# BayesBench statistical methods

## Model and update

For each independently randomized arm, observe $s$ conversions from $n$ visitors.
One visitor contributes one binary outcome. Assume exchangeability within arm,
conditional independence, no interference, stable rates and comparable exposure.
With $p\sim\mathrm{Beta}(a,b)$, multiplying the prior density by the likelihood gives

$$
\pi(p\mid s,n)\propto p^{a-1}(1-p)^{b-1}p^s(1-p)^{n-s}.
$$

The posterior is Beta with shapes $A=a+s$ and $B=b+n-s$. For $T=A+B$,
its mean is $A/T$ and variance is $AB/[T^2(T+1)]$. These follow from
$E[p^j]=\mathrm{B}(A+j,B)/\mathrm{B}(A,B)$ for $j=1,2$.
SciPy evaluates the median and central 95% endpoints by numerical inversion.
The dashboard switches from densities to cumulative probabilities for singular endpoint densities.

A mean $m$ and effective count $t$ give shapes $mt,(1-m)t$. The posterior mean
weights the prior mean by $t/(n+t)$. Uniform (1,1), Jeffreys (½,½) and symmetric
(2,2) center at one half. Even a nominally weak prior can dominate a small
rare-event experiment. Check plausible outcomes before fitting. Specify arm-specific
priors using external evidence independent of the measurements. Do not use the
same sample to set a strong prior and again in the likelihood.

A/B sensitivity recomputes both arms under the three reference priors and the
chosen prior. Equal priors count once. Stable means the action agrees throughout,
some sensitivity means action changes but the direction stays the same, and high
sensitivity means action changes without a consistent direction. Finite simulation
noise still affects comparisons with a shared seed. Robustness reuses a single
difference vector over a finite threshold-by-margin grid. Neither exercise proves
stability for untested settings.

## Simulation and numerical checks

NumPy spawns separate PCG64 streams from a SeedSequence. Draw each rate independently
per replicate. Let $D=p_B-p_A$. The A/B engine estimates

- direction by the fraction with $D>0$ or $D<0$,
- meaningful gain and harm by $D>m$ and $D<-m$,
- practical equivalence by $|D|\le r$,
- regret of choosing A and B by the averages of $\max(D,0)$ and $\max(-D,0)$.

Regret includes zero on correct draws. The difference in regrets equals the
sample mean of D. Summary quantiles use linear interpolation. The difference
histogram focuses on the central 99.9% plus padding and divides counts by all
draws. The decision page gives analytical absolute uplift from posterior means
and a relative contrast $E[p_B]/E[p_A]-1$. This differs from the mean of
individual ratios, which can diverge. The display guard withholds the contrast
when A's lower limit falls below 0.0001. This cutoff is a display convention.

The basic rule checks equivalence first at threshold $c$, then selects a direction
only if its superiority reaches $c$ with lower estimated regret. Otherwise it asks
for data. Meaningful events can overlap equivalence when $m<r$. The utility rule
gives equivalence priority too, then requires both a meaningful directional
probability at least $c$ and supporting expected net value. A risk-neutral utility
optimum can differ from this conservative action.

For independent continuous rates the tie probability is zero. Finite precision
can cause ties. For two high-rate arms BayesBench compares failure draws in
reverse order to preserve tiny differences. The deterministic check evaluates

$$
P(B>A)=\int_0^1 f_B(x)F_A(x)\,dx
      =\int_0^1 F_A(F_B^{-1}(u))\,du.
$$

Breakpoints include quantiles of the other distribution mapped to the integration
scale. Adaptive quadrature also evaluates the reverse direction. Warnings,
nonfinite results, total estimated absolute error above $10^{-5}$ or complement
disagreement above $10^{-5}$ flag the result. These checks cannot certify relative
accuracy in rare tails. Rounded values of zero or one can hide tiny probabilities.
The simulation remains the source of A/B decisions.

For an indicator average $\hat q$ from $M$ independent draws, plug-in MCSE is
$\sqrt{\hat q(1-\hat q)/M}$. For regret and mean difference it is the sample SD
of contributions divided by $\sqrt M$. An observed boundary gives zero plug-in
error, so we also report two-sided 95% exact binomial (Clopper–Pearson) intervals
for selected simulation probabilities. These describe repeated simulation at
fixed data. They are pointwise and separate from credible intervals. Regret and
information values can also be underestimated if rare losses are unseen.
Use more draws and independent seeds for close decisions.

## Joint rankings

For $K$ arms, each joint draw contributes one complete ordering. Count the
number of arms strictly above each arm to obtain its rank minus one. Break
numerical rank ties with independent random priorities and count affected draws.
Column one of the resulting rank distribution gives best probabilities summing
to one. Pairwise events sharing a rate are dependent. Multiplying their marginal
probabilities would give incorrect joint results.

For row $i$ and column $j$, compute $P(p_i>p_j)$, $E[p_i-p_j]$,
$P(|p_i-p_j|\le r)$ and $E[(p_j-p_i)_+]$ from the same draws. A self-comparison
has zero strict superiority and unit equivalence. The heatmap omits its diagonal.
Overall regret is $E[\max_j p_j-p_i]$. Work scales as $O(MK^2)$, with chunks
of at most 32,768 replicates. The separate multi-arm view ranks conversion rates.
It makes no deployment decision or multiplicity guarantee.

## Utility and information

Let $H$ be a fixed deployment audience, $v$ the value per conversion and $C$
the one-time cost to deploy B. Subtracting A's utility leaves $U_A=0$ and
$U_B=HvD-C$. Choose the current utility optimum $d^*$ using analytical posterior
means. Expected incremental value is $Hv(E[p_B]-E[p_A])-C$. Opportunity loss for
action $i$ is $E[\max_j U_j-U_i]$. Thus

$$
\mathrm{EVPI}=E[\max_j U_j]-\max_j E[U_j]=E[\max_j U_j-U_{d^*}].
$$

Average the last expression over posterior draws. Only the current optimal action's
expected regret equals EVPI. For a balanced follow-up of $h$ new visitors per arm,
simulate independent beta-binomial counts $Y$ from the current posterior using
separate streams. For each simulated dataset compute $g(Y)=E[U_B\mid Y]$
analytically with updated means $(A_i+Y_i)/(A_i+B_i+h)$. By iterated expectation,

$$
\mathrm{EVSI}=E_Y[\max(0,g(Y))-{\bf1}_{d^*=B}g(Y)].
$$

This nonnegative estimator measures the benefit of being able to change decisions.
Ties retain A today and a future tie counts as no strict improvement. In theory
$0\le\mathrm{EVSI}\le\mathrm{EVPI}$. Independent simulation errors can violate
the ordering. Both are gross values with fixed deployment traffic, no delay
penalty and no experimentation cost. If sampling consumes deployment traffic,
the model must be revised. Net values are scenarios, never guaranteed revenue.

## Predictive counts

For $N$ new visitors, integrating the binomial likelihood over the posterior gives

$$
P(Y=k)={N\choose k}\frac{\mathrm B(A+k,B+N-k)}{\mathrm B(A,B)}.
$$

The implementation normalizes log masses computed by the adjacent ratio
$(N-k)(A+k)/[(k+1)(B+N-k-1)]$. This avoids subtracting large log beta terms.
The target tail sums masses from the target upward. The mean is $NA/(A+B)$.
Equal-tail discrete endpoints can cover more than 95%. The prior check replaces
posterior shapes with prior shapes. The predictive variance includes both
$E[Np(1-p)]$ and $\mathrm{Var}(Np)$, unlike a posterior rate interval. The tests
compare the full distribution with [SciPy's beta-binomial reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.betabinom.html).

## Planning and sequential looks

Planning conditions on specified fixed true rates. All challengers have the same
absolute uplift over control. Normalize weights and use largest remainders to
assign a whole daily visitor count to each arm, breaking equal remainders by
input order. Simulate independent binomial increments along each path through
up to ten looks from day one to the cap. For $K$ arms set $\epsilon=(1-c)/K$.
Compare the control's $1-\epsilon$ posterior quantile to each challenger's
$\epsilon$ quantile. Stop for success when any lower challenger bound exceeds
the control upper bound plus the minimum. By the union bound, simultaneous
coverage of these one-sided posterior bounds is at least $c$ at that look.
This is a conservative sufficient condition. It does not identify the best arm.

Report the fraction ever crossing by each look and average first crossing day,
using the cap for paths without success. Mean conversions at stop use only accrued
batches. At-look posterior SD and expected counts describe hypothetical full
continuation, including paths already stopped. These are scenario operating
characteristics, with no averaging over a design prior or formal error guarantee.

Sequential evidence instead replays the ordinary four-action A/B rule on real
cumulative data at user-provided looks. Apply the original prior once, with no
double counting of prior batches. The rule is a stopping heuristic. Repeated
looks have no automatic frequentist false-positive control.
