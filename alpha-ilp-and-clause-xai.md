# $\alpha$-ILP and Clause-Based XAI

## 1. Language and syntax

Write $\mathbb N$ for the positive integers and $[m]=\{1,\ldots,m\}$ for a nonnegative integer $m$, with $[0]=\varnothing$. For sets $Y$ and $Z$, write $Y^Z$ for the set of functions from $Z$ to $Y$.

A function-free typed language is specified by

$$
\mathcal L=\bigl(\Delta,(\mathcal U_\delta)_{\delta\in\Delta},
                         (\mathcal V_\delta)_{\delta\in\Delta},\Sigma\bigr),
$$

where $\Delta$ is a finite set of types, $\mathcal U_\delta$ is the finite set of constants of type $\delta$, $\mathcal V_\delta$ is an enumerated infinite set of variables of type $\delta$, and $\Sigma$ is a finite set of predicate symbols. The constant and variable sets are pairwise disjoint. Each $p\in\Sigma$ has arity $n_p\in\mathbb N$ and type signature $(\delta_{p,i})_{i\in[n_p]}$ in $\Delta^{[n_p]}$.

The terms of type $\delta$ form the set $\operatorname{Term}_\delta(\mathcal L)=\mathcal U_\delta\sqcup\mathcal V_\delta$. The set of all terms is $\operatorname{Term}(\mathcal L)=\bigsqcup_{\delta\in\Delta}\operatorname{Term}_\delta(\mathcal L)$. The well-typed atom expressions form the set

$$
\operatorname{Atom}(\mathcal L)=
\{p(t_1,\ldots,t_{n_p})\mid p\in\Sigma,\,
   t_i\in\operatorname{Term}_{\delta_{p,i}}(\mathcal L)
   \text{ for every }i\in[n_p]\}.
$$

For an atom $\eta$, let $\operatorname{var}(\eta)$ be the set of variables among its arguments. The ground atoms are

$$
\operatorname{GAtom}(\mathcal L)=
\{\eta\in\operatorname{Atom}(\mathcal L)\mid\operatorname{var}(\eta)=\varnothing\}.
$$

The set of clauses over $\mathcal L$ is

$$
\operatorname{Clause}(\mathcal L)=
\{(h\leftarrow\eta_1,\ldots,\eta_m)\mid
   m\in\mathbb N,\ h\in\operatorname{Atom}(\mathcal L),\
   (\eta_\ell)_{\ell\in[m]}\in\operatorname{Atom}(\mathcal L)^{[m]}\}.
$$

For $\rho=(h\leftarrow\eta_1,\ldots,\eta_m)$, $h$ is the head and $(\eta_\ell)_{\ell\in[m]}$ is the ordered body. The variables of $\rho$ are $\operatorname{var}(\rho)=\operatorname{var}(h)\cup\bigcup_{\ell\in[m]}\operatorname{var}(\eta_\ell)$.

For a finite set $V\subseteq\bigsqcup_{\delta\in\Delta}\mathcal V_\delta$, a substitution on $V$ is a map $\sigma\colon V\to\operatorname{Term}(\mathcal L)$ satisfying

$$
\sigma(V\cap\mathcal V_\delta)\subseteq\operatorname{Term}_\delta(\mathcal L)
\qquad\text{for every }\delta\in\Delta.
$$

This is the type-preservation condition. For any term $t\in\operatorname{Term}(\mathcal L)$, substitution is defined by

$$
t\sigma=
\begin{cases}
\sigma(t) & t\in V,\\
t & t\notin V.
\end{cases}
$$

For $\eta=p(t_1,\ldots,t_{n_p})\in\operatorname{Atom}(\mathcal L)$, define

$$
\eta\sigma=p(t_1\sigma,\ldots,t_{n_p}\sigma)\in\operatorname{Atom}(\mathcal L).
$$

A grounding substitution on $V$ is a substitution $\theta\colon V\to\bigsqcup_{\delta\in\Delta}\mathcal U_\delta$ satisfying $\theta(V\cap\mathcal V_\delta)\subseteq\mathcal U_\delta$ for every $\delta\in\Delta$. For such a $\theta$, the expression $\eta\theta$ belongs to $\operatorname{GAtom}(\mathcal L)$ exactly when $\operatorname{var}(\eta)\subseteq V$.

The language includes a reserved type $\delta_{\mathrm{pad}}$, a unary predicate $p_{\mathrm{pad}}$ of that argument type, and two distinct constants $c_\bot,c_\top\in\mathcal U_{\delta_{\mathrm{pad}}}$. These declarations define the two padding atoms

$$
a_\bot=p_{\mathrm{pad}}(c_\bot),\qquad a_\top=p_{\mathrm{pad}}(c_\top).
$$

## 2. $\alpha$-ILP

This section specifies inference for one example, corresponding to batch size one. The main construction uses the encoder and background aggregation of the predictor that supplies the CXAI report. The true-atom rows illustrated in the paper are specified separately below. [AlphaILP revision 38509290edf2ff9ef241fea73d370364aaf935dd](https://github.com/ml-research/alphailp/tree/38509290edf2ff9ef241fea73d370364aaf935dd)

### Model specification

$\alpha$-ILP is specified by the tuple

$$
\bigl(X,\mathcal L,P,B,F,\prec_A,D,a^*,
      \boldsymbol\rho,\boldsymbol\rho_{\mathrm{bg}},S,W,\gamma,T,\tau\bigr).
$$

* $X$ is the input space and $\mathcal L$ is the language defined above.
* $P,B,F\subseteq\operatorname{GAtom}(\mathcal L)$ contain the primitive-fact atoms, fixed background-fact atoms, and free atoms, respectively. The modeled atoms form the disjoint union $A=P\sqcup B\sqcup F\sqcup\{a_\bot,a_\top\}$. Write $(a_i)_{i\in I_A}$ for their enumeration under the total order $\prec_A$, where $I_A=\{0,\ldots,|A|-1\}$, $a_0=a_\bot$, and $a_1=a_\top$. A valuation $v\in[0,1]^A$ assigns the score $v(a)$ to each $a\in A$.
* $D\colon X\to[0,1]^P$ is the perception function, and $a^*\in F$ is the target atom.
* $\boldsymbol\rho\in\operatorname{Clause}(\mathcal L)^{[K]}$ is the ordered list of candidate clauses of length $K\in\mathbb N$. The ordered list of background clauses is $\boldsymbol\rho_{\mathrm{bg}}\in\operatorname{Clause}(\mathcal L)^{[J]}$, with $J\in\{0\}\cup\mathbb N$. Number the clauses by their positions in the concatenation of the two lists. Candidate clauses occupy positions $1,\ldots,K$ and background clauses occupy positions $K+1,\ldots,K+J$. Write $\rho_k=(h_k\leftarrow\eta_{k,1},\ldots,\eta_{k,m_k})$ for the clause in position $k$. Its head variables are $V_k^{\mathrm h}=\operatorname{var}(h_k)$, and its body-only variables are $V_k^{\mathrm b}=\operatorname{var}(\rho_k)\setminus V_k^{\mathrm h}$. When $V_k^{\mathrm b}$ is nonempty, its variables have one common type.
* $S\in\mathbb N$ is the number of program slots, and $W\in\mathbb R^{[S]\times[K]}$ gives the clause weight logits.
* $\gamma>0$ is the smoothing parameter, $T\in\mathbb N$ is the number of inference updates, and $\tau\in[0,1]$ is the decision threshold.

### Grounding tensor

For a clause position $k\in[K+J]$ and ground head $a\in A$, let $\Theta_k(a)$ be the set of all grounding substitutions $\theta$ on $\operatorname{var}(\rho_k)$ satisfying

$$
h_k\theta=a
\qquad\text{and}\qquad
\theta|_{V_k^{\mathrm b}}\text{ is injective}.
$$

Thus $\theta$ grounds the entire clause, its head is fixed to $a$, and distinct body-only variables receive distinct constants. The number of rows that represent substitutions for $(k,a)$ is $n_k(a)=|\Theta_k(a)|$.

The common-type and injectivity requirements are grounding restrictions of the repository encoder. Section 3.4.1 describes head matching and substitution, and its example leaves these restrictions unspecified. If the grounding convention includes every well-typed substitution, the corresponding set is $\{\theta\mid\theta\text{ is a grounding substitution on }\operatorname{var}(\rho_k),\ h_k\theta=a\}$. [Paper, §3.4.1](https://link.springer.com/article/10.1007/s10994-023-06320-1) · [Encoder type check and permutations](https://github.com/ml-research/alphailp/blob/38509290edf2ff9ef241fea73d370364aaf935dd/src/tensor_encoder.py#L233-L242)

For each pair $(k,a)$, fix any bijection

$$
[n_k(a)]\longrightarrow\Theta_k(a),
\qquad r\longmapsto\theta_{k,a,r}.
$$

The ordered ground body in row $r$ is $(\eta_{k,\ell}\theta_{k,a,r})_{\ell\in[m_k]}$. If $n_k(a)=0$, the bijection is the empty map.

The candidate tensor has clause positions $\Gamma=[K]$. When $J>0$, the background tensor has clause positions $\Gamma=\{K+1,\ldots,K+J\}$. For either tensor, the shared number of rows and shared width are

$$
N_\Gamma=\max\bigl(\{1\}\cup\{n_k(a)\mid k\in\Gamma,\ a\in A\}\bigr),
\qquad
d_\Gamma=\max_{k\in\Gamma}m_k.
$$

The tensor $\mathbf I^\Gamma\in I_A^{\Gamma\times I_A\times[N_\Gamma]\times[d_\Gamma]}$ is defined on every clause position $k$, head index $i$, row $r$, and column $\ell$ by

$$
\mathbf I^\Gamma_{k,i,r,\ell}=
\begin{cases}
1 & r\in[n_k(a_i)],\ \ell>m_k,\\
j & r\in[n_k(a_i)],\ \ell\in[m_k],\
    \eta_{k,\ell}\theta_{k,a_i,r}=a_j\text{ for }j\in I_A,\\
0 & \text{otherwise}.
\end{cases}
$$

The encoder's padding and lookup conventions send unused rows and body atoms outside $A$ to $a_\bot$, and extra columns in used rows to $a_\top$. The minimum row count $N_\Gamma\ge 1$ completes the formalization for an empty grounding block. Write $N_k=N_\Gamma$ and $d_k=d_\Gamma$ for $k\in\Gamma$. The ground atom in a tensor cell is

$$
G_k(a_i,r,\ell)=a_{\mathbf I^\Gamma_{k,i,r,\ell}}.
$$

#### True-atom rows in Table 1

Table 1 gives the true head $a_1=a_\top$ the row $[1,1]$ for both substitution positions. An encoding that extends this convention to every clause uses the leading case

$$
\mathbf I^{\Gamma,\mathrm{Table\,1}}_{k,i,r,\ell}
=
\begin{cases}
1 & i=1,\\
\mathbf I^\Gamma_{k,i,r,\ell} & i\ne 1.
\end{cases}
$$

These reserved rows are independent of $\Theta_k(a_\top)$. Each has body score $v(a_\top)^{d_\Gamma}$, so it can affect the shared smooth-OR denominator and hence scores for other heads. With this rule in every tensor, $v_t(a_\top)=1$ makes every true-head row score $1$. The true head then attains the maximum at each smooth OR, and the normalization gives $v_{t+1}(a_\top)=1$. The repository encoder fills nonmatching heads with zero indices, including the true head for the ordinary clauses used in the report. [Paper, Table 1, p. 1474](https://link.springer.com/content/pdf/10.1007/s10994-023-06320-1.pdf#page=10) · [Encoder initialization and head matching](https://github.com/ml-research/alphailp/blob/38509290edf2ff9ef241fea73d370364aaf935dd/src/tensor_encoder.py#L90-L103)

### Smooth OR and inference

For a family $(v_e)_{e\in E}\in([0,1]^A)^E$ indexed by a finite nonempty set $E$, define $\operatorname{softor}^\gamma\colon([0,1]^A)^E\to[0,1]^A$ by

$$
y(a)=\gamma\log\!\left(\sum_{e\in E}\exp(v_e(a)/\gamma)\right),
\qquad
[\operatorname{softor}^\gamma((v_e)_{e\in E})](a)
=\frac{y(a)}{\max\{1,\max_{a'\in A}y(a')\}}.
$$

The maximum is over the atoms of the single example. Applied to a batch, the paper's tensor-wide maximum can include the other examples, so independent normalization per example can give different scores. [Paper, Eq. (2) and Appendix D](https://link.springer.com/article/10.1007/s10994-023-06320-1)

For $v\in[0,1]^A$, the row valuations $b_{k,r}(v)$ and clause valuation $c_k(v)$ are

$$
[b_{k,r}(v)](a)=\prod_{\ell\in[d_k]}v(G_k(a,r,\ell)),
\qquad
c_k(v)=\operatorname{softor}^\gamma((b_{k,r}(v))_{r\in[N_k]}).
$$

The product includes padding columns, and the smooth OR includes every row. Each entry, including either padding atom, uses its score in the current valuation $v$. For a fixed head, the smooth OR is symmetric in the row scores, so $c_k(v)$ is independent of the choice of row bijections.

For $s\in[S]$ and $k\in[K]$, define the normalized weight $w_{sk}$. The slot valuation $l_s(v)$ and learned program valuation $L(v)$ are then

$$
w_{sk}=\frac{\exp W_{sk}}{\sum_{i\in[K]}\exp W_{si}},
\qquad
l_s(v)=\sum_{k\in[K]}w_{sk}c_k(v),
\qquad
L(v)=\operatorname{softor}^\gamma((l_s(v))_{s\in[S]}).
$$

The weighted sum is coordinatewise on $A$. When $J>0$, the background valuation is

$$
H(v)=\operatorname{softor}^\gamma((c_{K+j}(v))_{j\in[J]}).
$$

Appendix C uses an identity matrix in the background reasoner and leaves its relation to the learned-weight softmax implicit. Here the identity supplies fixed selection weights directly to the weighted sum, so each row selects one background clause valuation. The learned-logit softmax acts on the candidate clause weights $W$. The repository evaluates $H$ by applying smooth OR directly to the background valuations. [Paper, Appendix C](https://link.springer.com/article/10.1007/s10994-023-06320-1) · [Direct background aggregation](https://github.com/ml-research/alphailp/blob/38509290edf2ff9ef241fea73d370364aaf935dd/src/infer.py#L100-L107)

The inference step $U\colon[0,1]^A\to[0,1]^A$ is

$$
U(v)=
\begin{cases}
\operatorname{softor}^\gamma(v,L(v)) & J=0,\\
\operatorname{softor}^\gamma(v,L(v),H(v)) & J>0,
\end{cases}
$$

where the arguments in each case form an indexed family. The update applies to every coordinate in $A$.

### Construction of the binary predictor

We construct $f\colon X\to\{0,1\}$ as follows. For any $z\in[0,1]^P$, define the initial valuation using the map $\iota\colon[0,1]^P\to[0,1]^A$ given by

$$
[\iota(z)](a)=
\begin{cases}
z(a) & a\in P,\\
1 & a\in B\cup\{a_\top\},\\
0 & a\in F\cup\{a_\bot\}.
\end{cases}
$$

Starting from $v_0=\iota(z)$, compute $v_{t+1}=U(v_t)$ for $0\le t<T$. Read the target score using $\pi_{a^*}\colon[0,1]^A\to[0,1]$, given by $\pi_{a^*}(v)=v(a^*)$. The reasoner is $g(z)=\pi_{a^*}(v_T)=v_T(a^*)$. For any $x\in X$, the binary prediction is

$$
f(x)=\sigma_\tau(g(D(x))),
\qquad
\sigma_\tau(s)=\mathbf 1\{s>\tau\}.
$$

Here $\sigma_\tau\colon[0,1]\to\{0,1\}$ returns $1$ if its input exceeds $\tau$ and $0$ otherwise. Equation (3) of the paper gives the target score. The threshold $\tau$ and the strict comparison specify the binary decision rule in this formalization. [Paper, §3.4.5](https://link.springer.com/article/10.1007/s10994-023-06320-1)

Equivalently, the predictor and reasoner factorize as

$$
f\colon X\overset{D}{\longrightarrow}[0,1]^P
 \overset{g}{\longrightarrow}[0,1]
 \overset{\sigma_\tau}{\longrightarrow}\{0,1\},
\qquad
g\colon[0,1]^P\overset{\iota}{\longrightarrow}[0,1]^A
 \overset{U^{\circ T}}{\longrightarrow}[0,1]^A
 \overset{\pi_{a^*}}{\longrightarrow}[0,1],
$$

where $U^{\circ T}$ denotes $T$ successive applications of $U$.

## 3. Clause-based XAI

Fix the model specification of Section 2. Each candidate clause $k\in[K]$ is one concept. The following definitions apply to all $K$ concepts. Write $Z=[0,1]^P$ and $z=D(x)$. For $0\le t\le T$, let $v_t\colon Z\to[0,1]^A$ be given by $v_t(z)=U^{\circ t}(\iota(z))$, where $U^{\circ 0}$ is the identity on $[0,1]^A$. Write $\mathcal P(Y)$ for the power set of $Y$.

### Concept scores and attributions

For $k\in[K]$ and $0\le t<T$, let $p_{k,t}\colon Z\to[0,1]$ and $\boldsymbol\alpha_{k,t}\colon Z\to[0,1]^{[S]}$ be the clause score and its vector of weighted terms at the target atom,

$$
p_{k,t}(z)=[c_k(v_t(z))](a^*),
\qquad
[\boldsymbol\alpha_{k,t}(z)]_s=w_{sk}p_{k,t}(z).
$$

The final-update concept score is $p_k(z)=p_{k,T-1}(z)$.

#### Accounting for one smooth OR

For a family $\boldsymbol y=(y_e)_{e\in E}\in([0,1]^A)^E$, where $E$ is finite and nonempty, define its unnormalized aggregate $b_{\boldsymbol y}\colon A\to[0,\infty)$ and its normalization factor $d_{\boldsymbol y}\in[1,\infty)$ by

$$
b_{\boldsymbol y}(a)=\gamma\log\!\left(\sum_{e\in E}\exp(y_e(a)/\gamma)\right),
\qquad
d_{\boldsymbol y}=\max\{1,\max_{a\in A}b_{\boldsymbol y}(a)\}.
$$

At the target atom, define the weights $q_e(\boldsymbol y)\in(0,1]$, coefficients $\omega_e(\boldsymbol y)\in(0,1]$, and smoothing term $\varepsilon(\boldsymbol y)\in[0,1]$ by

$$
q_e(\boldsymbol y)=\exp\!\left(
   \frac{y_e(a^*)-b_{\boldsymbol y}(a^*)}{\gamma}
\right),
\qquad
\omega_e(\boldsymbol y)=\frac{q_e(\boldsymbol y)}{d_{\boldsymbol y}},
\qquad
\varepsilon(\boldsymbol y)=-\frac{\gamma}{d_{\boldsymbol y}}
   \sum_{e\in E}q_e(\boldsymbol y)\log q_e(\boldsymbol y).
$$

The $q_e(\boldsymbol y)$ sum to $1$. Multiplying the equation for $\log q_e(\boldsymbol y)$ by $\gamma q_e(\boldsymbol y)$ and summing gives

$$
[\operatorname{softor}^\gamma(\boldsymbol y)](a^*)
=\sum_{e\in E}\omega_e(\boldsymbol y)\,y_e(a^*)+\varepsilon(\boldsymbol y).
$$

By concavity of $\log$, $\sum_e q_e(\boldsymbol y)\log(1/q_e(\boldsymbol y))\le\log |E|$. Hence

$$
0\le\varepsilon(\boldsymbol y)\le\frac{\gamma\log |E|}{d_{\boldsymbol y}}.
$$

#### Clause contributions to the final score

For $0\le t<T$, write $\boldsymbol y_t^L(z)=(l_s(v_t(z)))_{s\in[S]}$ for the slot valuations. The contribution of clause $k$ to the learned-program value in that update is

$$
\alpha^L_{k,t}(z)
=\sum_{s\in[S]}\omega_s(\boldsymbol y_t^L(z))[\boldsymbol\alpha_{k,t}(z)]_s,
\qquad
[L(v_t(z))](a^*)=\sum_{k\in[K]}\alpha^L_{k,t}(z)+\varepsilon(\boldsymbol y_t^L(z)).
$$

In particular, the smoothing term $r_{\mathrm{soft}}(z)=\varepsilon(\boldsymbol y_{T-1}^L(z))$ from the final slot aggregation satisfies

$$
0\le r_{\mathrm{soft}}(z)\le
\frac{\gamma\log S}{d_{\boldsymbol y_{T-1}^L(z)}}\le\gamma\log S.
$$

Let $\boldsymbol y_t^U(z)$ be the family in the outer smooth OR defining $U(v_t(z))$. Its entries labeled $\mathrm{prev}$ and $\mathrm{learned}$ are $v_t(z)$ and $L(v_t(z))$. When $J>0$, its additional entry labeled $\mathrm{bg}$ is $H(v_t(z))$. For each entry label $e$, write $\omega_{e,t}(z)=\omega_e(\boldsymbol y_t^U(z))$. Define the local background contribution by

$$
h_t(z)=
\begin{cases}
0 & J=0,\\
\omega_{\mathrm{bg},t}(z)\,[H(v_t(z))](a^*) & J>0.
\end{cases}
$$

For $0\le t\le T$, the accumulated clause contributions $A_{k,t}\colon Z\to[0,1]$, background contribution $B_t\colon Z\to[0,1]$, and smoothing contribution $R_t\colon Z\to[0,1]$ start at $A_{k,0}=B_0=R_0=0$. Their recurrences for $0\le t<T$ are

$$
\begin{aligned}
A_{k,t+1}(z)&=\omega_{\mathrm{prev},t}(z) A_{k,t}(z)
             +\omega_{\mathrm{learned},t}(z)\alpha^L_{k,t}(z),\\
B_{t+1}(z)&=\omega_{\mathrm{prev},t}(z) B_t(z)+h_t(z),\\
R_{t+1}(z)&=\omega_{\mathrm{prev},t}(z) R_t(z)
        +\omega_{\mathrm{learned},t}(z)\varepsilon(\boldsymbol y_t^L(z))
        +\varepsilon(\boldsymbol y_t^U(z)).
\end{aligned}
$$

Since $a^*\in F$, the initial target score is zero. Applying the smooth OR identity at each update gives
$v_t(z)(a^*)=\sum_{k\in[K]}A_{k,t}(z)+B_t(z)+R_t(z)$ by induction. All terms are nonnegative and therefore lie in $[0,1]$. The scalar attribution $\alpha_k\colon Z\to[0,1]$ is $\alpha_k(z)=A_{k,T}(z)$, the accumulated contribution assigned to clause $k$ through its direct updates of the target atom. Effects mediated by intermediate predicates enter the clause valuations that read those predicates. The decomposition assigns credit at the target update, so

$$
g(z)=\sum_{k\in[K]}\alpha_k(z)+B_T(z)+R_T(z).
$$

Thus the gap between the sum of clause attributions and the final target score is exactly $B_T(z)+R_T(z)$. An input-dependent upper bound for $R_T(z)$ is obtained by using the same recurrence for $R_t$ and replacing each $\varepsilon(\boldsymbol y)$ by $\gamma\log |E|/d_{\boldsymbol y}$ for its index set $E$.

Let $m_U$ be the size of the outer family, equal to $2$ if $J=0$ and $3$ otherwise. Since $\omega_{\mathrm{learned},t}(z)\le 1-\omega_{\mathrm{prev},t}(z)$, the recurrence also gives

$$
R_{t+1}(z)\le
\omega_{\mathrm{prev},t}(z)R_t(z)
{}+\bigl(1-\omega_{\mathrm{prev},t}(z)\bigr)\gamma\log S
{}+\gamma\log m_U.
$$

Consequently $R_T(z)\le\min\{1,\gamma(\log S+T\log m_U)\}$ by induction. When $J=0$, $B_T(z)=0$ and this also bounds the entire gap.

### Grounding contributions

For each $k\in[K]$ and $0\le t<T$, define $\lambda_{k,t}\colon Z\to[0,1]$ by

$$
\lambda_{k,t}(z)=
\left(\prod_{u=t+1}^{T-1}\omega_{\mathrm{prev},u}(z)\right)
\omega_{\mathrm{learned},t}(z)
\sum_{s\in[S]}\omega_s(\boldsymbol y_t^L(z))w_{sk}.
$$

The empty product is $1$. Unrolling the recurrence for $A_{k,t}$ gives
$\alpha_k(z)=\sum_{t=0}^{T-1}\lambda_{k,t}(z)p_{k,t}(z)$.

Write $\boldsymbol y_{k,t}(z)=(b_{k,r}(v_t(z)))_{r\in[N_k]}\in([0,1]^A)^{[N_k]}$ for the family of encoded row valuations. For row $r$, its body score is $b_{k,t,r}(z)=[\boldsymbol y_{k,t}(z)]_r(a^*)$. The row contribution $C_{k,t,r}\colon Z\to[0,1]$ and clause-local smoothing contribution $E_k\colon Z\to[0,1]$ are

$$
C_{k,t,r}(z)=\lambda_{k,t}(z)\,\omega_r(\boldsymbol y_{k,t}(z))\,b_{k,t,r}(z),
\qquad
E_k(z)=\sum_{t=0}^{T-1}\lambda_{k,t}(z)\varepsilon(\boldsymbol y_{k,t}(z)).
$$

Applying the smooth-OR identity to each $\boldsymbol y_{k,t}$ gives

$$
\alpha_k(z)=\sum_{t=0}^{T-1}\sum_{r\in[N_k]}C_{k,t,r}(z)+E_k(z).
$$

The resulting score identity is

$$
g(z)=
\sum_{k\in[K]}\sum_{t=0}^{T-1}\sum_{r\in[N_k]}C_{k,t,r}(z)
{}+\sum_{k\in[K]}E_k(z)+B_T(z)+R_T(z).
$$

Here $R_T$ accounts for slot and update entropy, and $E_k$ accounts for the target-level grounding entropy allocated to clause $k$. Upstream smoothing can remain embedded in row scores and background contributions. The report includes $E_k$ within the clause attribution $\alpha_k$.

The sum includes all encoded rows. To distinguish genuine occurrences, let $A^\circ=A\setminus\{a_\bot,a_\top\}$ be the ordinary atoms. A row is eligible if its head is ordinary, its first $m_k$ entries are ordinary body atoms, and its remaining entries are column padding. Define $\mathcal R_k\colon A\to\mathcal P([N_k])$ by

$$
\mathcal R_k(a)=
\{r\in[N_k]\mid a\in A^\circ,\,
G_k(a,r,\ell)\in A^\circ\ \text{for every }\ell\in[m_k],\
G_k(a,r,\ell)=a_\top\ \text{for every }m_k<\ell\le d_k\}.
$$

Ineligible row contributions stay in the numerical identity and are reported separately. In particular the reserved true-head rows in the Table 1 convention are encoding rows.

### Finite symbolic support

Let $\mathsf{Form}_0$ be the set of closed symbolic formulas generated by ground atoms, the constants $\top,\bot$, and finite conjunctions and disjunctions. The empty disjunction is $\bot$. For $0\le t\le T-1$, define the support formula $\mathcal P_{a,t}\in\mathsf{Form}_0$ for each $a\in A$. At time zero it is

$$
\mathcal P_{a,0}=
\begin{cases}
a & a\in P,\\
\top & a\in B\cup\{a_\top\},\\
\bot & \text{otherwise}.
\end{cases}
$$

For $0\le t<T-1$, the support formula is

$$
\mathcal P_{a,t+1}
=\mathcal P_{a,t}\ \lor\
\bigvee_{\substack{j\in[K+J]\\r\in\mathcal R_j(a)}}
\ \bigwedge_{\ell\in[m_j]}\mathcal P_{G_j(a,r,\ell),t}.
$$

The disjunction includes persistence and the eligible groundings of candidate and background clauses. Each reference decreases the time index. The concept formula is

$$
\varphi_k=\bigvee_{r\in\mathcal R_k(a^*)}
               \ \bigwedge_{\ell\in[m_k]}\mathcal P_{G_k(a^*,r,\ell),T-1}.
$$

Let $\Theta_k^{\mathrm{elig}}=\{\theta_{k,a^*,r}\mid r\in\mathcal R_k(a^*)\}$ be the eligible substitutions. For any finite substitution set $\Theta$ and $F\colon\Theta\to\mathsf{Form}_0$, define the display macro

$$
\exists_{\theta\in\Theta} F(\theta):=
\bigvee_{\theta\in\Theta}F(\theta).
$$

The compact presentation of $\varphi_k$ is this macro with $\Theta=\Theta_k^{\mathrm{elig}}$ and $F(\theta)=\bigwedge_{\ell\in[m_k]}\mathcal P_{\eta_{k,\ell}\theta,T-1}$. These substitutions bind the body-only variables to distinct constants and yield modeled ordinary body atoms. The formula describes admissible symbolic support. The soft presence $p_k(z)$ is computed by the numerical reasoner.

For $z\in Z$, the Boolean valuation of primitive atoms is $\nu_z\colon P\to\{0,1\}$ with $\nu_z(a)=\mathbf 1\{z(a)>0\}$. Write $\llbracket F\rrbracket_{\nu_z}$ for the Boolean evaluation of a support formula $F$ under $\nu_z$, using the usual interpretations of $\top,\bot,\land,\lor$.

### Grounded occurrences and witnesses

For $k\in[K]$, an occurrence is a pair $(t,r)\in\{0,\ldots,T-1\}\times\mathcal R_k(a^*)$. The strongest final-step occurrence is $(T-1,r_k^*(z))$, where $r_k^*(z)$ maximizes $b_{k,T-1,r}(z)$ over eligible rows. The largest contributor maximizes $C_{k,t,r}(z)$ over all occurrences. For ties, use the lexicographic order of the ground body under $\prec_A$, then increasing time and row index. A clause with an empty occurrence set has no highlighted assignment.

Let $\mathcal W$ be the set of finite witness trees. Its nodes are $\operatorname{leaf}(a,s)$ for an initial fact with score $s$, $\operatorname{prev}(a,t,w)$ for a persistence witness with child $w$, and $\operatorname{rule}(a,t,j,r,\boldsymbol w)$ for a rule witness with ground head $a$, clause position $j$, row $r$, and an ordered child tuple $\boldsymbol w\in\mathcal W^{[m_j]}$. The conclusion of a persistence or rule node is at valuation time $t$, and its children are at $t-1$. In a rule node $(j,a,r)$ identifies the encoded grounding.

For $z\in Z$, define $\mathcal T_z\colon A^\circ\times\{0,\ldots,T-1\}\to\mathcal W\sqcup\{\mathrm{none}\}$ by recursion on $t$. At $t=0$, the witness is $\operatorname{leaf}(a,v_0(z)(a))$ when $a\in P\cup B$ and $v_0(z)(a)>0$. Otherwise it is $\mathrm{none}$. At $t>0$, the admissible witness alternatives are as follows.

* Persistence, when $\mathcal T_z(a,t-1)$ exists, with ranking score $v_{t-1}(z)(a)$.
* A rule application $(j,r)$ at step $t-1$ with $j\in[K+J]$ and $r\in\mathcal R_j(a)$, when every $\mathcal T_z(G_j(a,r,\ell),t-1)$ for $\ell\in[m_j]$ exists, with ranking score $[b_{j,r}(v_{t-1}(z))](a)$.

Use the admissible alternative with the highest ranking score. On ties, use persistence first, then compare the ground body under $\prec_A$, the clause position, and row index. If no alternative exists, the witness is $\mathrm{none}$. This ranking selects a representative positive-support derivation using persistence valuations and unweighted body scores. The occurrence ranking by $C_{k,t,r}$ accounts for the numerical attribution of an encoded row.

For ordinary $a$, witness existence is equivalent to Boolean support:

$$
\mathcal T_z(a,t)\ne\mathrm{none}
\quad\Longleftrightarrow\quad
\llbracket\mathcal P_{a,t}\rrbracket_{\nu_z}=1.
$$

At $t=0$, both sides hold for primitive atoms with positive scores and for fixed background facts. For $t>0$, the support disjunction is true if persistence is true or all children of an eligible rule application are true. By induction these are exactly the admissible witness alternatives. The ranking chooses one whenever such an alternative exists.

For a displayed occurrence $(t,r)$, let $a_\ell=G_k(a^*,r,\ell)$ for $\ell\in[m_k]$. The supporting facts are the pairs $(a,v_0(z)(a))$ at the leaves of $(\mathcal T_z(a_\ell,t))_{\ell\in[m_k]}$. The recovered support is a pair in $\mathsf{Form}_0\times\mathcal P(A^\circ\times\{0,\ldots,T-1\})$. Its formula conjoins the expansions of the body atoms. A leaf gives its atom, a persistence node gives its child's expansion, and a rule node gives the conjunction of its children's expansions. If $\mathcal T_z(a_\ell,t)=\mathrm{none}$, the formula keeps $a_\ell$ and the unresolved set contains $(a_\ell,t)$. Initial scores accompany recovered leaves. The report can also show the initial score of an unresolved primitive requirement.

The occurrence has status **Inactive** if $b_{k,t,r}(z)=0$, **Complete** if its body score is positive and every body atom has a witness, and **Partial** otherwise. Complete certifies recovery of finite derivations with positive initial leaves. The criterion admits arbitrarily small positive scores. Confidence, the numerical body score, and the classification threshold are evaluated separately.

In exact arithmetic, any occurrence with a witness for every body atom has positive body score. At $t=0$ this follows from the positive leaves and true column padding. At $t\ge1$ the outer smooth OR has at least two inputs and yields a strictly positive valuation at every atom, so every encoded row product is positive. It follows that

$$
\llbracket\varphi_k\rrbracket_{\nu_z}=1
\quad\Longleftrightarrow\quad
\text{at least one final-step occurrence of clause }k\text{ is Complete}.
$$

The strongest occurrence can be Partial even when another occurrence is Complete. At later steps, a positive activation with unresolved requirements is Partial. In numerical computation, a row product can also round to zero.

For the recovered binding, let $\mathcal N$ be the set of node paths for the displayed occurrence and its selected rule nodes. The root path $\epsilon$ refers to the displayed clause application. The first component of a witness path is the body position in that clause. Subsequent components are child positions within the witness tree. For each path $\xi\in\mathcal N$, write $(j_\xi,a_\xi,r_\xi)$ for its recorded clause, head, and row, with $(j_\epsilon,a_\epsilon,r_\epsilon)=(k,a^*,r)$. The binding has type

$$
\widehat\theta_k(z;t,r)\colon
\bigsqcup_{\xi\in\mathcal N}\operatorname{var}(\rho_{j_\xi})
\longrightarrow \bigsqcup_{\delta\in\Delta}\mathcal U_\delta,
\qquad
(\xi,u)\longmapsto\theta_{j_\xi,a_\xi,r_\xi}(u).
$$

The path scopes each variable to its selected rule application.

### Object localization

For visualization, let $\delta_{\mathrm{obj}}\in\Delta$ be the object type and let $\mathsf{Box}$ be the space of rectangles $(x_1,y_1,x_2,y_2)\in\mathbb R^4$ with $x_1\le x_2$ and $y_1\le y_2$, in normalized image coordinates. The display uses the additional map

$$
\operatorname{loc}\colon X\times\mathcal U_{\delta_{\mathrm{obj}}}
\longrightarrow \mathsf{Box}\sqcup\{\mathrm{none}\}.
$$

The visualized boxes are the defined values of $\operatorname{loc}(x,c)$ for object constants $c$ in the grounded head and body of the displayed occurrence and in its witness trees. The Kandinsky adapter obtains these boxes from the detector rows and gives $\mathrm{none}$ for padded object slots.

### Relationship to concept presence and attribution

For a strongest final-step occurrence, let $\beta_k(z)=b_{k,T-1,r_k^*(z)}(z)$ and $d_k^{\mathrm{OR}}(z)=d_{\boldsymbol y_{k,T-1}(z)}$. Factoring the selected row's exponential out of the smooth OR yields

$$
p_k(z)=\frac{\beta_k(z)}{d_k^{\mathrm{OR}}(z)}
+\frac{\gamma}{d_k^{\mathrm{OR}}(z)}
 \log\!\left(1+\sum_{r\in[N_k]\setminus\{r_k^*(z)\}}
        \exp\!\left(\frac{b_{k,T-1,r}(z)-\beta_k(z)}{\gamma}\right)\right).
$$

The selected encoded grounding supplies the lower bound $\beta_k(z)/d_k^{\mathrm{OR}}(z)\le p_k(z)$. Its recovered support formula explains that grounding symbolically. When the selected row is a maximizer over all encoded rows, the gap is at most $\gamma\log N_k/d_k^{\mathrm{OR}}(z)$.

For a set of displayed occurrences $D_k(z)\subseteq\{0,\ldots,T-1\}\times\mathcal R_k(a^*)$ and $\alpha_k(z)>0$, the attribution coverage is

$$
\operatorname{coverage}_k(z)=
\frac{\sum_{(t,r)\in D_k(z)}C_{k,t,r}(z)}{\alpha_k(z)}.
$$

Coverage measures a share of numerical contribution. The occurrence status measures recovery of positive symbolic support.

### Report conventions

The report associates each displayed concept with its fixed formula, final-step presence, cumulative attribution, and highlighted occurrence. Its default occurrence is the strongest final-step row. A second view selects the largest contributor. The per-step row contributions, eligibility, and selected branches are retained in the evidence.

The total in the attribution table is the prediction score $g(z)$. The background contribution $B_T(z)$ and slot/update smoothing $R_T(z)$ appear when nonzero. If the display shows a subset of clauses, “Other clauses” contains the sum of the omitted clause attributions. For $g(z)>0$, the relative attribution of clause $k$ is $100\alpha_k(z)/g(z)$ percent. For $g(z)=0$, the relative value is undefined and displayed as “—”.
### Object-level localization of attribution

For clause $k$, select an eligible occurrence $(t,r)$ maximizing its assigned contribution $C_{k,t,r}(z)$ across all inference steps, using the occurrence tie order above. Recover its object bindings and those of the selected supporting witnesses. Draw one normalized bounding box per distinct non-padding object recovered this way. The boxes jointly localize this occurrence. Its contribution is a single number for the whole occurrence, with coverage $C_{k,t,r}(z)/\alpha_k(z)$ when $\alpha_k(z)>0$. If no eligible occurrence has positive contribution, or the selected occurrence has no recoverable boxes, the localization is unavailable.

The presence overlay uses the strongest final-step body score. The attribution overlay uses the largest assigned row contribution. Their boxes can coincide.
