# $\alpha$-ILP

Given an input space $\mathcal X$, the binary predictor $f\colon\mathcal X\to\{0,1\}$ factorizes as

$$
f\colon \mathcal X
\overset{D}{\longrightarrow} [0,1]^P
\overset{g}{\longrightarrow} [0,1]
\overset{\sigma_\tau}{\longrightarrow} \{0,1\},
$$

where $P$ is a set of symbols denoting primitive facts, $D$ is the image detector together with its primitive fact valuations, $g$ is the learned reasoner, and $\sigma_\tau(s)=\mathbf 1\{s>\tau\}$ is the decision function with threshold $\tau$. For $x\in\mathcal X$, write $z=D(x)$. Its coordinate $z(a)$ is the score assigned to the fact denoted by $a\in P$.

## Reasoner

The reasoner $g$ further factorizes as

$$
g\colon [0,1]^P
\overset{\iota}{\longrightarrow} [0,1]^A
\overset{U^{\circ T}}{\longrightarrow} [0,1]^A
\overset{\pi_\star}{\longrightarrow} [0,1],
$$

where $A$ is a set of symbols denoting the ground atoms, $\iota$ is the initializing function, $U$ is one inference step, $T\geq 1$ is the number of steps, and $\pi_\star$ selects the score of the target atom. For any finite set $A$, the notation $[0,1]^A$ denotes the set of valuations $v\colon A\to[0,1]$.

The set $A$ partitions as $A=P\sqcup B\sqcup F$, where $B$ is a set of symbols denoting fixed background facts, including $\top$, and $F$ is a set of symbols denoting the remaining, free atoms. Initialization and target selection are given by

$$
[\iota(z)](a)=
\begin{cases}
z(a) & a\in P,\\
1 & a\in B,\\
0 & a\in F,
\end{cases}
\qquad
\pi_\star(v)=v(a^*),
$$

where $a^*\in F$ denotes the target atom. Thus $v_0=\iota(z)$, $v_{t+1}=U(v_t)$, and $g(z)=v_T(a^*)$.

### Model language

The model language specifies a finite set of types $\mathcal T$, a finite domain of constants $C_t$ for each $t\in\mathcal T$, and a signature $(t_1,\ldots,t_r)$ for each predicate $p$ of arity $r$. A symbol $a\in A$ denoting $p(c_1,\ldots,c_r)$ has $c_i\in C_{t_i}$ for every $i$. This applies to primitive facts as well as background facts and free atoms.

For a fixed background predicate $p$, its relation is

$$
R_p=\bigl\{(c_1,\ldots,c_r)\in C_{t_1}\times\cdots\times C_{t_r}
\mid \text{some }a\in B\text{ denotes }p(c_1,\ldots,c_r)\bigr\}.
$$

A background **fact** supplies an initial value through $\iota$. A background **clause** is a rule supplied with the task that computes support for its head from the current values of its body atoms.

## Inference step

The inference step $U\colon[0,1]^A\to[0,1]^A$ is given by

$$
U(v)=\operatorname{OR}_\gamma\bigl(v,L(v),H(v)\bigr),
$$

where $L(v)$ is the valuation produced by the learned program, $H(v)$ is the valuation produced by the background clauses, and $\operatorname{OR}_\gamma$ is the soft OR with smoothing parameter $\gamma>0$. If there are no background clauses, $U(v)=\operatorname{OR}_\gamma(v,L(v))$.

The learned program is given by

$$
L(v)=\operatorname{OR}_\gamma\bigl(l_1(v),\ldots,l_S(v)\bigr),
\qquad
l_s(v)=\sum_{k=1}^{K}w_{sk}\,c_k(v),
\qquad
w_{sk}=\frac{\exp W_{sk}}{\sum_{i=1}^{K}\exp W_{si}},
$$

where $K$ is the number of candidate clauses, $c_k(v)\in[0,1]^A$ is the valuation produced by clause $k$, and $S$ is the number of program slots. Each slot $s$ combines the same candidate clauses using its own row of the weight logits $W\in\mathbb R^{S\times K}$.

For $J>0$ background clauses, their combined valuation is

$$
H(v)=\operatorname{OR}_\gamma\bigl(c_{K+1}(v),\ldots,c_{K+J}(v)\bigr).
$$

### Clause and assignment scores

For either kind of clause, its valuation is given by

$$
c_k(v)=\operatorname{OR}_\gamma\bigl(b_{k,1}(v),\ldots,b_{k,n_k}(v)\bigr),
\qquad
[b_{k,j}(v)](a)=\prod_{\ell=1}^{d_k}v\bigl(I_k(a,j,\ell)\bigr),
$$

where $I_k\colon A\times[n_k]\times[d_k]\to A$ is the grounding table of clause $k$ and $[m]=\{1,\ldots,m\}$. For head $a$ and assignment row $j$, the entry $I_k(a,j,\ell)$ denotes the ground atom in body position $\ell$. The numerical calculation uses all $n_k$ encoded rows and all $d_k$ encoded body positions, including padding.

For one input image, the soft OR of $n$ valuations $z_i\in[0,1]^A$ is given by

$$
[\operatorname{OR}_\gamma(z_1,\ldots,z_n)](a)
=\frac{u(a)}{\max\{1,\max_{a'\in A}u(a')\}},
\qquad
u(a)=\gamma\log\!\left(\sum_{i=1}^{n}\exp\!\left(\frac{z_i(a)}{\gamma}\right)\right).
$$

### Given and learned quantities

With the operations above fixed, the numerical predictor is specified by

$$
\bigl(\mathcal X,D,P,B,F,a^*,(I_k)_{k=1}^{K},(I_k)_{k=K+1}^{K+J},W,T,\gamma,\tau\bigr),
$$

where $S$ is the number of rows of $W$. The task supplies the model language, the partition of $A$, the target $a^*$, and the background clauses. The detector $D$ is pretrained. Clause search selects the candidate clauses. The grounding procedure computes each $I_k$ from its clause and the language. These tables remain fixed when training the weight logits $W$.

The reasoner's learned numerical parameters are the entries of $W$. Its inference hyperparameters are $S$, $T$, and $\gamma$. The threshold $\tau$ is supplied directly or selected on validation data.

# Clause-based XAI

The proposed XAI technique takes each candidate clause to be a concept. Given the trained reasoner $g$, its symbolic clauses and grounding tables, and the target $a^*$, it constructs the surrogate

$$
q\colon [0,1]^P
\overset{p}{\longrightarrow} [0,1]^K
\overset{w}{\longrightarrow} [0,1]^S
\overset{\max}{\longrightarrow} [0,1],
$$

where $p_k(z)$ is the presence of concept $k$, $w=(w_{sk})$ is the reasoner's matrix of normalized clause weights, and the maximum selects the highest-scoring slot for this input. The construction below applies to TwoPairs clauses that can be unfolded to primitive facts and fixed background relations.

## Explanation of one decision

For an image $x$ with $z=D(x)$, the explanation is

$$
E(x)=\left(f(x),\,g(z),\,q(z),\,s^*(z),\,
\bigl(\varphi_k,p_k(z),\alpha_k(z),\theta_k^*(z),\mathcal F_k(z)\bigr)_{k=1}^{K}\right),
$$

where $\varphi_k$ is the expanded clause formula, $\alpha_k(z)$ is its attribution, $\theta_k^*(z)$ records its strongest assignment, and $\mathcal F_k(z)$ contains the grounded facts and fixed relation tests used by that assignment, together with their values. The explanation retains all $K$ clauses. The formula depends on the model and target. Its presence, attribution, and strongest assignment depend on the image.

The slot scores, selected slot, and clause attributions are given by

$$
h_s(z)=\sum_{k=1}^{K}w_{sk}p_k(z),
\qquad
s^*(z)=\min\{s\in[S]\mid h_s(z)=q(z)\},
\qquad
\alpha_k(z)=w_{s^*(z),k}\,p_k(z).
$$

Thus $q(z)=h_{s^*(z)}(z)=\sum_{k=1}^{K}\alpha_k(z)$. For one slot, $\alpha_k(z)=w_{1k}p_k(z)$. The comparison between $q(z)$ and $g(z)$ measures agreement with the model on this input. The attributions sum exactly to $q(z)$.

## Concept presence and strongest assignment

The presence of concept $k$ is the value of its expanded formula,

$$
p_k(z)=\llbracket\varphi_k\rrbracket_z.
$$

A primitive ground atom denoted by $a\in P$ has value $z(a)$. A fixed relation test $\bar c\in R_p$ has value $\mathbf 1\{\bar c\in R_p\}$. A conjunction takes the product of its operand values, counting each occurrence. A disjunction takes their maximum. An existential quantifier takes the maximum over its valid assignments,

$$
\llbracket\exists\theta\in\Theta\;\psi(\theta)\rrbracket_z
=\max_{\theta\in\Theta}\llbracket\psi(\theta)\rrbracket_z.
$$

Here $\Theta$ is the set of typed bindings encoded by the valid rows for this clause and ground head. Each nested background clause uses its own assignment set conditional on the outer binding. Variables that the grounder assigns together receive distinct constants. Variables from separate grounding steps can reuse a constant.

The maximizing outer binding and the maximizing choices in its nested branches give one witness $\theta_k^*(z)$. Its score is $p_k(z)$. For a deterministic witness, resolve ties between assignments by the lexicographic order of the encoded rows and ties between alternative rules by their clause index. A clause with no valid complete assignment has presence zero and no witness. A valid assignment whose facts score zero can still be displayed with score zero.

## Construction of the clause formula

The formula $\varphi_k$ is obtained by expanding clause $k$ at the target $a^*$. The construction uses the typed rule definitions and grounding tables. It can therefore be performed once per model and target, before processing an image.

~~~text
EXPAND_CLAUSE(rule, head):
    Match the rule head to head; retain any equality conditions from the match.
    If the heads cannot match, return false.
    Substitute the matched arguments into the body.
    Give each remaining local variable a fresh name of its declared type.
    Expand each body atom with EXPAND_ATOM.
    Join the match conditions and expanded body atoms by conjunction.
    Existentially quantify the local variables over this rule's valid bindings.
    Return the resulting formula.

EXPAND_ATOM(atom):
    If its predicate has background clauses:
        Expand each defining clause at this atom with EXPAND_CLAUSE.
        Return the disjunction of the resulting formulas.
    If its predicate has a fixed background relation:
        Return the membership test of its arguments in that relation.
    If its predicate is primitive, return the atom.
~~~

The valid-binding domain carries the grounder's distinctness restriction at the scope where it applies. Rule alternatives retain their own local variables. A symbolic display may mark a repeated predicate on the current expansion path as recursive. Scoring such a formula would require a recursion semantics or a depth bound beyond the acyclic construction given here.
