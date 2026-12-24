# September to December 2026

[Report v3](../PhyCoFlow_report_v3.pdf) uses the [December 23 snapshot](https://github.com/cosmos2w/PhyCoFlow-MultiFieldReconstruction/commit/2dad8c0d28aa57298ba6992eceb354685c1da375). The branch and main pointed to the same commit when retrieved. The September directory is a local experiment snapshot without Git metadata. Its name ends in `-main` because that was the original local folder name.

## Which implementation belongs to each result?

| Period | Change | Interpretation |
|---|---|---|
| September | [Spectral settings](https://github.com/cosmos2w/PhyCoFlow-MultiFieldReconstruction/commit/9965149b8bd88b3f25b4812aacca74724a325af0) and [sliced persistence](https://github.com/cosmos2w/PhyCoFlow-MultiFieldReconstruction/commit/f785c673e2c7d05f18ac846d09b06f522294192c) changed after the September 8 canonical runs. | A, B and C retain their original case-specific definitions. Kolmogorov B used [complex Fourier coherence and cross-band covariance](../docs/kolmogorov-family-protocol.md). KS used [a single-field variant](../docs/ks-single-field-coherence-v1.md). |
| October | [Multitask gradients](https://github.com/cosmos2w/PhyCoFlow-MultiFieldReconstruction/commit/1b29b55e82c0b010d940365663a017d28f13a1e6) and [field-error budgets](https://github.com/cosmos2w/PhyCoFlow-MultiFieldReconstruction/commit/716f48397dbd40301ecd9d72c09a24a405936ca7) separated gradient aggregation from fidelity control. | The [theory evidence](../code/Canonical-Zituo/UpdatePlans/Coherence_Manuscript_Foundation/01_Theory/LPC_EVIDENCE.md) traces the Local–Pair–Collective premise to the October 30 design. |
| November | [Scale alignment](https://github.com/cosmos2w/PhyCoFlow-MultiFieldReconstruction/commit/b5bbf8fce710746295853841473596c9832e290a) and [matched Scale comparisons](https://github.com/cosmos2w/PhyCoFlow-MultiFieldReconstruction/commit/f303d464aab2bd970a805de484a41c01a015f4da) examined observer behavior and computational cost. | A spectral family name alone does not identify which coefficients or auxiliary terms a run used. |
| December | [Adaptive repair](https://github.com/cosmos2w/PhyCoFlow-MultiFieldReconstruction/commit/2a12c803c0facb18dabd4b25e6eb56b9fa665f9a), the [method chapters](https://github.com/cosmos2w/PhyCoFlow-MultiFieldReconstruction/commit/72a81c249e000bc4e4f388510daef234ca8f4889) and the [seven-model study](https://github.com/cosmos2w/PhyCoFlow-MultiFieldReconstruction/commit/a244ae66505f5a267cfa99ebebc222628a5eded7) document the current formulation and its application. | [Paired SOURCE feedback](https://github.com/cosmos2w/PhyCoFlow-MultiFieldReconstruction/commit/f779b44d8e847e9e1b740db80dd7d8ac4559e12b), [sampling defaults](https://github.com/cosmos2w/PhyCoFlow-MultiFieldReconstruction/commit/a6a150d7b94a7aae8ce39f1ddab94d9cbe45134b) and [independent calibration batches](https://github.com/cosmos2w/PhyCoFlow-MultiFieldReconstruction/commit/2dad8c0d28aa57298ba6992eceb354685c1da375) further changed the shared setup. |

## Reading the theory

For a finite field vector $Z$, let $r=(a,i)$ specify field $a$ at site $i$. When the moment-generating function is finite near zero, the two expansions are

$$
M(h)=\mathbb E e^{\langle h,Z\rangle}
=1+\sum_{n\geq 1}\frac{1}{n!}\sum_{r_1,\dots,r_n}
\mathbb E[Z_{r_1}\cdots Z_{r_n}]\,h_{r_1}\cdots h_{r_n},
$$

$$
K(h)=\log M(h)
=\sum_{n\geq 1}\frac{1}{n!}\sum_{r_1,\dots,r_n}
\kappa(Z_{r_1},\dots,Z_{r_n})\,h_{r_1}\cdots h_{r_n}.
$$

Derivatives of $M$ at zero give **moments**. Derivatives of $K$ give **cumulants**. For example, the second derivative of $M$ gives a product expectation, while that of $K$ gives a covariance. Subtracting each whole field's marginal log generating function from $K$ removes every single-field term, including dependence across sites within that field.

The [theory chapter](../code/Canonical-Zituo/UpdatePlans/Coherence_Manuscript_Foundation/01_Theory/LPC_THEORY.md) classifies each mixed cumulant by its order and the number of distinct sites. The [observer chapter](../code/Canonical-Zituo/UpdatePlans/Coherence_Manuscript_Foundation/02_Computation/SSS_COMPUTATION.md) defines finite measurements that can respond to multiple classes. State measures weighted occupations, Scale retains signed spatial coefficients and Shape measures excursion connectivity. The runtime keys are `global_distribution`, `multiscale_spectrum` and `topology`, respectively.

A conditional feature score compares the measured reconstruction with a paired dense reference. For stochastic forecasts, it also accounts for the separation of independent members sharing the same observation. The [training chapter](../code/Canonical-Zituo/UpdatePlans/Coherence_Manuscript_Foundation/03_Posttraining/POSTTRAINING_STRATEGY.md) describes the field-specific feedback. This procedure requires no estimate of a full cumulant tensor from one reference.

## Rebuild and verification

Run from the package root with Python 3.11 and a LaTeX distribution that includes pdfLaTeX, Latin Modern, microtype, hyperref and the standard AMS packages. The source uses the branch's original PDF figures. Two passes produce the bookmarks.

```bash
python3.11 revision/check_results.py
out=$(mktemp -d)
for pass in 1 2; do
  pdflatex -no-shell-escape -halt-on-error -output-directory="$out" revision/PhyCoFlow_report_v3.tex
done
sha256sum --check --quiet SHA256SUMS
```

The rebuilt PDF is in the fresh output directory. Build timestamps may change its hash. The [commit record](branch.json), [Git tree](git_tree.json) and [file comparison](source_comparison.tsv) cover 1,385 branch files. Of the paths shared with September, 249 were identical and 99 differed. Another 205 paths occurred only in September and 1,037 only in December.

The branch layout checker and all 488 local links in the 16 manuscript documents passed. The seven cases in [the scalable training integration test](../code/Canonical-Zituo/tests/test_scalable_post_training_integration.py) passed on CPU with Python 3.11, PyTorch 2.8.0 and GUDHI 3.13. The checks covered the published summaries and small test fixtures. They excluded full training, new numerical simulations, raw inference and the full repository test suite.
