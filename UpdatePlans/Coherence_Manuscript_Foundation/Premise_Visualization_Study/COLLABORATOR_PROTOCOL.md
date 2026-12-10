# Repeating the study on another physical system

Start with a decision a scientist would make from the reconstructed fields. Write its formula, evaluate it on one reference state and give its physical units before examining model results. An inspection flag needs a stated threshold and action. A transport or balance claim needs the measured terms, geometry and sign convention. A continuously valued scientific readout is sufficient when the application has no justified action threshold.

| Register on your dataset | Worked combustion example | Record for your system |
| --- | --- | --- |
| What is observed and what is predicted? | 256 temperatures per condition, five aligned output fields | Sensor operator, layout, noise or mask, forecast conditioning inputs, predicted variables and units |
| What actual decision or calculation consumes the output? | Monitor CO loading in hot gas, then compare CO carried at negative recorded velocity | Primary application formula, spatial and temporal support, action cost or reference-relative cutoff |
| Which ingredients depend on different fields? | Each prediction supplies both its CO mass fraction and hot mask | List every ingredient and any clipping, interpolation, thresholding or alignment |
| How could a unary change mimic a successful joint repair? | A larger hot region alone can increase its CO burden | Save the constituent errors and marginal contributions, plus a dependence or location control |
| Which readout should challenge the interpretation? | Stoichiometric demand can be dominated by methane error | Include a physically relevant question expected to be sensitive to a different failure |
| What establishes fidelity and acceptable cost? | Native-area member RMSE for all five fields, a frozen SSS observer and the measured training time | Fieldwise budgets and units, active observer components, recorded learning horizon and costs |

**Two worked choices beyond combustion.** For a passive tracer, the signed advective transport through a specified surface is the surface integral of concentration times normal velocity if concentration is mass per volume. If the output is mass fraction, supply density as well. Total tracer transport may additionally require a diffusive flux. An unweighted area average over the full domain answers a different question. For an electromagnetic system with collocated current density and electric field, volume-integrated electromagnetic work on the current uses the dot product of the two vectors and the physical volume weights. Interpreting it as Joule heating requires the appropriate dissipative conduction current. Report signed power in the chosen control volume, verify component orientation, and use an independent boundary or subregion when the application depends on location. Choose the question your fields and geometry can support.

## Matched comparison

1. **Declare the three sample lists.** Fix about 10% of each relevant split, shared across endpoints. Use independent runs or regimes for splitting when the dataset permits. Store the selected IDs and sensor masks. Record whether held-out conditions have already influenced the model or study design. TRAIN quantiles, normalizers and fitted SSS observers must not be refitted separately on the descendants or on TEST.
2. **Compare pretrained endpoints and training ages.** On the same geometry and the same sensor values, record each constituent field MSE and each physical query error. Compare all eligible model pairs per condition. A ranking reversal occurs if one endpoint has lower MSE in every constituent field but higher query error. Give the eligible denominator, reversals and ties. A cross-model ranking compares architectures. A learning trend requires at least two checkpoints from the same native training run evaluated under unchanged observations. Avoid identifying a stochastic member with its forecast mean.
3. **Measure the repair within a lineage.** Start the child at the exact pretrained checkpoint and keep preprocessing, observation handling, solver and member law fixed. Compare State, complete Scale and Shape with the same observer, report all field errors, then apply the original application query and fixed decision rule. For ensembles apply the query to each independently generated member before aggregation. Specify whether the reported quantity is a mean forecast error, paired member error or fair distributional score. Use a same-start native-objective continuation when attributing a benefit to the choice of training objective.
4. **Report what changes a decision.** Include quantities in physical units, matched signed differences and uncertainty that respects repeated times or trajectories. For alarms show misses, false positives, distinct reference excursions and delay where consecutive time coverage permits. Systematically sampled frames can measure frame classification but cannot locate the true onset between samples. A new dataset with another physics task contributes its own result, including when coherence improves and the downstream task worsens.

**Minimum return package.** Supply one row per model, checkpoint, sampled condition and query with its reference value, predicted member values or reproducible score, fieldwise errors and observation identity. Include an endpoint-by-split summary, one native training trajectory if available, and one paired pretrained/repair visualization with a reserved physical query. On reconstruction maps annotate native-mask RMSE or relative L2 against the reference. Those items allow collaborators to check which scientific gains recur across systems and what they cost. [Combustion study and data tables](README.md)


## Reproduce one comparison before changing the physics

The example below runs from this study directory with Python and pandas. It reproduces the strict two-field native MSE comparison for all six endpoints. Changing the two constituent columns and the readout-error column gives a contract for another physical quantity. Repeat using your own registered sample and observer table, including units and a definition of a tied comparison.

```python
from itertools import combinations
import pandas as pd

frames = pd.read_csv("evidence/pretrained_condition_metrics.csv")
eligible = reversals = 0
for _, frame in frames.groupby("frame"):
    for left, right in combinations(frame.itertuples(), 2):
        field_diffs = [left.mse_CO - right.mse_CO, left.mse_T - right.mse_T]
        query_diff = left.hot_co_abs_error - right.hot_co_abs_error
        if max(field_diffs) < 0:
            eligible += 1
            reversals += int(query_diff > 0)
        elif min(field_diffs) > 0:
            eligible += 1
            reversals += int(query_diff < 0)

print(reversals, eligible)  # 306 1163
```
