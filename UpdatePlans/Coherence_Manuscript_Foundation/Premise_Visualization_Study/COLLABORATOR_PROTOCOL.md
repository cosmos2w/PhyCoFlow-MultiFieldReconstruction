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

## Show why the application needs joint fields

1. **Isolate the information that the field errors omit.** Use a physically meaningful query whose field arguments can be perturbed separately. An area-preserving rearrangement or a synthetic common/opposed shift can serve as a control. Verify each field error, spatial measure, marginal and observed entry that you claim to hold fixed. Mark any periodic seams. If geometry or boundary conditions invalidate a proposed perturbation, use a constructed example with the invariance you can demonstrate.
2. **Show the reference and every eligible pretrained model on the same geometry.** Select an illustrative frame from reference data only, for example the frame closest to the median reference readout with a deterministic tie break. Map the local quantity that the application integrates, using each forecast's own constituent fields and a shared physical color scale. Place a map error on each forecast. Supply the domain integral separately. An all-frame mean complements this view when signs or spatial weighting explain a pooled reversal.
3. **Decide from the matched cohort.** Present every matched endpoint in the same field maps, query distributions and summary tables before interpreting individual examples. Give the number of conditions, treatment of stochastic members and any missing endpoint or readout. Report the constituent field MSEs and independent readout error at each fixed endpoint. Retain the cases where their order agrees. Repeat at each model's paired repair endpoint with the same monitoring rule. A change in concentration, spatial extent, covariance or ensemble spread can affect an application in different ways: fix one factor in a diagnostic when the query permits it. [Worked controls, maps and archive identities](evidence/atlas_sources.md)

## Matched comparison

1. **Declare the three sample lists.** Fix about 10% of each relevant split, shared across endpoints. Use independent runs or regimes for splitting when the dataset permits. Store the selected IDs and sensor masks. Record whether held-out conditions have already influenced the model or study design. TRAIN quantiles, normalizers and fitted SSS observers must not be refitted separately on the descendants or on TEST.
2. **Compare fixed pretrained endpoints.** Register one weight set and native inference rule per model. Use identical conditions, observed entries, target coordinates, masks and weights for every model. Declare the constituent fields of each physical query before comparing errors. First tabulate the pooled MSE of *each* constituent beside the pooled readout error for every endpoint. Scalar queries use the mean of the per-condition absolute errors in this example. The demand map uses the square root of the pooled, native-area mean squared map error. Next repeat the ordering separately within each matched condition using those same fixed models. Differences across the endpoints can reflect architecture, training and inference conventions together.
3. **Measure the repair within a lineage.** Start the child at the exact pretrained checkpoint and keep preprocessing, observation handling, solver and member law fixed. Compare State, complete Scale and Shape with the same observer, report all field errors, then apply the original application query and fixed decision rule. For ensembles apply the query to each independently generated member before aggregation. Specify whether the reported quantity is a mean forecast error, paired member error or fair distributional score. Use a same-start native-objective continuation when attributing a benefit to the choice of training objective.
4. **Report what changes a decision.** Include quantities in physical units, matched signed differences and uncertainty that respects repeated times or trajectories. For alarms show misses, false positives, distinct reference excursions and delay where consecutive time coverage permits. Systematically sampled frames can measure frame classification but cannot locate the true onset between samples. A new dataset with another physics task contributes its own result, including when coherence improves and the downstream task worsens.

**Minimum return package.** Supply one row per model, checkpoint, sampled condition and query with its reference value, predicted member values or reproducible score, fieldwise errors and observation identity. Include the pooled endpoint table for each readout, the number of eligible endpoint pairs and reversals at both aggregation levels, and one paired pretrained/repair visualization with a reserved physical query. On reconstruction maps annotate native-mask RMSE or relative L2 against the reference. Those items allow collaborators to check which scientific gains recur across systems and what they cost. [Combustion study and data tables](README.md)


## Reproduce the two endpoint comparisons

On the matched combustion panel, pair the six endpoint summaries in all 15 possible ways for each readout. A model dominates a pair when its MSE is strictly smaller for **every** constituent field. If its physical readout error is larger, count a reversal. If the constituent MSEs favor different models, or any constituent MSE is tied, exclude the pair from the strict comparison and report the counts. Keep a tie in the physical readout error among eligible pairs and report it separately. For a noisy external measurement, choose and report any practical tie tolerance before comparing models. This example uses exact comparisons on the recorded values.

Repeat the calculation separately on each of the 100 frames to obtain 1,500 candidate pair–frame comparisons per readout. This asks whether the field ranking holds on each individual condition. The pooled calculation asks whether the ranking holds for selecting an endpoint by its average performance. For example, pooled hot CO burden agrees with strict constituent-field dominance in all 11 eligible pairs. Within frames its ordering reverses in 306 of 1,163 eligible comparisons. Pairs share endpoints and adjacent frames can share flow structures. The counts describe this panel. For uncertainty across a target population, resample independent simulations or defensible temporal blocks while keeping all endpoints paired.

Run the following code from the study directory with Python and pandas. Use the native MSE columns for the physical fields named in each query. For oxygen demand, taking the square root of the mean squared map error preserves its ordering.

```python
from itertools import combinations
import pandas as pd

frames = pd.read_csv("evidence/pretrained_condition_metrics.csv")
assert not frames.duplicated(["frame", "model"]).any()
assert frames.groupby("model").size().eq(100).all() and frames["model"].nunique() == 6
assert frames.groupby("frame").size().eq(6).all()
pooled = frames.groupby("model", as_index=False).mean(numeric_only=True)
queries = [
    ("Hot CO", ["native_mse_CO", "native_mse_T"], "hot_co_abs_error"),
    ("CO carriage", ["native_mse_CO", "native_mse_U1"], "co_carriage_abs_error"),
    ("Oxygen demand", ["native_mse_CH4", "native_mse_CO"], "oxygen_demand_mse"),
]

def compare(groups, fields, error):
    eligible = reversed_order = mixed = field_tie = readout_tie = 0
    for group in groups:
        for left, right in combinations(group.itertuples(), 2):
            field_diffs = [getattr(left, f) - getattr(right, f) for f in fields]
            if 0 in field_diffs:
                field_tie += 1
                continue
            if min(field_diffs) < 0 < max(field_diffs):
                mixed += 1
                continue
            eligible += 1
            dominant, other = (left, right) if max(field_diffs) < 0 else (right, left)
            query_diff = getattr(dominant, error) - getattr(other, error)
            reversed_order += int(query_diff > 0)
            readout_tie += int(query_diff == 0)
    return reversed_order, eligible, mixed, field_tie, readout_tie

for label, fields, error in queries:
    print(label, "pooled", compare([pooled], fields, error))
    print(label, "within frame", compare((g for _, g in frames.groupby("frame")), fields, error))
```

The first two outputs for each level give reversals and eligible comparisons. For hot CO they are 0/11 and 306/1,163, for CO carriage 3/13 and 393/975, and for oxygen demand 0/13 and 14/1,193. The remaining outputs give mixed field orderings, field ties and readout ties. The same rule applies to a three-field query by supplying all three constituent columns. [Pooled endpoint values](evidence/endpoint_query_comparison.csv) · [Counts for all six physical readouts](evidence/endpoint_order_summary.csv)
