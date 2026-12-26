# Certified attention-head rankings

[Verify](#verify-the-results) · [Data](#explore-the-data) · [Protocol](PROTOCOL.md) · [Cite](#cite-this-work) · [Licenses](#licenses)

**How far can a shared donor move before two attention heads tie?** Starting from the same perturbed donor, we move one head at a time one eighth of the way towards its clean activation. We compare the gains in a logit difference while holding the model weights and clean activations fixed.

[![Gain from the joint bound versus the remaining gap. GPT-2 has a wide spread of gains, while Olmicro has smaller gains and some larger gaps. The panels use different scales.](figures/Figure_1.png)](figures/Figure_1.pdf)

*Figure 1 · Each point represents one comparison. Moving right means a larger gain in certified radius. Moving down means a tighter bracket on the first tie. The inset magnifies 24 GPT-2 points. [Open the vector figure](figures/Figure_1.pdf).*

## When a larger radius changes the answer

The final bound increased the certified radius in **all 80 comparisons**. Whether that increase settles a decision depends on the budget. At half the reference distance, five GPT-2 comparisons moved from unresolved to certified.

| Example | Separate | Final | Upper | At ½ |
| :--- | ---: | ---: | ---: | :--- |
| GPT-2 · 8620 · (0, 2) | 0.468790 | **0.530558** | 0.603261 | Certified |
| Olmicro · 609 · (7, 11) | 0.218445 | **0.220760** | 0.586786 | Unresolved |

For item **8620**, the final radius crosses 0.5. For **609**, 0.5 still lies between the final radius and a verified reversal. These two examples were selected after inspection. The [full table](expected/table_3.tsv) reports outward-rounded endpoints.

## Verify the results

Use **Python 3.11 or later** with assertions enabled. Both checks run offline with the standard library. They need no model weights, accelerator or package installation.

Start in the directory containing the extracted folder. If you renamed the folder, adjust the first line.

```sh
cd shared-donor-ranking
python3 -B -S reproduce.py --check
python3 -B -S check_budgets.py
```

The first command after `cd` checks the [file manifest](manifest.tsv), verifies the archived evidence and rebuilds nine outputs in temporary storage. All nine must match [the reference files](expected/) byte for byte. The second checks [four budget counts](decisions/budgets.tsv) and [six changes of decision](decisions/changes.tsv) using exact integer endpoints.

| Centre checks | Comparisons | Certificate stages | Search rays | Sign probes |
| ---: | ---: | ---: | ---: | ---: |
| 3,720 | 80 | 360 | 160 | 320 |

The checks start from recorded numerical enclosures. They verify selection, inequalities, reversal brackets, derivative bounds and the reported summaries. Recomputing enclosures from weights or repeating the search would also require the original activation states and model-specific computations.

## Explore the data

The models share **20 prompts** from the MIB-Bench indirect object identification task. GPT-2 Small contributes three pairs per prompt at block 11. Olmicro-810M-Base contributes one at block 14. Comparisons share prompts and heads, so the panel cannot isolate a population effect of architecture.

| Question | Evidence | In the paper |
| :--- | :--- | :--- |
| Which pairs qualified? | [Panel](data/panel.tsv) · [Centre scores](data/centres.tsv) | [Table 1](expected/table_1.tsv) |
| How much did the radius increase? | [All 80 comparisons](expected/cases.tsv) · [Stages](expected/stages.tsv) | [Table 2](expected/table_2.tsv) · [Figure 1](figures/Figure_1.pdf) |
| How close was the first tie? | [Reversal brackets](expected/rays.tsv) | [Table 3](expected/table_3.tsv) · [Figure 2](figures/Figure_2.pdf) |
| How long did the computation take? | [Worker sessions](data/sessions.tsv) · [Durations](data/durations.json) | [Table 4](expected/table_4.tsv) · [Figure 3](figures/Figure_3.pdf) |

### Decisions at two budgets

These budgets were examined after the results were available. **Separate** and **final** count certified comparisons at successive stages. The last three columns count cases with a final certificate, a verified reversal inside the budget or an unresolved order.

| Budget | Model | Separate | Final | Reversal | Unresolved |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 1/15 | GPT-2 | 40 | 40 | 20 | 0 |
| 1/15 | Olmicro | 18 | **19** | 1 | 0 |
| 1/2 | GPT-2 | 0 | **5** | 53 | 2 |
| 1/2 | Olmicro | 0 | 0 | 15 | 5 |

At 1/15, the separate bounds certified 58 comparisons and the final bounds certified 59. The additional case was Olmicro item 4737. At 1/2, the joint quadratic step at the final LayerNorm certified five of the seven previously unresolved GPT-2 comparisons. Daggers in [Figure 2](figures/Figure_2.pdf) identify the six changes across both budgets.

Each budget is relative to the clean-to-donor distance in the two projected head spaces. For a budget of 1/m, the check multiplies each endpoint numerator by m. If the lower product reaches 2¹²⁸, the order is certified throughout the ball. If the upper product is at most 2¹²⁸, the ball contains a verified reversal. Otherwise the order remains unresolved.

### Rebuild the tables and figures

From the same parent directory, choose a fresh output folder. The Python command writes the nine checked files and the two drawing sources. The last two commands require pdfLaTeX with standalone, TikZ, STIX and Helvetica, plus Poppler.

```sh
cd shared-donor-ranking
python3 -B -S reproduce.py --output reproduced
cd reproduced
pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error artwork.tex
pdfseparate artwork.pdf Figure_%d.pdf
```

The [plot coordinates](expected/panel.tex) and [drawing code](figures/charts.tex) describe this fixed panel. Figure 3 shows completed comparisons. Table 4 also includes the interrupted attempt. Fonts and PDF metadata can affect the bytes of regenerated figures.

To reconstruct the original prompt selection, follow the [panel protocol](PROTOCOL.md#reconstruct-the-panel). This optional check uses the training file, two tokenizers and [one pinned dependency](requirements-panel.txt). The [data dictionary](PROTOCOL.md#what-the-arithmetic-check-reads) explains the evidence fields and the fixed-point arithmetic.

## Cite this work

Bahadır Yüzbaşı. *Certified stability of pairwise attention-head rankings in Transformers*. Numerical evidence and reproducibility code, version **0.61**. [Citation metadata](CITATION.cff).

## Licenses

[LICENSE.md](LICENSE.md) lists the terms for each file. The distinction is easiest to see in Figure 1.

- **[MIT](LICENSE.md#mit-license)** covers the Python scripts, supporting files and figure source code, including [charts.tex](figures/charts.tex).
- **[CC BY 4.0](LICENSE.md#research-materials)** covers the original data compilation, results, rendered figures and research documentation, including the [plot coordinates](expected/panel.tex) and [Figure 1](figures/Figure_1.pdf). Credit Bahadır Yüzbaşı, link to the source and license, retain applicable notices and indicate any changes.

[Third-party materials](LICENSE.md#third-party-materials) retain their respective terms.
