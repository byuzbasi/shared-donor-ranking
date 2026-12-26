# Protocol and data dictionary

## Reconstruct the panel

The optional check uses the original training JSON and the two tokenizer JSON files. Obtain them from the source repositories under their respective terms. Use the exact revisions below. The supplied [protocol](data/protocol.json) contains the expected SHA-256 values for all three files and identifies the weights by digest.

| Input | Revision | Filename in the command |
| --- | --- | --- |
| [MIB-Bench IOI](https://huggingface.co/datasets/mib-bench/ioi) training split | `e5f3468f3af4c0883be35cd3bced8c711c95d286` | train.json |
| [GPT-2 Small](https://huggingface.co/openai-community/gpt2) tokenizer.json | `607a30d783dfa663caf39e06633721c8d4cfcd7e` | gpt2.json |
| [Olmicro-810M-Base](https://huggingface.co/allenai/olmicro-810m-base) tokenizer.json | `20b0f7e2f60945e1c301a59587f093e934395854` | olmicro.json |

Use an environment with `tokenizers==0.22.2`. Put the three unmodified files in an `inputs` directory alongside the extracted repository. Only this optional step needs that dependency. The check reads the files without downloading or modifying them.

```sh
cd shared-donor-ranking
python3 -B reserve.py --train ../inputs/train.json --gpt2 ../inputs/gpt2.json --olmicro ../inputs/olmicro.json
```

[History](data/history.tsv) specifies the 34 previously used zero-based source indices and name orders. They determine all excluded source rows, texts and unordered name pairs. The check reconstructs each prompt from the source template and the original role assignments. IO denotes the indirect object and S the subject. The donor replaces the third occurrence of a name, changing S to IO. Each tokenizer must preserve length, change just that token and encode each name as a distinct single-token continuation.

Templates and records are sorted by SHA-256 of a decimal seed, a vertical bar and the template or index in UTF-8. Seeds are 1054603518 and 2234822727, respectively. Template bytes and numerical indices resolve ties. For each template the order IO_S_S precedes S_IO_S. Depth-first search returns the first assignment without a repeated name, text or record. It evaluates eligibility as needed, in the same order as the frozen selection. The [panel](data/panel.tsv) records positions from one, source indices from zero, ranks after historical exclusions and GPT-2 eligibility, token lengths and text digests. This check reproduces the panel without computing scores.

## From centre scores to pairs

For both networks, the target is the clean IO logit minus the clean S logit at the last position. Each intervention restores one eighth of a head. The perturbation budget is relative to the clean-to-donor distance measured in the product of the two projected head spaces. The two contributions remain separate when computing this norm. A feasible perturbation need not arise from a token sequence.

[Centres](data/centres.tsv) holds rational interval endpoints. S denotes the clean-partner difference, G the paired difference and D2 the squared reference distance. A strictly positive D2 lower bound and two matching strict signs qualify the pair. The common sign orients the paired margin throughout the ball. GPT-2 uses the first three eligible pairs in lexicographic order at block 11. Olmicro uses only heads (7, 11) at block 14 if eligible. Block and head indices start at zero. The sole unresolved sign belongs to GPT-2 item 8620, heads (5, 8). No record was replaced.

## What the arithmetic check reads

[Evidence](data/evidence.json.gz) is a gzip-compressed UTF-8 JSON list of 80 comparisons. Read the integer fields with arbitrary precision. The key combines architecture, panel position, source index and head pair. Each entry contains the selected centre in `unit`, measured seconds in `cost` and the following evidence in `packet`.

* **Lower bounds.** The ordered `lower` list has five stages for GPT-2 and three for Olmicro. The first, middle and last entries supply the baseline, separate and joint endpoints. The successive GPT-2 choices for the final LayerNorm use a norm remainder, absolute changes, signed terms within each arm, a joint quadratic candidate and the full joint candidate. Olmicro starts with a quadratic–cubic cross term, then bounds the mixed coefficients and finally refines the pure quartic coefficient. The archived stage names are preserved in [stages](expected/stages.tsv).
* **Inequalities.** Divide a radius tick by 2^128. Each stage uses the smaller endpoint of the oriented G interval as its positive margin `mu`. The accepted loss must fall strictly below it. The loss at the next tick must reach or exceed it. GPT-2 stores each loss as two hexadecimal strings for numerator and denominator. Olmicro stores rational strings and an additional exact accepted value. Failure of this test at the adjacent tick leaves the true radius undetermined.
* **Reversals.** Each entry in `witness.evidence.rays` records a direction `d`, its two projected squared norms, two probe steps and arm intervals. At step m, the slice change is m times d divided by 2^54. The check verifies the negative step numerator, reconstructs oriented gap intervals and checks opposite strict signs. Probe steps count ray increments, distinct from radius ticks. Gap integers use 80 fractional bits for GPT-2 and 57 for Olmicro. The Olmicro readout already incorporates orientation.
* **Radius brackets.** To recover the squared relative norm at step m, multiply the sum of `squares` divided by the sum of `ref` by m squared and by 2 raised to twice the difference between `reference_bits` and 54. The [ray file](expected/rays.tsv) gives floor and ceiling radius ticks at the reversal. The common upper endpoint is the minimum of one and the two outward-rounded reversal bounds. A reversal implies a tie by continuity.
* **Same-radius comparison.** The [GPT-2 check](expected/same_point.tsv) adds four common normalized shares to the smallest of the first three, four or five final-layer candidates at the accepted joint radius. Adjacent binary64 values enclose the stored ratios assuming correct rounding. All 60 four-candidate lower bounds exceed one by more than 4 × 10⁻⁸. The exact final loss passes. Olmicro stores results at each stage’s own endpoint and neighbour, so the same comparison cannot be made there.

## Reading the outputs

[Cases](expected/cases.tsv) contains exact ticks and display values. Lower endpoints round down and upper endpoints round up. Each percentage gain uses the increase in the joint endpoint divided by the named comparator, multiplied by 100. Each gap divides the same verified upper endpoint by the corresponding lower endpoint. Table 2 gives minimum and maximum values across selected comparisons. Table 3 rounds radii outwards to six decimal places. The [plot input](expected/panel.tex) supplies the numerical rows of Tables 2–4 and coordinates for all three figures.

[Sessions](data/sessions.tsv) contains capture, centre and pair durations in seconds. The nonzero status records an interruption after 77 completed comparisons on Olmicro item 9994. A redundant assertion required opposite signs for two coefficients. The amendment retained both individual sign checks and every mathematical bound. Only Olmicro items 9994, 1481 and 9456 used it. Table 4 includes the interrupted attempt. Figure 3 uses completed comparisons only.

[Durations](data/durations.json) separates active elapsed time through the last verified result from worker wall time and CPU time. The pause between sessions is excluded. Memory is the recorded peak in bytes. Timings describe the original computation with one thread per worker and sequential models. They combine searches and certificate stages and cannot isolate the cost of the last refinement.

The [manifest](manifest.tsv) covers each distributed file except itself. It detects changes relative to this copy. It does not authenticate the origin of a separately edited manifest.
