# ReCITE · ACL 2026 release fixtures

These files identify the released inputs behind the [published tables](https://aclanthology.org/2026.acl-long.1003/) and the [initial website snapshot](https://github.com/Ryan-Saklad/ReCITE/tree/ebddf78c624a20fefe131dcf14280828ceada012/website). The [manifest](manifest.json) records the research and website revisions, input digests, task identifiers, judge and model keys, and scoring conventions. These are the released implementations. The complete original evaluation environment is unknown.

## Membership

[answers.csv](answers.csv) is a projection of the [pinned release](https://huggingface.co/datasets/RyanSaklad/ReCITE/tree/ab762f03351381f00fa7daea24d4d2db759dbeb7) for the ten models in Tables 3 and 4. Each row identifies one article and model. IDs are source IDs, independent of file order.

- `sample_id` is the article ID in `test.parquet`. The 292 IDs span 1 through 294, skipping 63 and 74.
- `standard` and `named` identify rows in `responses.parquet` for the two generation tasks. There are 2,899 standard responses and 2,898 names-given responses.
- `v3`, `flash`, `r1` and `glm` identify rows in `evaluations.parquet` linked to the standard response. DeepSeek v3.2 supplies the 2,899 primary judgments. Flash, R1 and GLM supply 595, 959 and 66 alternate judgments respectively.
- Blank cells mean no matching record. For example, sample 231 has a standard Qwen answer and no corresponding names-given answer. An answer with zero predicted edges has its own ID.

The membership export uses `membership()` in [verify_release.py](../../../website/tools/verify_release.py). It selects the manifest's models and tasks and joins each judgment to its response ID within the same sample and model. The two YAML files are the original `evaluation_answer` fields. [named.json](named.json) retains the reference graph and the response fields used for the names-given example. The inputs come from ReCITE by Ryan Saklad, Aman Chadha, Oleg Pavlov and Raha Moraffah, [CC BY 4.0](../../../LICENSE).

The original project archive supplies the layouts, article metadata, standard raw responses and graph annotations. The builder uses those inputs and the three Parquet files to regenerate the index and sample scripts. The [Figure 2](../../../website/tools/lenient_figure2_fixed.csv) and [Figure 15](../../../website/tools/strict_figure15_fixed.csv) CSVs are fixed publication inputs. No ZIP, Parquet files or model calls are required for the website tests.

## Worked examples

### Standard task · sample 90

The judge is DeepSeek v3.2. Both examples have five predicted nodes, five predicted edges, five reference nodes and six reference edges. Combine node and edge precision in proportion to their prediction counts. Combine recalls using the corresponding reference counts. Take the harmonic mean of those two combined scores.

| Evaluation | Response | Node P / R | Edge P / R | Overall P / R | Overall F1 |
|---|---|---|---|---|---|
| [30249](evaluation-30249.yaml) · R1 | 2198 | 1 and 5/9 | 7/10 and 17/72 | 17/20 and 151/396 | 2567/4876 |
| [31099](evaluation-31099.yaml) · Opus | 3507 | 29/30 and 1/2 | 23/30 and 2/3 | 13/15 and 13/22 | 26/37 |

For R1, the node recall sum is 2.5 over an importance weight of 4.5. The six edge recalls are 5/12, 1 and four zeros. The five edge precisions are 1, three values of 5/6 and zero. Four extra edges and four missed edges give paper SHD 8. The research scorer also counts one reversed edge for SHD 9. Both normalize by 5 × 4 = 20. For Opus, the two extra edges give SHD 2 in both calculations.

### Node names given · sample 143

Opus response 5084 uses the stored correction. In alphabetical, one-based node order the reference and prediction each have six directed pairs, five shared. The reference alone contains 2 → 4 and the prediction alone contains 4 → 5. SHD is 2.

The historical binary precision–recall curve uses 25 adjacency entries. Its (precision, recall) points are (6/25, 1), (5/6, 5/6) and (1, 0). The area is 64/75 and the mean of the six coordinates is 293/450. Their harmonic mean is approximately 0.738631. These expectations are calculated independently of the published constants.

## Verification

From the repository root, the [website checks](../../../website/README.md#preview-and-test) run the research parser and scoring code, verify membership and compare all 180 Table 3 and 4 values to the site. Lightweight CI checks the exact adjacency matrices before supplying the fixed curve at the external CDT library boundary. With the research development dependencies installed, run the same example with the actual CDT library.

```sh
python -m pytest -q tests/test_paper_alignment.py::test_named_response_with_cdt
```

With Python 3.13, PyArrow and local copies of the three pinned Parquet files, check the input digests, rejoin every ID and compare the fixture contents to the source rows.

```sh
python website/tools/verify_release.py /path/to/parquet-files
```

The [snapshot rebuild](../../../website/README.md#rebuild-the-paper-snapshot) additionally checks the original project archive. Keep this release fixed when adding a later benchmark version.
