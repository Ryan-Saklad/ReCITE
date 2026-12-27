# ReCITE · ACL 2026

[Can Large Language Models Infer Causal Relationships from Real-World Text?](https://aclanthology.org/2026.acl-long.1003/)

ReCITE evaluates how well language models reconstruct causal graphs from academic articles. The benchmark contains 292 articles and their authors’ diagrams.

## Explore the benchmark

Open [index.html](index.html) in a browser. The project page, [published results](paper.html) and [sample explorer](explore.html) work offline.

- Compare the predictions for the same article with [the number of nodes](explore.html#s=1&m=opus) or [the node names](explore.html#s=1&m=opus&metric=named) provided.
- [Compare two models](explore.html#model=opus&axis=m.gpt&sort=gap.-1) or [compare judges](explore.html#model=r1&axis=j.flash&sort=gap.-1) on shared answers.
- Search by title, author, journal or node. Select a model above the article list to change the score column. Download the filtered scores as a CSV.

## Scoring

The explorer averages available scores across the selected articles. The standard experiment uses DeepSeek v3.2 as the primary judge. The node-name experiment compares sets of directed edges, counting each pair once. The [research repository](https://github.com/Ryan-Saklad/ReCITE) contains the prompts, model runners and evaluation code.

## Preview and test

Open `website/index.html` from a local checkout. For a pull request, download `recite-website-preview` from the **Website** workflow run, unzip it, and open `index.html`. The preview expires after 14 days.

To run the same checks locally, use Python 3.13 and Node.js 24 from the repository root.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r website/tools/requirements.txt
python -m pytest -q website/tools tests/test_judge_selection.py tests/test_result_coverage.py \
  tests/test_paper_alignment.py::test_paper_fine_grained_results_match \
  tests/test_paper_alignment.py::test_paper_name_assisted_results_match
node --check website/recite.js
node --check website/home.js
node --check website/explore.js
node --test website/tools/paper.test.cjs
node website/tools/stage.cjs dist
```

Use a fresh output directory for each build. The packaging script copies only the three pages, their scripts, styles, assets and indexed sample files. Open `dist/index.html` to check the packaged site.

The tests compare the explorer with the benchmark's published values for Tables 3 and 4, check other paper tables and figures, and verify the sample data and shared navigation. To update that navigation, edit `website/tools/header.cjs` and run `node website/tools/header.cjs`.

## GitHub Pages

The [Website workflow](../.github/workflows/website.yml) checks every pull request targeting `master`. Pull requests only produce a downloadable preview. For initial publication, set **Settings → Pages → Build and deployment → Source** to **GitHub Actions**. Once Pages is enabled, a push to `master` deploys the site after the checks pass. To publish an already merged revision, run **Actions → Website → Run workflow** on `master`.

## Rebuild the paper snapshot

The site and CI use the committed files. Rebuilding the derived scores separately requires the original `recite_project_page.zip` and a directory containing `test.parquet`, `responses.parquet` and `evaluations.parquet` from [the pinned dataset](https://huggingface.co/datasets/RyanSaklad/ReCITE/tree/ab762f03351381f00fa7daea24d4d2db759dbeb7). The builder verifies all four inputs by SHA-256. The original snapshot used [ReCITE at 1e1b3f7](https://github.com/Ryan-Saklad/ReCITE/tree/1e1b3f7f6e276110532e70ada39837dd61e87436).

```sh
PYTHONPATH=src python website/tools/build_paper.py /path/to/recite_project_page.zip /path/to/parquet-files --output /path/to/scratch-data
```

This writes `index.js` and `s/*.js` in the output directory. Omit `--output` to update those files in `website/data/`. The raw response files in `website/data/r/` come from the original archive.
