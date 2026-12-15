# Demo data

Two frames that share a schema, so a demo can load both and score one against
the other.

| File | Rows | What it is |
| --- | --- | --- |
| `heart_disease_cleveland.csv` | 303 | Real patient records, unmodified download |
| `heart_disease_synthetic.csv` | 500 | Generated from the real data by `examples/demo_data.py` |

`examples/demo_data.py` loads both and maps the integer codes to the labels
from the UCI attribute description, so plots read `male` / `asymptomatic`
instead of `1` / `4`. The CSVs keep the original codes.

## The real data

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989).
*Heart Disease* [Dataset]. UCI Machine Learning Repository.
<https://doi.org/10.24432/C52P4X>

Cleveland subset, 303 patients, 13 features and a disease severity target. The
file is the `data.csv` export from <https://archive.ics.uci.edu/dataset/45/heart-disease>,
md5 `76070e73f7a11f836ae4171265c9f915`. See the licence section below before
you reuse it.

Six values are missing: four in `ca`, two in `thal`. They are left in place
because real data has holes in it.

## The synthetic data

A Gaussian copula. Each column is mapped to normal scores, the correlation
matrix of those scores is used to draw correlated samples, and the samples are
pushed back through the empirical marginals. Marginals therefore come out very
close to the real ones and nothing lands outside the observed range.

What it does not capture is dependence beyond the monotone kind. That is why
the demo scores ~96 on distribution and ~55 on correlation: the gap is the
model, not a bug. It also has no privacy guarantee. Do not treat this as a
de-identified release of the real data.

Regenerate with:

```bash
python examples/demo_data.py --n-samples 500 --seed 42
```

If you want a stronger generator, swap `make_synthetic` for SDV's
`GaussianCopula` or `CTGAN`. The rest of the demo only needs a `DataFrame`.

## Other datasets that work

| Dataset | Source | Licence |
| --- | --- | --- |
| Breast cancer Wisconsin | `sklearn.datasets.load_breast_cancer` | ships with scikit-learn, no download |
| Pima Indians diabetes | UCI ML Repository | CC BY 4.0 |
| NHANES | CDC | public domain |
| CDISC pilot study | <https://github.com/cdisc-org/sdtm-adam-pilot-project> | free to use, but the terms forbid modification, so don't vendor it |
| MIMIC-IV | PhysioNet | credentialed access only, not open |

Only the first row needs no network access. The breast cancer data is all
numeric, so it exercises less of syndat than the heart data does.

## Licence

Both CSVs in this folder are licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), separately from the
MIT licence that covers the code. The synthetic file is derived from the real
one and carries the same licence. `THIRD_PARTY_NOTICES.md` at the repository
root has the attribution, the source URI and the disclaimer that CC BY requires;
keep them with the files if you copy them elsewhere.
