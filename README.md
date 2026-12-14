# A quantitative failure of the Mertens inequality in quartic fields

**Kenan Jiang** · Preprint

[Read the paper](main.pdf) · [LaTeX source](main.tex) · [In the collection](https://github.com/LabmemJiang/math/tree/main/quartic-mertens)

For every quartic number field of absolute discriminant $D$, the upper limit of $|M_K(x)|/\sqrt{x}$ exceeds $1+1/(1000D)$. A residue estimate covers large discriminants. A lattice enumeration reduces the remaining cases to 6,996 groups, of which 6,914 admit finite witnesses and 82 require sums over zeros.

## Reproduce the calculations

Use Python with [python-flint 0.9.0](https://pypi.org/project/python-flint/0.9.0/). Keep both CSV files with the Python modules in [certificate](certificate/). The first command checks the main theorem. The others check error estimates and individual fields. Section 9 gives instructions for splitting the computation. Run from the repository root.

```sh
python -B certificate/verify.py
python -B -S certificate/audit_bounds.py
python -B certificate/single725.py
python -B certificate/audit_zeros.py --compare
python -B certificate/crosscheck.py
```

## Build the paper

The source uses the AMS article class and includes the bibliography. With TeX Live, run the command twice from the repository root. Replace `OUTPUT_DIRECTORY` with an existing directory outside the repository.

```sh
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=OUTPUT_DIRECTORY main.tex
```
