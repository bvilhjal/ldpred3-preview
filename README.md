# LDpred3 preview

LDpred3 fits polygenic scores from GWAS summary statistics and genotype data.

## Install

Use Python 3.10 or newer and Git. In a fresh virtual environment, the commands
below install LDpred3 with NumPy, allelign and PLDSC. The `fast` extra adds
Numba, SciPy and threadpoolctl.

```bash
git clone https://github.com/bvilhjal/ldpred3-preview.git
cd ldpred3-preview
python -m pip install "pldsc @ git+https://github.com/bvilhjal/PLDSC.git" ".[fast]"
```

## Run

Supply a tab-separated GWAS file (`gwas.tsv`) with columns `SNP A1 A2 BETA SE N`.
`A1` is the effect allele. Use a PLINK dataset on the same genome build
(`target.bed`, `target.bim`, `target.fam`). Pass the prefix without an extension.

```bash
ldpred3 --sumstats gwas.tsv --plink target --dry-run
ldpred3 --sumstats gwas.tsv --plink target --seed 1 --out prs.tsv
```

The first command checks the inputs. The second estimates linkage disequilibrium
from the target genotypes, fits the model and writes one score per person to
`prs.tsv`.

For a small target, add `--ld-prefix panel` to both commands to estimate LD
from a larger PLINK panel matched to the GWAS ancestry. Run `ldpred3 --help`
for more options.

## Tests

From the repository directory, run the tests on synthetic data.

```bash
python -m pip install ".[test]"
python -m pytest -q
```

To include the Rust tests, first install the optional backend with
`python -m pip install ./native` (Rust 1.98 or newer).

[MIT license](LICENSE)
