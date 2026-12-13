# CasMotif Research Paper Manuscript

LaTeX source for **"CasMotif: Forecasting Information Cascades from Streaming Causal Motifs"**, modeled on a two-column conference layout (WWW / KDD / CIKM style).

## Files
- `main.tex` — Complete 11-page manuscript (Abstract, Sections 1–6, TikZ Figures 1–2, Algorithm 1, PGFPlots Figure 3, and Tables 1–6).
- `references.bib` — 37 verified references (36 peer-reviewed published papers including all 8 Milo motif-lineage works + Ba et al. 2016 Layer Normalization).

## Build Locally or on Overleaf
```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
