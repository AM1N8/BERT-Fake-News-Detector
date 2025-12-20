#!/bin/bash
# LaTeX compilation script for the research paper

echo "Compiling LaTeX document..."

# First pass
pdflatex -interaction=nonstopmode main.tex

# Generate bibliography
bibtex main

# Second pass (resolve references)
pdflatex -interaction=nonstopmode main.tex

# Third pass (finalize)
pdflatex -interaction=nonstopmode main.tex

# Clean up auxiliary files
rm -f *.aux *.log *.bbl *.blg *.out *.toc *.lof *.lot

echo "Compilation complete! Output: main.pdf"
