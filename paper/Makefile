# Manuscript build. Run from paper/.
#   make tables figures            regenerate every table, macro and figure from results/ (CPU, seconds)
#   make arxiv arr aaai src issta  compile the five versions into build/<version>/
#   make dist                      one zip per venue in dist/ (PDF + exact sources) and the blogpost zip
#   make clean
LATEXMK = latexmk -pdf -interaction=nonstopmode -halt-on-error

.PHONY: all tables figures arxiv arr aaai src issta arxiv-bundle dist clean

all: tables figures arxiv arr aaai src issta

tables:
	cd .. && python3 paper/scripts/make_tables.py

figures:
	cd .. && python3 paper/scripts/make_figures.py

arxiv:
	mkdir -p build/arxiv && $(LATEXMK) -outdir=build/arxiv main_arxiv.tex

arr:
	mkdir -p build/arr && $(LATEXMK) -outdir=build/arr main_arr.tex

aaai:
	mkdir -p build/aaai && $(LATEXMK) -outdir=build/aaai main_aaai.tex

src:
	mkdir -p build/src && $(LATEXMK) -outdir=build/src main_icse_src.tex

issta:
	mkdir -p build/issta && $(LATEXMK) -outdir=build/issta main_issta.tex

# arXiv wants the LaTeX source with the .bbl, figures as PDF, no absolute paths, only [A-Za-z0-9_+-.,=] in file names.
arxiv-bundle: arxiv
	rm -rf build/arxiv_submission && mkdir -p build/arxiv_submission/sections build/arxiv_submission/tables build/arxiv_submission/figures
	cp main_arxiv.tex numbers.tex refs.bib acl.sty acl_natbib.bst build/arxiv_submission/
	cp build/arxiv/main_arxiv.bbl build/arxiv_submission/
	cp sections/*.tex build/arxiv_submission/sections/
	cp tables/*.tex build/arxiv_submission/tables/
	cp figures/*.pdf build/arxiv_submission/figures/
	cd build/arxiv_submission && tar czf ../arxiv_submission.tar.gz .
	@echo "bundle: build/arxiv_submission.tar.gz"

dist: all arxiv-bundle
	python3 scripts/make_dist.py
	cp build/arxiv_submission.tar.gz dist/arxiv_source.tar.gz

clean:
	rm -rf build

msr:
	mkdir -p build/msr && $(LATEXMK) -outdir=build/msr main_msr_rr.tex

srw:
	mkdir -p build/srw && $(LATEXMK) -outdir=build/srw main_eacl_srw.tex
