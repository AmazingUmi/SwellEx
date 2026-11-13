TEX_MAIN := main

.PHONY: all pdf clean distclean

all: pdf

pdf:
	latexmk -pdf $(TEX_MAIN).tex

clean:
	latexmk -c $(TEX_MAIN).tex
	rm -f $(TEX_MAIN)Notes.bib

distclean:
	latexmk -C $(TEX_MAIN).tex
	rm -f $(TEX_MAIN)Notes.bib
