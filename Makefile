# Everything runs on plain Python 3.9+; no packages to install.
PYTHON ?= python3

.PHONY: demo test evaluate docs serve

demo:      ## route a few example questions
	$(PYTHON) -m vemsvarar demo

test:      ## run the unit tests
	$(PYTHON) -m unittest discover -s tests

evaluate:  ## print the full evaluation report
	$(PYTHON) -m vemsvarar evaluate

docs:      ## regenerate docs/*.txt and the chart from the code
	$(PYTHON) -m vemsvarar evaluate > docs/evaluation.txt
	$(PYTHON) -m vemsvarar demo > docs/demo-output.txt
	$(PYTHON) scripts/make_chart.py

serve:     ## local web page on http://127.0.0.1:8000
	$(PYTHON) -m vemsvarar serve
