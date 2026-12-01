# Talking script — D1 presentation

About 9–10 minutes. Read it top to bottom, one block per slide. Each block is what you say while that slide is on screen.

---

**Slide 1 — Title**

Good afternoon. We're Bhupinder Bhattarai and Yatish Karkera, from CSCI 6686, Big Data Analytics. Our project is predicting wildfire occurrence in British Columbia — whether a fire will start tomorrow, in a given square of the province, using daily weather and fire-weather codes. This is our proposal — the plan, not the results.

**Slide 2 — The Problem**

First, why this problem matters.

**Slide 3 — Fires are getting bigger**

The average year now burns six times more than a decade ago. 2023 was the worst season on record — 2,217 fires, 2.84 million hectares burned, more than double the previous record from 2018. And this isn't one bad year — the chart shows the average has shifted. The question isn't whether big fire years will come back, but when.

**Slide 4 — Real cost to society and the province**

One bad fire year cost about five to six percent of everything British Columbia spent — and around 400 homes and structures were destroyed in 2023, about half of them around Kelowna. Fighting the 2023 fires alone cost 1.1 billion dollars. The full cost — damage, health, lost work, evacuation — is estimated at four to five billion; the Canadian Forest Service puts it at one and a half to twenty times the firefighting bill. And look at where the money goes: 47 million a year on prevention, against 238 million running the fire service. We spend far more fighting fires than preventing them — which is exactly why predicting where the next one starts is worth doing.

**Slide 5 — The Research Question**

So what exactly are we trying to predict?

**Slide 6 — Can today's weather predict tomorrow's fire?**

Can today's weather predict tomorrow's fire? We divide BC into squares of 0.25 degrees — about 25 kilometres each. For each square, each day, we ask one yes-or-no question: does a fire start here tomorrow? The weather and the fire-weather codes we have today are the inputs. Why it matters: if it works, BC Wildfire Service's six fire centres can move crews and aircraft a day earlier — and earlier action means smaller fires and lower cost.

**Slide 7 — The Literature**

Before building anything, we checked what the literature says.

**Slide 8 — What five papers agree on**

Five papers, and they agree on three things. First, the same question — will a fire start here, tomorrow, one square at a time. Second, the same features — fire-weather codes and weather are the base, and fuel, soil moisture, vegetation and ignition — lightning, roads, population — do the separating. Third, the same limit: low precision. Fires are rare, so at real-world rates every model scores small — the big numbers you see in papers come from balanced test sets. The models they use are the same families we plan to use: logistic regression and logistic GAMs, random forest and XGBoost, and some deep learning. Our project is built on exactly these three lessons.

**Slide 9 — The Dataset**

Next, the data.

**Slide 10 — Five build it, three check it**

Five datasets build the model, three check it. The two main ones: ERA5-FWI-SN — daily fire-weather codes, 70 files, 1.7 gigabytes, 4.7 million square-days — and the National Fire Database, 15,308 BC fires, which gives us the labels: did a fire start or not. Then storm data for lightning, the road atlas and WorldPop population for human fires. The checks: CWFIS weather stations, BC Wildfire incident counts, and the six fire centre boundaries. The Big Data part: the volume is in the millions of rows, the variety is five different formats that had to be joined onto one grid, and the work is in turning 90 separate files into a single panel.

**Slide 11 — A First look at the data**

Before modelling, we took a first look at the data.

**Slide 12 — FWI is a signal, but it can't predict alone**

Fire weather is a real signal. The fire rate climbs thirteen times from the lowest FWI band to the highest. Fire days had a median FWI of 14.5, against 2.4 for no-fire days. But look at the overlap — a quarter of all fires start at low FWI, and even at FWI 30 and above, 98.8 percent of square-days have no fire. So FWI is a signal, but it can't predict alone.

**Slide 13 — The seven codes repeat each other**

The seven codes repeat each other. DMC and BUI move almost together — a correlation of 0.98 — and so do ISI and FWI, and FWI and DSR. They carry about four or five distinct signals, not seven. The odd one out is DC, the drought code, which marches on its own — and that's exactly why it's worth keeping. The point: codes that move together add less — once the model has seen one, the other tells it almost nothing new.

**Slide 14 — Place and time matter as much as the weather**

Place and time matter as much as the weather. The South-Interior holds 75 percent of all fires — yet the North-Interior, the driest by FWI, is quiet. And years are not alike: 2020 was the quietest, 2023 the busiest. So location, fuel and ignition matter, not just the weather.

**Slide 15 — Lightning and human fires behave differently**

Lightning and human fires behave differently. Lightning starts about two-thirds of all fires — and it's the harder half to predict. Human fires happen where people are: a typical human-fire square has about 25 times the population of a typical lightning-fire square.

**Slide 16 — What that means for the method**

So what do these findings mean for the method? Six links. FWI climbs smoothly with no sudden cutoff — so we start with logistic regression, the most explainable model. The codes repeat each other, and place matters — so we try decision tree and random forest, to see whether thresholds and interactions add anything. Fires are 1 in 413, and years are not alike — so we judge on recall and PR-AUC on whole unseen years, never accuracy, and break results down by region. 99.76 percent of square-days have no fire — so we keep the always-predict-no-fire baseline: 99.76 percent accuracy, zero recall, so every real model has to beat doing nothing. FWI can't predict alone — so we add what it misses: roads and population for human fires, storm data for lightning fires. And lightning and human fires behave differently — so we explore modelling them separately and combining the alarms.

**Slide 17 — What We Plan To Do**

That brings us to the plan itself.

**Slide 18 — Four steps from the question to the answer**

Four steps from the question to the answer. One: ask it as a prediction — will a fire start in this 25-kilometre square tomorrow, yes or no. Two: build the square-day panel — seven FWI codes, plus roads, population and storm data. Three: try the models in order — baseline, logistic regression, decision tree, random forest, then lightning and human specialists. Four: judge on unseen years — train on 2015 to 21, validate on 2022–23, test 2024 once. Recall and PR-AUC, never accuracy. And one guardrail: the plan is fixed before the test year is touched. Nothing on this slide is a result.

**Slide 19 — The Implementation**

How do we build it?

**Slide 20 — Spark does the heavy lifting, Pandas keeps it honest**

Spark does the heavy lifting, Pandas keeps it honest. Raw data comes in — ERA5 NetCDF, NFDB fire points, storm data, roads, population. xarray flattens the NetCDF grids into rows, and Parquet stores the panel. PySpark joins the panel and trains the models with MLlib. And Python, Pandas and scikit-learn run the same models on one machine — the honest comparison. Dask is our third candidate, compared from documentation only, not run. And the scaling experiment — 25, 50 and 100 percent of the data — tests whether Spark is actually faster at this size. That's a hypothesis, not an assumption.

**Slide 21 — The Validation**

Finally, how do we know if any of it worked?

**Slide 22 — Judged at real-world rates, never on accuracy**

Judged at real-world rates, never on accuracy. Train on 2015 to 21, validate on 2022–23, test 2024 once. PR-AUC is the headline — how well the model ranks real fires above non-fires — because fires are only 0.242 percent of square-days. ROC-AUC is the supporting ranking number. The threshold is the cut-off that turns a probability into a yes or no, picked on validation and then fixed. Recall is how many real fires we catch; precision is how many of our alarms are real; F1 balances the two. Accuracy is printed but never the headline — always-predict-no-fire scores 99.67 percent and catches nothing. And each experiment answers a question: model comparison answers RQ1, the cause split RQ2, human and storm features RQ3, and scaling RQ4. Thank you — we're happy to take questions.

---

## If you only get 5 minutes

Keep the first line of every slide and drop the rest. Concretely:

- Slide 4: skip the 47M / 238M callouts — stop after "four to five billion".
- Slide 8: skip the models row — stop after "the big numbers come from balanced test sets".
- Slides 13–14: one line total — "the codes repeat each other, and place and time matter as much as the weather".
- Slide 16: one sentence — "the findings point to logistic regression first, then trees, judged on recall and PR-AUC on unseen years".
- Slide 20: skip the Dask bullet.
- Slide 22: cover only PR-AUC, recall, and accuracy — skip ROC-AUC, threshold, precision and F1.

## If they ask questions

**Why not just use the FWI danger ratings BCWS already publishes?**
FWI says how bad a fire would be *if* one starts. It doesn't say whether one will start — and a quarter of our fires start at low FWI. We predict the start, not the severity.

**Your precision is tiny — is the model useless?**
Precision is small because fires are 1 in 413 square-days. Every model scores small at real-world rates — the literature agrees. The honest comparison is against the 0.003 baseline, and we judge on PR-AUC and recall, not accuracy.

**Why Spark if Pandas might be faster?**
That's exactly what the scaling experiment is for — we test 25, 50 and 100 percent of the data rather than assume. The framework comparison is in the proposal; the measured result belongs to Deliverable 2.

**What about the 2024 results?**
This is a proposal — the test year hasn't been touched yet. The plan is fixed first, then we score 2024 once.

**What if the ECCC lightning data doesn't come?**
The ERA5 storm proxies are the fallback already built. Real strike data would only improve the lightning model — the plan doesn't depend on it arriving.

---

*Suggested split, if you and Bhupinder haven't agreed one yet: Bhupinder takes slides 1–10 (problem, question, literature, dataset); Yatish takes slides 11–22 (findings, methodology, implementation, validation).*
