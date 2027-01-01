**English** | [Polski](README.pl.md)

![Name of the project, 414 handwritten digits that move on a flat map while a small network learns them, and the share of right answers growing to 87 percent](docs/assets/banner.webp)

[![CI](https://github.com/hapole0n/machine-learning-labs/actions/workflows/ci.yml/badge.svg)](https://github.com/hapole0n/machine-learning-labs/actions/workflows/ci.yml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-000080)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-008080)](pyproject.toml)

# Six machine learning labs, measured again

In lab 6 of my machine learning course five nearest neighbours named **45 of 45** test flowers, and 100% went into the answers.
Here the split is drawn 2000 times. The mean is **96.3%**, and all 45 are right in 15% of the splits.

**The film at the top** is an addition, the labs had no neural network. A network from this package learns ten digits. Its last
hidden layer has only two neurons, so every test picture has a place on a flat map. The background is the answer of the network,
the ink is the true digit. None of the 414 pictures was used for training. At the end 362 are right, 87%. With 20 different random
starts it is 85 to 92%. This start was chosen because its map is easy to read.

This repository goes through labs 2 to 7 in the same way. The algorithms are written in numpy and tested against scikit-learn,
scipy and statsmodels. The results are measured with repeated folds and intervals, and every number has a command that repeats it.

![Splits of 150 flowers drawn one after another, the histogram of right answers grows and shows that 45 of 45 is not the usual result](docs/assets/lab6_splits.webp)

*Each split takes 45 flowers for the test (in colour) and trains on the other 105. The red bar counts splits with the result of the lab.*

## What each lab says after the second look

| Lab | In the lab | Measured again |
|---|---|---|
| 2, scaling | the scaler has to be fitted on the training part only | scaling lifts five neighbours on wine from 69.6% to 96.1%. A scaler that also saw the test changes nothing in the first decimal |
| 3, polynomials | degree chosen by R2 on the training points | on 13 flowers R2 always prefers the highest degree, 8 of 8. Its median error on other flowers is 0.66 cm, a straight line has 0.21 cm |
| 4, no constant | R2 = 0.954 | such an R2 is compared with zero. On the diabetes data it prints 0.896, against the mean the same model has 0.490 |
| 4, ridge or lasso | lasso is better, powers up to 49 were not scaled | on an invented curve (200 draws, medians) the ridge error falls from 1513 to 5.1 points after scaling. Lasso has 2.1, a plain cubic 2.0 |
| 5, decision tree | 100% in training, 44 of 45 in the test | 93.6% in 100 folds (95% interval 89.9 to 97.3%). Three levels are enough: 94.7% |
| 6, K and C | chosen on the test flowers | chosen inside the training part: 95.7% (91.8 to 99.7%) |
| 6, ARIMA | the model (3,1,2) compared on the months of the fit | on CO2 it loses to a simple rule, "last year again plus growth": 2.26 against 0.69 ppm. A seasonal model has 0.49 ppm |
| 7, k-means | one start for every K | at K = 8 the lab stopped at a sum of squares of 51.2, the best of 200 starts has 46.3 |

The course files with exam grades, house prices and sales have no licence, so they are not published. Labs 3, 4 and the time
series are repeated on other data, and those rows compare the method, not the same numbers.

## The models side by side

![Accuracy with intervals for six models on iris, wine, breast cancer and digits](docs/assets/models.png)

Every setting (depth, K, C) is chosen by folds inside the training part. The part that gives the score never takes part in the
choice. The lines are 95% intervals, widened as Nadeau and Bengio proposed, because the folds share training data. On iris and
wine the intervals of all trained models overlap. On the tumours the tree (91.0 to 96.3%) ends just below the network (96.4 to
98.8%), all other pairs overlap. With 150 to 569 cases I cannot name a winner.

### New pictures or new people

![Digits: random folds against folds of consecutive blocks](docs/assets/writers.png)

The 1797 digits were written by 13 people. A random split puts one person on both sides, and the test becomes easier. The file
does not say who wrote what, but its description names 13 people. The pictures are assumed to stand in the order in which they
were collected, and one of 13 consecutive blocks is left out at a time. This is an approximation of a new person.

All five models lose something. The tree falls from 87.1 to 83.5%, the network from 97.5 to 95.4%, logistic regression from 96.7
to 94.8%. Nearest neighbours (98.8 to 98.1%) and the SVM (99.1 to 98.8%) lose least. The intervals of both kinds of folds overlap
for every model, so 13 people are too few to say how large the loss is.

## One film for every lab

**Lab 2, units.** Proline is counted in hundreds, alcohol in single percent, so without scaling alcohol does not count at all.

![The five nearest bottles of wine while the units change from raw to standardised](docs/assets/lab2_scaling.webp)

**Lab 3, the degree of a polynomial.** The curve comes closer to the 13 blue points and further away from all others.

![Polynomials of degree 1 to 8 through 13 flowers](docs/assets/lab3_degree.webp)

**Lab 4, lasso.** A growing penalty removes one measurement after another. With seven of ten the error is about the same.

![Weights of ten measurements while the penalty grows](docs/assets/lab4_lasso.webp)

**Lab 5, a tree.** Each question cuts an area in two. The last ones are asked for single flowers.

![A decision tree and its areas grow question by question](docs/assets/lab5_tree.webp)

**Lab 6, borders.** Few neighbours on the left and a large C on the right do the same: the border bends around single flowers.

![Borders of nearest neighbours and of an SVM](docs/assets/lab6_borders.webp)

**Lab 7, k-means.** The same data and the same steps, another start. The right one splits setosa and never leaves it.

![Steps of k-means from the best and the worst of 60 starts](docs/assets/lab7_kmeans.webp)

## Explained in depth: how a 100% happens

The 45 flowers of a test give a coarse scale: one flower is 2.2 percentage points. The 95% interval of 45 of 45 reaches down to
92.1% (Wilson), so the result never said more than "probably above 92%".

Then comes the choice. In the lab several variants were tried on the same 45 flowers, and the best one was named. Eight of them
are repeated here: support vector machines with a linear and an RBF kernel, and three values of K. In 24% of the 2000 splits at
least one of the eight gets 45 of 45. The mean of the best one is 97.2%, while no single variant is above 96.3%. The difference is
made by choosing on the test.

The repair is in [validation.py](src/mllabs/validation.py): `nested()` gives every candidate only folds of the training part, and
the outer test part is used once. A test in [test_measuring.py](tests/test_measuring.py) feeds it labels drawn at random. Choosing
on the test then reports more than 60% for pure chance, `nested()` stays near 50%.

```mermaid
flowchart LR
  A[all flowers] --> B[outer training part]
  A --> C[outer test part]
  B --> D[inner folds choose K or C]
  D --> E[fit on the whole outer training part]
  E --> F[score, once]
  C --> F
```

![Forecasts of ARIMA models on months they have not seen](docs/assets/forecast.png)

Time series need another kind of fold. A forecast is tested only on months after those of the fit, 17 times. In the lab the errors
were compared on the months of the fit, and there the first month alone, which has no predecessor, makes the error of the CO2
logarithm 0.25 instead of 0.002.

## What went wrong and what I changed

| Where | What was wrong | What changed |
|---|---|---|
| lab 6 | K and C chosen on the 45 test flowers | nested folds, 2000 splits, interval |
| lab 3 | the lab called degree 3 the best by R2 on the training points | error on flowers left out, 1000 draws |
| lab 4 | the model has no constant, so R2 and VIF are compared with zero. The VIF of 18.5 removed the number of bedrooms | both versions in `linear.py`. For the diabetes data the VIF of the body mass index is 1.5 with a constant and 55 without |
| lab 4 | two expensive houses removed, the gain shown on the test part | not repeated, the code only finds such rows |
| lab 7 | elbow curve from one start for each K | best of 200 starts. At K = 8 only 10% of the starts come within 1% of the best |
| lab 7 | three clusters called right because there are three species | the silhouette, which does not know the species, prefers two: 0.55 against 0.46 |
| lab 7 | components counted on standardised data, the 3D plot drawn on raw data | both shares are in `results.json`: 73.0% and 92.5% for the first one |
| this repository | for K = 1 the package gets 44 of the 45 lab flowers, scikit-learn 43 | one flower is equally far from two species. The order of the rows decides, both answers are valid |
| this repository | the first film of the tree showed a fold with 30 of 30 right | now a fold with the median result, and the mean of 100 folds stands beside it |
| this repository | the intervals of the digits counted the 13 folds as independent, although they share training data | widened like all others, by a factor of 1.44 |

![Sum of squares of k-means and the silhouette for up to nine clusters](docs/assets/restarts.png)

## Run it

```bash
git clone https://github.com/hapole0n/machine-learning-labs
cd machine-learning-labs
python3 -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
mllabs list
mllabs run lab3                                    # a few seconds
mllabs run lab6                                    # the 2000 splits, about two minutes
pytest
```

`mllabs run all --save results.json` repeats every number of this page. The digits take longest, about fifteen minutes.
Films and charts: `pip install -e ".[pictures]"`, then `python tools/films.py` and `python tools/charts.py`.

```python
from mllabs import data, validation
from mllabs.tree import Tree

d = data.iris()
print(validation.score_folds(Tree, d.X, d.y, validation.repeated_folds(d.y, 5, 20)).mean())
```

[notebooks/all_labs.ipynb](notebooks/all_labs.ipynb) walks through all labs with outputs. The films in full quality are in the
[release](https://github.com/hapole0n/machine-learning-labs/releases/latest).

## Structure

```text
src/mllabs   prepare, linear, logistic, tree, neighbours, svm, cluster, series, network: the algorithms
             metrics, validation: how results are measured
             experiments, cli: every number of this page
tests/       98 tests: against scikit-learn, scipy and statsmodels, folds, intervals, numbers of this page
coursework/  answers from labs 2 to 7 (Polish)
tools/       films and charts
results.json all numbers with the versions of the libraries
```

## Data

| Data | Source | Terms |
|---|---|---|
| iris | Fisher (1936), copy inside scikit-learn. The file at UCI differs in two flowers | the description of the copy names no licence |
| wine (Forina and others), breast cancer Wisconsin (Wolberg, Street, Mangasarian), digits (Alpaydin, Kaynak) | UCI Machine Learning Repository, copies inside scikit-learn | as far as I know CC BY 4.0, the valid terms are on the pages of UCI |
| diabetes | Efron, Hastie, Johnstone, Tibshirani (2004), copy inside scikit-learn | its description in scikit-learn names no licence, the file is not in this repository |
| CO2 at Mauna Loa | Keeling and Whorf, copy inside statsmodels | public domain according to statsmodels |

## Limits

- The data sets are small and well known. The results say nothing about flowers, wines or tumours outside of them, and the tumour
  data are not a medical test.
- Iris contains one flower twice. It was left in, as in the labs, so it can be on both sides of a split.
- The blocks of digits stand for writers only roughly. A block can contain parts of two people.
- The algorithms are written for reading. scikit-learn is much faster, and the SVM keeps the whole kernel matrix in memory.
- ARIMA models are fitted by statsmodels. 4 of the 17 fits of ARIMA(3,1,2) and 12 of the 17 seasonal ones report no convergence,
  and the package hides this warning. With 1000 steps instead of 100 these counts and the means (2.26 and 0.49 ppm) stay the same.
  The package itself covers autocorrelation, the baseline and the test on later months.

## About

Laboratories of the course Machine Learning (Uczenie maszynowe), master's degree, Lublin University of Technology, autumn 2026.
The six lab files are from 12 November to 17 December 2026.

The notebooks in `coursework/` are cleaned copies made on 26 December 2026 and carry that date in git: only the answers and the
code that belongs to them, without the sheets, the template code and the data of the course. One file is an untouched original
with its real date, the drawing of the tree from lab 5 (3 December). It was put into git in December 2026 as well. The package,
the tests and the films carry the day on which they were written.

Code: MIT, see [LICENSE](LICENSE). The digits in the first film come from the data set of Alpaydin and Kaynak, see the table
above. Fonts in `tools/style/fonts`: SIL Open Font License.

Oleh Kropyva, mail@kropyva.com
